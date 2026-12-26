"""Fail-closed virtual sparse-delta checkpoint reader for zero-copy merging.

Represents a full BF16/FP16/FP32 expert checkpoint as a compact directory
containing ONLY tensors (or 3D routed MoE expert slices) that differ from a
shared Base checkpoint, eliminating redundant storage of frozen parameters
(such as Qwen3.8-Flash-Next's 102 GB CPU-pinned PLE tables, frozen Vision
Towers, and untouched 512-expert MoE slices).

Supported entry encodings inside ``sparse_delta_manifest.json``:
  - ``dense_value``: exact changed target weight stored in native dtype
    (bit-identical reconstruction, zero cancellation error).
  - ``dense_delta``: residual ``W_expert - W_base`` added on demand.
  - ``sparse_3d_value``: ``indices`` (int32[K]) + ``values`` (native[K, out, in])
    storing only the K changed expert slices of a 3D MoE tensor.
  - ``sparse_3d_delta``: ``indices`` (int32[K]) + ``values`` (delta[K, out, in])
    storing only the K changed expert slice residuals of a 3D MoE tensor.

Participation semantics (``participation_mode`` in manifest):
  - ``"full"`` (default): exact mathematical equivalence to the original full
    checkpoint across every merge method (untouched tensors/slices behave as
    exact zero-delta copies of Base while skipping disk reads and copies).
  - ``"active_only"``: LoRA-like active-only filtering so untouched tensors
    and untouched 3D expert slices do not dilute active experts.
"""

from __future__ import annotations

import copy
from pathlib import Path

from .util import digest_json, read_json, safe_child, sha256


SPARSE_DELTA_MANIFEST = "sparse_delta_manifest.json"
SPARSE_DELTA_FORMAT = "unimerge_sparse_delta_v1"
VALID_PARTICIPATION_MODES = frozenset({"full", "active_only"})
VALID_ENTRY_KINDS = frozenset({"dense_value", "dense_delta", "sparse_3d_value", "sparse_3d_delta"})


def is_sparse_delta_dir(path: str | Path) -> bool:
    from .lora import has_full_weights

    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        return False
    manifest_path = root / SPARSE_DELTA_MANIFEST
    if not manifest_path.is_file():
        return False
    if has_full_weights(root):
        return False
    try:
        manifest = read_json(manifest_path)
    except Exception:
        return False
    return isinstance(manifest, dict) and manifest.get("format") == SPARSE_DELTA_FORMAT


def _base_tensor_signature(base) -> str:
    signature = {k: {"shape": v["shape"], "dtype": v["dtype"]} for k, v in sorted(base.specs.items())}
    return digest_json(signature)


class SparseDeltaCheckpoint:
    """Fail-closed virtual checkpoint reconstructing Base + sparse overrides on demand."""

    is_lora = False
    is_sparse_delta = True
    is_virtual_delta = True

    def __init__(self, path: str | Path, base):
        from .checkpoints import FLOAT_DTYPES, header as read_st_header

        if not path:
            raise ValueError("sparse-delta checkpoint path is missing")
        if base is None:
            raise ValueError("SparseDeltaCheckpoint requires a verified full base Checkpoint")
        self.root = Path(path).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"sparse-delta checkpoint directory is unavailable: {self.root}")

        manifest_path = safe_child(self.root, SPARSE_DELTA_MANIFEST)
        if not manifest_path.is_file():
            raise ValueError(f"{SPARSE_DELTA_MANIFEST} not found under: {self.root}")
        self.manifest = read_json(manifest_path)
        self._manifest_sha256 = sha256(manifest_path)

        if not isinstance(self.manifest, dict):
            raise ValueError(f"invalid {SPARSE_DELTA_MANIFEST}: expected JSON object")
        if self.manifest.get("format") != SPARSE_DELTA_FORMAT:
            raise ValueError(f"unsupported sparse-delta format: {self.manifest.get('format')!r}")
        if self.manifest.get("schema_version") != 1:
            raise ValueError(f"unsupported sparse-delta schema_version: {self.manifest.get('schema_version')!r}")

        participation_mode = self.manifest.get("participation_mode", "full")
        if participation_mode not in VALID_PARTICIPATION_MODES:
            raise ValueError(
                f"invalid sparse-delta participation_mode {participation_mode!r}; "
                f"expected one of {sorted(VALID_PARTICIPATION_MODES)}"
            )
        self.participation_mode = participation_mode
        self.is_active_only = (participation_mode == "active_only")
        self.base = base
        self.exclude_prefixes = ()

        expected_mt = self.manifest.get("base_model_type")
        actual_mt = base.config.get("model_type")
        if expected_mt is not None and expected_mt != actual_mt:
            raise ValueError(
                f"sparse-delta base_model_type mismatch: manifest={expected_mt!r}, base={actual_mt!r}"
            )

        expected_sig = self.manifest.get("base_tensor_signature")
        if expected_sig is not None:
            actual_sig = _base_tensor_signature(base)
            if expected_sig != actual_sig:
                raise ValueError(
                    f"sparse-delta base_tensor_signature mismatch for {self.root}: "
                    f"manifest={expected_sig[:12]}, base={actual_sig[:12]}"
                )

        raw_entries = self.manifest.get("entries")
        if not isinstance(raw_entries, dict) or not raw_entries:
            raise ValueError(f"sparse-delta checkpoint contains no mapped parameter updates: {self.root}")

        # Collect and fail-closed validate all referenced safetensors shard headers
        referenced_shards = set()
        for base_key, entry in raw_entries.items():
            if not isinstance(entry, dict):
                raise ValueError(f"invalid sparse-delta entry for {base_key}")
            kind = entry.get("kind")
            if kind not in VALID_ENTRY_KINDS:
                raise ValueError(f"unsupported sparse-delta entry kind {kind!r} for {base_key}")
            shard = entry.get("shard")
            if not isinstance(shard, str) or not shard.endswith(".safetensors"):
                raise ValueError(f"invalid shard filename {shard!r} for {base_key}")
            referenced_shards.add(shard)

        shard_headers: dict[str, dict[str, dict]] = {}
        raw_weight_map: dict[str, str] = {}
        for shard_name in sorted(referenced_shards):
            shard_path = safe_child(self.root, shard_name)
            if not shard_path.is_file():
                raise ValueError(f"missing sparse-delta shard: {shard_path}")
            hdr = read_st_header(shard_path)
            shard_headers[shard_name] = hdr
            for raw_k in hdr:
                if raw_k in raw_weight_map:
                    raise ValueError(f"duplicate tensor key across sparse-delta shards: {raw_k}")
                raw_weight_map[raw_k] = shard_name

        # Validate every entry against both base.specs and shard headers
        entries: dict[str, dict] = {}
        sparse_idx_maps: dict[str, dict[int, int]] = {}
        sparse_idx_lists: dict[str, list[int]] = {}
        referenced_raw_keys: set[str] = set()

        for base_key in sorted(raw_entries):
            if base_key not in base.specs:
                raise ValueError(f"sparse-delta references unknown base tensor: {base_key}")
            base_spec = base.specs[base_key]
            entry = dict(raw_entries[base_key])
            kind = entry["kind"]
            shard = entry["shard"]
            hdr = shard_headers[shard]

            if kind in ("dense_value", "dense_delta"):
                raw_k = entry.get("key", base_key)
                if raw_k not in hdr:
                    raise ValueError(f"missing dense sparse-delta tensor {raw_k} in {shard}")
                spec = hdr[raw_k]
                if spec["shape"] != base_spec["shape"]:
                    raise ValueError(
                        f"sparse-delta shape mismatch for {base_key}: "
                        f"got {spec['shape']}, expected {base_spec['shape']}"
                    )
                floating = base_spec["dtype"] in FLOAT_DTYPES and spec["dtype"] in FLOAT_DTYPES
                if not floating and base_spec["dtype"] != spec["dtype"]:
                    raise ValueError(
                        f"sparse-delta dtype mismatch for {base_key}: "
                        f"got {spec['dtype']}, expected {base_spec['dtype']}"
                    )
                if kind == "dense_delta" and not floating:
                    raise ValueError(f"dense_delta requires floating-point tensor: {base_key}")
                entry["key"] = raw_k
                referenced_raw_keys.add(raw_k)
            else:
                # sparse_3d_value or sparse_3d_delta
                base_shape = base_spec["shape"]
                if len(base_shape) != 3:
                    raise ValueError(f"{kind} requires 3D base tensor: {base_key} shape={base_shape}")
                num_experts, d_out, d_in = base_shape
                idx_key = entry.get("indices_key")
                val_key = entry.get("values_key")
                if not isinstance(idx_key, str) or idx_key not in hdr:
                    raise ValueError(f"missing sparse_3d indices tensor {idx_key!r} in {shard}")
                if not isinstance(val_key, str) or val_key not in hdr:
                    raise ValueError(f"missing sparse_3d values tensor {val_key!r} in {shard}")
                idx_spec = hdr[idx_key]
                val_spec = hdr[val_key]
                if idx_spec["dtype"] not in ("I32", "I64") or len(idx_spec["shape"]) != 1:
                    raise ValueError(f"invalid sparse_3d indices spec for {base_key}: {idx_spec}")
                k_changed = idx_spec["shape"][0]
                if k_changed < 1 or k_changed > num_experts:
                    raise ValueError(
                        f"invalid sparse_3d changed expert count {k_changed} for {base_key} (num_experts={num_experts})"
                    )
                if val_spec["shape"] != [k_changed, d_out, d_in]:
                    raise ValueError(
                        f"sparse_3d values shape mismatch for {base_key}: "
                        f"got {val_spec['shape']}, expected {[k_changed, d_out, d_in]}"
                    )
                floating = base_spec["dtype"] in FLOAT_DTYPES and val_spec["dtype"] in FLOAT_DTYPES
                if not floating:
                    raise ValueError(f"{kind} requires floating-point tensor: {base_key}")

                idxs = self._load_tensor_raw(shard, idx_key).tolist()
                if len(idxs) != k_changed or any(type(x) is not int or not (0 <= x < num_experts) for x in idxs):
                    raise ValueError(f"out-of-range sparse_3d indices for {base_key}")
                if len(set(idxs)) != len(idxs) or idxs != sorted(idxs):
                    raise ValueError(f"sparse_3d indices must be strictly sorted and unique for {base_key}")
                entry["num_experts"] = num_experts
                sparse_idx_lists[base_key] = idxs
                sparse_idx_maps[base_key] = {e_idx: pos for pos, e_idx in enumerate(idxs)}
                referenced_raw_keys.add(idx_key)
                referenced_raw_keys.add(val_key)

            entries[base_key] = entry

        unreferenced = sorted(set(raw_weight_map) - referenced_raw_keys)
        if unreferenced:
            raise ValueError(f"unreferenced tensors in sparse-delta shards: {unreferenced[:8]}")

        self._entries = entries
        self._sparse_idx_maps = sparse_idx_maps
        self._sparse_idx_lists = sparse_idx_lists
        self.touched_keys = frozenset(entries.keys())
        self.weight_map = raw_weight_map
        self.specs = dict(base.specs)
        self.assets = dict(base.assets)
        self.config = copy.deepcopy(base.config)
        self.index_hashes = {SPARSE_DELTA_MANIFEST: self._manifest_sha256}

    def _load_tensor_raw(self, shard: str, raw_key: str):
        from safetensors import safe_open

        shard_path = safe_child(self.root, shard)
        with safe_open(shard_path, framework="pt", device="cpu") as stream:
            return stream.get_tensor(raw_key)

    def _load_slice_raw(self, shard: str, raw_key: str, idx: int):
        from safetensors import safe_open

        shard_path = safe_child(self.root, shard)
        with safe_open(shard_path, framework="pt", device="cpu") as stream:
            return stream.get_slice(raw_key)[idx : idx + 1].squeeze(0)

    def has_delta(self, key: str) -> bool:
        return key in self.touched_keys

    def has_delta_slice(self, key: str, expert_idx: int) -> bool:
        entry = self._entries.get(key)
        if entry is None:
            return False
        if entry["kind"] in ("dense_value", "dense_delta"):
            return True
        return expert_idx in self._sparse_idx_maps[key]

    def get(self, key: str):
        entry = self._entries.get(key)
        if entry is None:
            return self.base.get(key)
        kind = entry["kind"]
        if kind == "dense_value":
            return self._load_tensor_raw(entry["shard"], entry["key"])
        if kind == "dense_delta":
            base_t = self.base.get(key)
            delta = self._load_tensor_raw(entry["shard"], entry["key"])
            return (base_t.float() + delta.float()).to(dtype=base_t.dtype)
        # sparse_3d_value / sparse_3d_delta
        import torch

        out = self.base.get(key).clone()
        idxs = torch.tensor(self._sparse_idx_lists[key], dtype=torch.long)
        vals = self._load_tensor_raw(entry["shard"], entry["values_key"])
        if kind == "sparse_3d_value":
            out[idxs] = vals.to(dtype=out.dtype)
        else:
            out[idxs] = (out[idxs].float() + vals.float()).to(dtype=out.dtype)
        return out

    def get_delta(self, key: str):
        import torch

        entry = self._entries.get(key)
        if entry is None:
            return None
        kind = entry["kind"]
        if kind == "dense_delta":
            return self._load_tensor_raw(entry["shard"], entry["key"]).float()
        if kind == "dense_value":
            val = self._load_tensor_raw(entry["shard"], entry["key"]).float()
            return val - self.base.get(key).float()
        base_shape = self.base.specs[key]["shape"]
        out = torch.zeros(base_shape, dtype=torch.float32)
        idxs = torch.tensor(self._sparse_idx_lists[key], dtype=torch.long)
        vals = self._load_tensor_raw(entry["shard"], entry["values_key"]).float()
        if kind == "sparse_3d_delta":
            out[idxs] = vals
        else:
            base_t = self.base.get(key)
            out[idxs] = vals - base_t[idxs].float()
        return out

    def get_delta_slice(self, key: str, expert_idx: int):
        entry = self._entries.get(key)
        if entry is None:
            return None
        base_shape = self.base.specs[key]["shape"]
        if len(base_shape) != 3:
            return None
        num_experts = base_shape[0]
        if not 0 <= expert_idx < num_experts:
            raise IndexError(f"expert_idx {expert_idx} out of range for {key} (num_experts={num_experts})")
        kind = entry["kind"]
        if kind == "dense_delta":
            return self._load_slice_raw(entry["shard"], entry["key"], expert_idx).float()
        if kind == "dense_value":
            exp_slice = self._load_slice_raw(entry["shard"], entry["key"], expert_idx).float()
            base_slice = self.base.get_slice(key, expert_idx).float()
            return exp_slice - base_slice
        pos = self._sparse_idx_maps[key].get(expert_idx)
        if pos is None:
            return None
        if kind == "sparse_3d_delta":
            return self._load_slice_raw(entry["shard"], entry["values_key"], pos).float()
        exp_slice = self._load_slice_raw(entry["shard"], entry["values_key"], pos).float()
        base_slice = self.base.get_slice(key, expert_idx).float()
        return exp_slice - base_slice

    def identity(self, hash_weights: bool = False) -> dict:
        from .checkpoints import architecture

        files = sorted(set(self.weight_map.values()))
        stat_files = sorted(set(files) | {SPARSE_DELTA_MANIFEST})
        return {
            "path": str(self.root),
            "is_lora": False,
            "is_sparse_delta": True,
            "participation_mode": self.participation_mode,
            "format": SPARSE_DELTA_FORMAT,
            "manifest_sha256": self._manifest_sha256,
            "config": architecture(self.config),
            "assets": self.assets,
            "index_hashes": self.index_hashes,
            "touched_key_count": len(self.touched_keys),
            "touched_keys_sha256": digest_json(sorted(self.touched_keys)),
            "tensor_count": len(self.weight_map),
            "file_stats": {
                n: {
                    "bytes": (self.root / n).stat().st_size,
                    "mtime_ns": (self.root / n).stat().st_mtime_ns,
                }
                for n in stat_files
            },
            "weight_sha256": {n: sha256(self.root / n) for n in files} if hash_weights else None,
        }
