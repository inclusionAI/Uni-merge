"""Fail-closed virtual LoRA / PEFT checkpoint reader for zero-copy merging.

Supports:
  - Standard 2D linear LoRA (r, lora_alpha, use_rslora, fan_in_fan_out,
    rank_pattern, alpha_pattern, modules_to_save).
  - Prefix normalization across VLM (`model.language_model.layers.*`) and
    stripped text-backbone (`model.layers.*` / `layers.*`) PEFT exports.
  - Subdirectory PEFT layouts (`<repo>/peft/adapter_config.json`).
  - 3D fused MoE `ParamWrapper` LoRA (`target_parameters` such as
    `mlp.experts.gate_up_proj` and `mlp.experts.down_proj`) with slice-wise
    on-demand delta reconstruction (`get_delta_slice`).
"""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path

from .util import digest_json, read_json, safe_child, sha256


_ADAPTER_WEIGHT_PAT = re.compile(r"^adapter_model(?:-\d+-of-\d+)?\.safetensors$")


def is_adapter_shard_name(name: str) -> bool:
    return bool(_ADAPTER_WEIGHT_PAT.match(name))


def has_full_weights(path: str | Path) -> bool:
    root = Path(path).expanduser().resolve()
    if not root.is_dir() or not (root / "config.json").is_file():
        return False
    indexes = [p for p in root.glob("*.safetensors.index.json") if not p.name.startswith("adapter_model")]
    if indexes:
        return True
    shards = [p for p in root.glob("*.safetensors") if not is_adapter_shard_name(p.name)]
    return bool(shards)


def find_adapter_dir(path: str | Path) -> Path | None:
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        return None
    if (root / "adapter_config.json").is_file():
        return root
    peft_sub = root / "peft"
    if not peft_sub.is_symlink() and peft_sub.is_dir() and (peft_sub / "adapter_config.json").is_file():
        if not has_full_weights(root):
            return peft_sub
    return None


def is_lora_checkpoint_dir(path: str | Path) -> bool:
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        return False
    if has_full_weights(root):
        return False
    return find_adapter_dir(root) is not None


def _strip_peft_prefix(stem: str) -> str:
    for prefix in ("base_model.model.", "base_model."):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    return stem


def _lookup_pattern(pattern_map: dict, module_stem: str, default_value):
    if not isinstance(pattern_map, dict) or not pattern_map:
        return default_value
    for pat, value in pattern_map.items():
        if module_stem == pat or module_stem.endswith("." + pat):
            return value
        try:
            if re.fullmatch(pat, module_stem) or re.search(pat, module_stem):
                return value
        except re.error:
            continue
    return default_value


def _candidate_stems(stem: str) -> list[str]:
    norm = _strip_peft_prefix(stem)
    out = [norm]
    if norm.startswith("model.layers."):
        out.append("model.language_model." + norm[len("model."):])
    elif norm.startswith("model.language_model.layers."):
        out.append("model." + norm[len("model.language_model."):])
    elif norm.startswith("layers."):
        out.append("model." + norm)
        out.append("model.language_model." + norm)
    elif norm == "model.embed_tokens":
        out.append("model.language_model.embed_tokens")
    elif norm == "model.language_model.embed_tokens":
        out.append("model.embed_tokens")
    elif norm == "embed_tokens":
        out.append("model.embed_tokens")
        out.append("model.language_model.embed_tokens")
    elif norm.startswith("visual."):
        out.append("model." + norm)
    # Deduplicate preserving order
    seen = set()
    unique = []
    for item in out:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _parse_adapter_key(raw_key: str) -> tuple[str, str, str]:
    """Return (module_stem, kind, suffix) for a PEFT safetensors key.

    Supported kinds:
      - 'lora_A': <stem>.lora_A[.default].weight
      - 'lora_B': <stem>.lora_B[.default].weight
      - 'modules_to_save': <stem>.modules_to_save[.default].<weight|bias>
    """
    m = re.match(r"^(?P<stem>.+)\.(?P<ab>lora_A|lora_B)(?:\.(?P<adp>[^.]+))?\.weight$", raw_key)
    if m:
        return m.group("stem"), m.group("ab"), "weight"
    m = re.match(r"^(?P<stem>.+)\.modules_to_save(?:\.(?P<adp>[^.]+))?\.(?P<suf>weight|bias)$", raw_key)
    if m:
        return m.group("stem"), "modules_to_save", m.group("suf")
    raise ValueError(f"unsupported or unrecognized LoRA adapter tensor key: {raw_key}")


def _resolve_2d_key(stem: str, a_shape: list[int], b_shape: list[int], fan_in_fan_out: bool, base_specs: dict) -> str | None:
    if len(a_shape) != 2 or len(b_shape) != 2:
        return None
    r_a, in_dim = a_shape
    out_dim, r_b = b_shape
    if r_a != r_b or r_a < 1:
        return None
    expected = [in_dim, out_dim] if fan_in_fan_out else [out_dim, in_dim]
    for cand_stem in _candidate_stems(stem):
        key = cand_stem + ".weight"
        spec = base_specs.get(key)
        if spec is not None and spec["shape"] == expected:
            return key
    return None


def _resolve_3d_moe_key(
    stem: str,
    a_shape: list[int],
    b_shape: list[int],
    r_eff: int,
    target_parameters: list[str] | None,
    base_specs: dict,
) -> tuple[str, int] | None:
    """Resolve PEFT 3D fused MoE ParamWrapper pair to (base_key, num_experts)."""
    if len(a_shape) != 2 or len(b_shape) != 2 or r_eff < 1:
        return None
    er_a, in_dim = a_shape
    out_dim, er_b = b_shape
    if er_a != er_b or er_a % r_eff != 0:
        return None
    num_experts = er_a // r_eff
    if num_experts < 2:
        return None

    # PEFT wraps multiple target_parameters on the same module by nesting `.base_layer`.
    stripped = _strip_peft_prefix(stem)
    while stripped.endswith(".base_layer"):
        stripped = stripped[: -len(".base_layer")]

    target_suffixes = []
    if isinstance(target_parameters, list):
        for tp in target_parameters:
            if isinstance(tp, str) and tp:
                target_suffixes.append(tp.rsplit(".", 1)[-1])

    matches = []
    preferred = []
    for cand_stem in _candidate_stems(stripped):
        prefix = cand_stem + "."
        for bkey, spec in base_specs.items():
            if not bkey.startswith(prefix):
                continue
            rem = bkey[len(prefix):]
            if "." in rem:
                continue
            if spec["shape"] == [num_experts, out_dim, in_dim]:
                matches.append(bkey)
                if rem in target_suffixes:
                    preferred.append(bkey)

    pool = preferred if preferred else matches
    pool = sorted(set(pool))
    if len(pool) == 1:
        return pool[0], num_experts
    if len(pool) > 1:
        raise ValueError(f"ambiguous 3D MoE LoRA target for {stem} (A={a_shape}, B={b_shape}): {pool}")
    return None


class LoRACheckpoint:
    """Virtual checkpoint exposing `base + LoRA delta` without materializing full copies on disk."""

    is_lora = True
    is_sparse_delta = False
    is_virtual_delta = True
    is_active_only = True

    def __init__(self, path: str | Path, base):
        from .checkpoints import header as read_st_header

        if not path:
            raise ValueError("adapter checkpoint path is missing")
        if base is None:
            raise ValueError("LoRACheckpoint requires a verified full base Checkpoint")
        self.root = Path(path).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"adapter checkpoint directory is unavailable: {self.root}")
        adapter_root = find_adapter_dir(self.root)
        if adapter_root is None:
            raise ValueError(f"adapter_config.json not found under: {self.root}")
        self.adapter_root = adapter_root.resolve()
        self.base = base
        self.exclude_prefixes = ()

        cfg_path = safe_child(self.adapter_root, "adapter_config.json")
        self.adapter_config = read_json(cfg_path)
        self._adapter_config_rel = cfg_path.relative_to(self.root).as_posix()
        self._adapter_config_sha256 = sha256(cfg_path)

        peft_type = str(self.adapter_config.get("peft_type", "")).upper()
        if peft_type != "LORA":
            raise ValueError(f"unsupported PEFT adapter type {peft_type!r}; only LORA is supported")
        if self.adapter_config.get("use_dora"):
            raise ValueError("DoRA adapters (use_dora=True) are not supported yet; export merged weights first")

        base_r = self.adapter_config.get("r")
        base_alpha = self.adapter_config.get("lora_alpha", base_r)
        if type(base_r) is not int or base_r < 1:
            raise ValueError(f"invalid LoRA rank r={base_r!r} in {cfg_path}")
        if not isinstance(base_alpha, (int, float)) or isinstance(base_alpha, bool) or not math.isfinite(base_alpha):
            raise ValueError(f"invalid lora_alpha={base_alpha!r} in {cfg_path}")

        use_rslora = bool(self.adapter_config.get("use_rslora", False))
        fan_in_fan_out = bool(self.adapter_config.get("fan_in_fan_out", False))
        rank_pattern = self.adapter_config.get("rank_pattern") or {}
        alpha_pattern = self.adapter_config.get("alpha_pattern") or {}
        target_parameters = self.adapter_config.get("target_parameters")

        # Locate and fail-closed validate adapter safetensors shards
        indexes = sorted(self.adapter_root.glob("*.safetensors.index.json"))
        if len(indexes) > 1:
            raise ValueError(f"multiple adapter safetensors indexes in {self.adapter_root}")
        adapter_specs = {}
        raw_weight_map = {}
        if indexes:
            safe_child(self.adapter_root, indexes[0].name)
            wmap = read_json(indexes[0]).get("weight_map")
            if not isinstance(wmap, dict) or not wmap:
                raise ValueError(f"empty/invalid adapter safetensors weight_map in {indexes[0]}")
            files = sorted(set(wmap.values()))
        else:
            files = sorted(p.name for p in self.adapter_root.glob("*.safetensors"))
            wmap = None
        if not files:
            raise ValueError(f"no adapter safetensors weights found in {self.adapter_root}")

        for fname in files:
            if not fname.endswith(".safetensors"):
                raise ValueError(f"adapter index contains non-safetensors file: {fname}")
            shard_path = safe_child(self.adapter_root, fname)
            rel_path = shard_path.relative_to(self.root).as_posix()
            for k, spec in read_st_header(shard_path).items():
                if k in adapter_specs:
                    raise ValueError(f"duplicate adapter tensor across shards: {k}")
                if wmap is not None and wmap.get(k) != fname:
                    raise ValueError(f"adapter index/header shard mismatch: {k}")
                adapter_specs[k] = spec
                raw_weight_map[k] = rel_path
        if wmap is not None and set(adapter_specs) != set(wmap):
            raise ValueError("adapter index/header key mismatch")

        self.adapter_specs = adapter_specs
        # weight_map maps raw adapter keys -> relative path from self.root so snapshots() hashes real adapter shards
        self.weight_map = raw_weight_map
        self.index_hashes = {p.relative_to(self.root).as_posix(): sha256(p) for p in indexes}

        # Group adapter tensors by (stem, suffix) and bind every single tensor to base.specs
        pairs: dict[str, dict[str, str]] = {}
        saved_modules: list[tuple[str, str, str]] = []
        for raw_key in sorted(adapter_specs):
            stem, kind, suf = _parse_adapter_key(raw_key)
            if kind in ("lora_A", "lora_B"):
                entry = pairs.setdefault(stem, {})
                if kind in entry:
                    raise ValueError(f"duplicate {kind} tensor for module {stem}: {raw_key}")
                entry[kind] = raw_key
            else:
                saved_modules.append((stem, suf, raw_key))

        bindings: dict[str, dict] = {}
        for stem, entry in sorted(pairs.items()):
            if set(entry) != {"lora_A", "lora_B"}:
                raise ValueError(f"orphaned LoRA factor for {stem}: found {sorted(entry)}")
            key_a, key_b = entry["lora_A"], entry["lora_B"]
            shape_a = adapter_specs[key_a]["shape"]
            shape_b = adapter_specs[key_b]["shape"]

            norm_stem = _strip_peft_prefix(stem)
            while norm_stem.endswith(".base_layer"):
                norm_stem = norm_stem[: -len(".base_layer")]
            r_eff = _lookup_pattern(rank_pattern, norm_stem, base_r)
            alpha_eff = _lookup_pattern(alpha_pattern, norm_stem, base_alpha)
            if type(r_eff) is not int or r_eff < 1:
                raise ValueError(f"invalid effective rank {r_eff!r} for {stem}")
            if not isinstance(alpha_eff, (int, float)) or isinstance(alpha_eff, bool) or not math.isfinite(alpha_eff):
                raise ValueError(f"invalid effective alpha {alpha_eff!r} for {stem}")
            scale = float(alpha_eff) / (math.sqrt(r_eff) if use_rslora else float(r_eff))

            # First try exact 2D match (requiring r_eff == shape_a[0])
            base_key = None
            if len(shape_a) == 2 and shape_a[0] == r_eff:
                base_key = _resolve_2d_key(stem, shape_a, shape_b, fan_in_fan_out, base.specs)
                if base_key is not None:
                    if base_key in bindings:
                        raise ValueError(f"duplicate LoRA binding to base tensor {base_key}")
                    bindings[base_key] = {
                        "kind": "lora_2d",
                        "key_a": key_a,
                        "key_b": key_b,
                        "r": r_eff,
                        "scale": scale,
                        "fan_in_fan_out": fan_in_fan_out,
                    }
                    continue

            # Next try 3D fused MoE ParamWrapper match
            moe_match = _resolve_3d_moe_key(stem, shape_a, shape_b, r_eff, target_parameters, base.specs)
            if moe_match is not None:
                base_key, num_experts = moe_match
                if base_key in bindings:
                    raise ValueError(f"duplicate 3D MoE LoRA binding to base tensor {base_key}")
                bindings[base_key] = {
                    "kind": "lora_3d_moe",
                    "key_a": key_a,
                    "key_b": key_b,
                    "r": r_eff,
                    "num_experts": num_experts,
                    "scale": scale,
                }
                continue

            raise ValueError(
                f"unmapped or shape-mismatched LoRA pair for {stem}: "
                f"A={shape_a}, B={shape_b}, r={r_eff}"
            )

        for stem, suf, raw_key in saved_modules:
            spec = adapter_specs[raw_key]
            matched = None
            for cand_stem in _candidate_stems(stem):
                bkey = f"{cand_stem}.{suf}"
                if bkey in base.specs:
                    if base.specs[bkey]["shape"] != spec["shape"]:
                        raise ValueError(
                            f"modules_to_save shape mismatch for {bkey}: "
                            f"got {spec['shape']}, expected {base.specs[bkey]['shape']}"
                        )
                    matched = bkey
                    break
            if matched is None:
                raise ValueError(f"unmapped modules_to_save tensor: {raw_key}")
            if matched in bindings:
                raise ValueError(f"duplicate adapter binding to base tensor {matched}")
            bindings[matched] = {"kind": "modules_to_save", "key": raw_key}

        if not bindings:
            raise ValueError(f"LoRA checkpoint contains no mapped parameter updates: {self.root}")

        self._bindings = bindings
        self.touched_keys = frozenset(bindings.keys())
        self.specs = dict(base.specs)
        self.assets = dict(base.assets)
        self.config = copy.deepcopy(base.config)

    def _load_adapter_tensor(self, raw_key: str):
        from safetensors import safe_open

        shard_path = (self.root / self.weight_map[raw_key]).resolve()
        if not shard_path.is_relative_to(self.root):
            raise ValueError(f"escaping adapter shard path: {shard_path}")
        with safe_open(shard_path, framework="pt", device="cpu") as stream:
            return stream.get_tensor(raw_key)

    def has_delta(self, key: str) -> bool:
        return key in self.touched_keys

    def get_delta(self, key: str):
        import torch

        binding = self._bindings.get(key)
        if binding is None:
            return None
        kind = binding["kind"]
        if kind == "modules_to_save":
            saved = self._load_adapter_tensor(binding["key"]).float()
            return saved - self.base.get(key).float()
        a = self._load_adapter_tensor(binding["key_a"]).float()
        b = self._load_adapter_tensor(binding["key_b"]).float()
        scale = binding["scale"]
        if kind == "lora_2d":
            delta = (b @ a) * scale
            if binding["fan_in_fan_out"]:
                delta = delta.T.contiguous()
            return delta
        if kind == "lora_3d_moe":
            e = binding["num_experts"]
            r = binding["r"]
            in_dim = a.shape[1]
            out_dim = b.shape[0]
            a3 = a.reshape(e, r, in_dim)
            b3 = b.reshape(out_dim, e, r).transpose(0, 1).contiguous()
            return torch.bmm(b3, a3) * scale
        raise ValueError(f"unknown adapter binding kind: {kind}")

    def get_delta_slice(self, key: str, expert_idx: int):
        binding = self._bindings.get(key)
        if binding is None or binding["kind"] != "lora_3d_moe":
            return None
        e = binding["num_experts"]
        if not 0 <= expert_idx < e:
            raise IndexError(f"expert_idx {expert_idx} out of range for {key} (num_experts={e})")
        r = binding["r"]
        lo, hi = expert_idx * r, (expert_idx + 1) * r
        a = self._load_adapter_tensor(binding["key_a"])[lo:hi, :].float()
        b = self._load_adapter_tensor(binding["key_b"])[:, lo:hi].float()
        return (b @ a) * binding["scale"]

    def get(self, key: str):
        binding = self._bindings.get(key)
        base_tensor = self.base.get(key)
        if binding is None:
            return base_tensor
        if binding["kind"] == "modules_to_save":
            saved = self._load_adapter_tensor(binding["key"])
            if base_tensor.is_floating_point() and saved.is_floating_point():
                return saved.to(dtype=base_tensor.dtype)
            return saved
        delta = self.get_delta(key)
        return (base_tensor.float() + delta).to(dtype=base_tensor.dtype)

    def identity(self, hash_weights: bool = False) -> dict:
        from .checkpoints import architecture

        files = sorted(set(self.weight_map.values()))
        stat_files = sorted(set(files) | {self._adapter_config_rel})
        return {
            "path": str(self.root),
            "adapter_root": str(self.adapter_root),
            "is_lora": True,
            "config": architecture(self.config),
            "adapter_config": self.adapter_config,
            "adapter_config_sha256": self._adapter_config_sha256,
            "assets": self.assets,
            "index_hashes": self.index_hashes,
            "touched_key_count": len(self.touched_keys),
            "touched_keys_sha256": digest_json(sorted(self.touched_keys)),
            "tensor_count": len(self.adapter_specs),
            "file_stats": {
                n: {
                    "bytes": (self.root / n).stat().st_size,
                    "mtime_ns": (self.root / n).stat().st_mtime_ns,
                }
                for n in stat_files
            },
            "weight_sha256": {n: sha256(self.root / n) for n in files} if hash_weights else None,
        }
