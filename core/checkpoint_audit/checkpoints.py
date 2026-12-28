"""Fail-closed HF safetensors audit; does not import any model implementation."""

from __future__ import annotations

import math
import re
import struct
from collections import Counter
from pathlib import Path

from .util import digest_json, parse_json, read_json, safe_child, sha256


ASSETS = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt",
    "tokenizer.model", "spiece.model", "sentencepiece.bpe.model", "tekken.json",
    "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
    "image_processor_config.json", "chat_template.jinja", "chat_template.json",
    "encoding_qwen4.py", "processing_qwen4.py", "qwen4_detector.py", "tokenization_qwen4.py",
)
CONFIG_METADATA = {"_name_or_path", "transformers_version", "torch_dtype", "dtype"}
BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
         "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
FLOAT_DTYPES = {"F64", "F32", "F16", "BF16"}


def architecture(value):
    if isinstance(value, dict):
        return {k: architecture(v) for k, v in value.items() if k not in CONFIG_METADATA}
    if isinstance(value, list):
        return [architecture(v) for v in value]
    return value


def header(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(f"truncated safetensors file: {path}")
        length = struct.unpack("<Q", raw)[0]
        if not 0 < length <= min(64 * 1024 * 1024, size - 8):
            raise ValueError(f"invalid safetensors header size: {path}")
        data = parse_json(stream.read(length).decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("safetensors header must be an object")
    data.pop("__metadata__", None)
    offsets = []
    for key, spec in data.items():
        shape, dtype = spec.get("shape"), spec.get("dtype")
        if dtype not in BYTES:
            raise ValueError(f"{key}: unsupported/quantized dtype {dtype}; export unquantized weights first")
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"{key}: invalid shape")
        span = spec.get("data_offsets")
        if not isinstance(span, list) or len(span) != 2 or any(type(x) is not int for x in span):
            raise ValueError(f"{key}: invalid offsets")
        start, end = span
        if start < 0 or end < start or end - start != math.prod(shape) * BYTES[dtype] or end > size - length - 8:
            raise ValueError(f"{key}: invalid/truncated tensor extent")
        if end > start:
            offsets.append((start, end))
    cursor = 0
    for start, end in sorted(offsets):
        if start != cursor:
            raise ValueError(f"overlapping or non-contiguous tensors: {path}")
        cursor = end
    if cursor != size - length - 8:
        raise ValueError(f"unindexed trailing weight bytes: {path}")
    return data


class Checkpoint:
    is_lora = False
    is_sparse_delta = False
    is_virtual_delta = False
    is_active_only = False

    def __init__(self, path):
        from .lora import is_adapter_shard_name, is_lora_checkpoint_dir
        from .sparse_delta import is_sparse_delta_dir

        if not path:
            raise ValueError("checkpoint path is missing; supply the real shared base")
        self.root = Path(path).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"checkpoint directory is unavailable: {self.root}")
        if is_sparse_delta_dir(self.root):
            raise ValueError("sparse-delta checkpoint: pass via load_inputs/SparseDeltaCheckpoint with shared base")
        if is_lora_checkpoint_dir(self.root):
            raise ValueError("adapter-only checkpoint: pass via load_inputs/LoRACheckpoint with shared base")
        self.config = read_json(safe_child(self.root, "config.json"))
        if self.config.get("quantization_config"):
            raise ValueError("quantized checkpoints are not supported by E0")
        if self.config.get("auto_map"):
            raise ValueError("custom auto_map needs a reviewed deployment/export adapter; no automatic code copying")
        indexes = sorted(p for p in self.root.glob("*.safetensors.index.json") if not p.name.startswith("adapter_model"))
        if len(indexes) > 1:
            raise ValueError("multiple weight indexes; choose an unambiguous HF export")
        if indexes:
            safe_child(self.root, indexes[0].name)
            weight_map = read_json(indexes[0]).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("empty/invalid safetensors weight map")
            self.weight_map = weight_map
            files = sorted(set(weight_map.values()))
        else:
            files = sorted(p.name for p in self.root.glob("*.safetensors") if not is_adapter_shard_name(p.name))
            self.weight_map = {}
        if not files:
            raise ValueError("no HF safetensors weights; MCore/Megatron/.bin require a verified export first")
        self.specs = {}
        for name in files:
            if not name.endswith(".safetensors"):
                raise ValueError("index contains a non-safetensors shard")
            for key, spec in header(safe_child(self.root, name)).items():
                if key in self.specs:
                    raise ValueError(f"duplicate tensor across shards: {key}")
                if indexes and self.weight_map.get(key) != name:
                    raise ValueError(f"index/header shard mismatch: {key}")
                self.specs[key] = spec
                if not indexes:
                    self.weight_map[key] = name
        if set(self.specs) != set(self.weight_map):
            raise ValueError("index/header key mismatch")
        self.assets = {name: sha256(safe_child(self.root, name)) for name in ASSETS if (self.root / name).is_file()}
        self.index_hashes = {p.name: sha256(p) for p in indexes}

    def get(self, key):
        from safetensors import safe_open
        with safe_open(safe_child(self.root, self.weight_map[key]), framework="pt", device="cpu") as stream:
            return stream.get_tensor(key)

    def get_slice(self, key, idx):
        from safetensors import safe_open
        with safe_open(safe_child(self.root, self.weight_map[key]), framework="pt", device="cpu") as stream:
            return stream.get_slice(key)[idx : idx + 1].squeeze(0)

    def has_delta(self, key):
        return key in self.specs

    def get_delta_slice(self, key, expert_idx):
        return None

    def identity(self, hash_weights=False):
        signature = {k: {"shape": v["shape"], "dtype": v["dtype"]} for k, v in sorted(self.specs.items())}
        files = sorted(set(self.weight_map.values()))
        return {"path": str(self.root), "config": architecture(self.config), "assets": self.assets,
                "index_hashes": self.index_hashes, "tensor_signature": digest_json(signature),
                "tensor_count": len(self.specs), "elements": sum(math.prod(v["shape"]) for v in self.specs.values()),
                "dtype_counts": dict(Counter(v["dtype"] for v in self.specs.values())),
                "file_stats": {n: {"bytes": (self.root/n).stat().st_size, "mtime_ns": (self.root/n).stat().st_mtime_ns} for n in files},
                "weight_sha256": {n: sha256(self.root/n) for n in files} if hash_weights else None}


def reader_touches_key(reader, key):
    if getattr(reader, "is_active_only", getattr(reader, "is_lora", False)):
        return key in reader.touched_keys
    return key in reader.specs


def open_expert_checkpoint(path, base):
    from .lora import LoRACheckpoint, is_lora_checkpoint_dir
    from .sparse_delta import SparseDeltaCheckpoint, is_sparse_delta_dir

    if path and is_sparse_delta_dir(path):
        return SparseDeltaCheckpoint(path, base)
    if path and is_lora_checkpoint_dir(path):
        return LoRACheckpoint(path, base)
    return Checkpoint(path)


def validate_pair(readers, config=None):
    # The same prefix exclusions must apply to full and block-wise runtime installs.
    excl = tuple(((config or {}).get("parameter_scope_policy") or {}).get("exclude_prefixes") or ())
    for reader in readers[1:]:
        reader.exclude_prefixes = excl
    if config is not None and config.get("compatibility") is not None:
        from .compatibility import validate
        return validate(readers, config)
    base = readers[0]
    differences = []
    for other in readers[1:]:
        entry = {
            "checkpoint": str(other.root),
            "config_differs": base.config != other.config,
            "asset_differences": sorted(name for name in set(base.assets) | set(other.assets)
                if base.assets.get(name) != other.assets.get(name)),
        }
        if getattr(other, "is_lora", False):
            entry["is_lora"] = True
            entry["adapter_root"] = str(other.adapter_root)
            entry["touched_key_count"] = len(other.touched_keys)
        elif getattr(other, "is_sparse_delta", False):
            entry["is_sparse_delta"] = True
            entry["participation_mode"] = other.participation_mode
            entry["touched_key_count"] = len(other.touched_keys)
        differences.append(entry)
        bkeys = {k for k in base.specs if not (excl and k.startswith(excl))}
        okeys = {k for k in other.specs if not (excl and k.startswith(excl))}
        tied = base.config.get("text_config", {}).get(
            "tie_word_embeddings", base.config.get("tie_word_embeddings", False)
        )
        if tied and "lm_head.weight" not in bkeys and okeys - bkeys == {"lm_head.weight"}:
            embed_key = next(
                (k for k in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight") if k in bkeys),
                None,
            )
            if embed_key is not None and other.specs["lm_head.weight"]["shape"] == base.specs[embed_key]["shape"]:
                okeys.discard("lm_head.weight")
                other.exclude_prefixes = tuple(dict.fromkeys((*excl, "lm_head.")))
                entry["tied_lm_head_ignored"] = True
        if bkeys != okeys:
            raise ValueError(f"tensor keys differ: {other.root}")
        # Source float precision may differ; integer buffer dtype may not.
        for key in sorted(bkeys):
            spec = base.specs[key]
            other_spec = other.specs[key]
            floating = spec["dtype"] in FLOAT_DTYPES and other_spec["dtype"] in FLOAT_DTYPES
            if spec["shape"] != other_spec["shape"] or (not floating and spec["dtype"] != other_spec["dtype"]):
                raise ValueError(f"tensor shape/type differs: {key}")
    return {"profile": "tensor_structure", "input_contract": "base_all_models",
            "differences": differences,
            "note": "Equal tensor names/shapes do not prove shared training provenance or token semantics."}


def load_inputs(config, base_override=None):
    if config.get("schema_version") != 1:
        raise ValueError("unsupported configuration schema_version")
    experts = config.get("experts", [])
    if len(experts) < 2 or len({e.get("role") for e in experts}) != len(experts):
        raise ValueError("at least two experts with unique roles required")
    if any(not isinstance(e.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9_-]+", e["id"]) for e in experts):
        raise ValueError("expert IDs must be safe, nonempty identifiers")
    if len({e["id"] for e in experts} | {"base", "optmerge"}) != len(experts) + 2:
        raise ValueError("expert IDs must be unique and not reserved")
    base = Checkpoint(base_override or config.get("base_path"))
    readers = [base] + [open_expert_checkpoint(e.get("path"), base) for e in experts]
    if len({r.root for r in readers}) != len(experts) + 1:
        raise ValueError("base and all experts must be distinct checkpoints")
    readers[0].compatibility_report = validate_pair(readers, config)
    return readers


def audit(config, base_override=None, hash_weights=False):
    readers = load_inputs(config, base_override)
    patterns = [re.compile(p) for p in config["exclude_patterns"]]
    scope = []
    for key, spec in sorted(readers[0].specs.items()):
        if readers[0].compatibility_report["profile"] != "strict" and key.startswith("mtp."):
            action = "copy_base_mtp"
        else:
            action = "copy_base" if any(p.search(key) for p in patterns) or spec["dtype"] not in FLOAT_DTYPES else (
                "optmerge_matrix" if len(spec["shape"]) == 2 and "lm_head" not in key else "mean_delta")
        scope.append({"key": key, "shape": spec["shape"], "action": action})
    return {"status": "structural_audit_only_not_parent_base_proof", "config_sha256": digest_json(config),
            "models": [r.identity(hash_weights) for r in readers], "scope": scope,
            "scope_sha256": digest_json(scope), "actions": dict(Counter(s["action"] for s in scope)),
            "compatibility": readers[0].compatibility_report}
