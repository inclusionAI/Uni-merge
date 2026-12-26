#!/usr/bin/env python3
"""Stream-extract compact, bit-exact SparseDeltaCheckpoint packages from full BF16 experts.

Designed for ultra-large MoE models such as Qwen/Qwen3.8-Flash-Next (335 GiB BF16,
512 routed experts, 102 GB CPU-pinned PLE n-gram tables) where keeping 8+ full BF16
experts simultaneously on local disk (2.7 TB+) is prohibitive.

Supports two extraction modes:
  1. Local directory diff (`--expert /path/to/full_ckpt`):
     Iterates shard-by-shard with bounded peak RAM, skipping bit-identical tensors
     (e.g., 102 GB PLE, frozen Vision Tower, untouched routed experts) and compressing
     partially modified 3D MoE tensors `[E, out, in]` into row-sparse `(indices, values)`.
     Optionally deletes `--expert` ONLY after atomic manifest write & verification.
  2. Shard-by-shard Hugging Face streaming (`--hf-repo org/model`):
     Pre-validates `config.json` + safetensors index against `--base` BEFORE downloading
     any weights, then downloads ONE shard at a time (~2.6 GiB), diffs it against `--base`,
     writes changed tensors/slices into output delta shards, and IMMEDIATELY deletes the
     temporary source shard before fetching the next shard. Supports `--resume`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.checkpoint_audit.checkpoints import BYTES, FLOAT_DTYPES, Checkpoint, header as read_st_header
from core.checkpoint_audit.sparse_delta import (
    SPARSE_DELTA_FORMAT,
    SPARSE_DELTA_MANIFEST,
    SparseDeltaCheckpoint,
    VALID_PARTICIPATION_MODES,
    _base_tensor_signature,
)
from core.checkpoint_audit.util import read_json, safe_child


DEFAULT_EXCLUDE_PREFIXES = ("mtp.",)
DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}
TORCH_TO_ST_DTYPE = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def _should_exclude(key: str, exclude_prefixes: tuple[str, ...], exclude_regexes: list[re.Pattern[str]]) -> bool:
    if any(key.startswith(p) for p in exclude_prefixes):
        return True
    return any(p.search(key) for p in exclude_regexes)


def _diff_single_tensor(
    key: str,
    w_base: torch.Tensor,
    w_exp: torch.Tensor,
    *,
    atol: float,
    storage_mode: str,
    delta_dtype: torch.dtype | None,
    sparse_3d_threshold: float,
) -> tuple[str, dict[str, torch.Tensor], dict[str, Any]] | None:
    """Compare one expert tensor against base.

    Returns ``None`` if identical within ``atol``, otherwise
    ``(kind, tensors_to_store, partial_manifest_entry)``.
    """
    if w_exp.shape != w_base.shape:
        raise ValueError(f"shape mismatch for {key}: expert={list(w_exp.shape)}, base={list(w_base.shape)}")
    both_float = w_base.is_floating_point() and w_exp.is_floating_point()
    if not both_float and w_exp.dtype != w_base.dtype:
        raise ValueError(f"non-floating dtype mismatch for {key}: expert={w_exp.dtype}, base={w_base.dtype}")
    if both_float:
        if not bool(torch.isfinite(w_exp).all()):
            raise ValueError(f"non-finite values in expert tensor: {key}")
        if not bool(torch.isfinite(w_base).all()):
            raise ValueError(f"non-finite values in base tensor: {key}")

    # Fast exact equality check (zero FP32 allocation!)
    if atol == 0.0 and w_exp.dtype == w_base.dtype and torch.equal(w_exp, w_base):
        return None
    if not both_float:
        if torch.equal(w_exp, w_base):
            return None
        return (
            "dense_value",
            {key: w_exp.contiguous()},
            {
                "kind": "dense_value",
                "key": key,
                "shape": list(w_exp.shape),
                "dtype": TORCH_TO_ST_DTYPE[w_exp.dtype],
            },
        )

    # 3D fused MoE row-sparse compression check
    if w_exp.ndim == 3 and sparse_3d_threshold > 0.0:
        if atol == 0.0 and w_exp.dtype == w_base.dtype:
            changed_mask = (w_exp != w_base).flatten(1).any(dim=1)
        else:
            changed_mask = (w_exp.float() - w_base.float()).abs().flatten(1).amax(dim=1) > atol
        changed_idx = changed_mask.nonzero(as_tuple=False).flatten().to(torch.int32)
        num_experts = int(w_exp.shape[0])
        k_changed = int(changed_idx.numel())
        if k_changed == 0:
            return None
        if k_changed < num_experts * sparse_3d_threshold:
            idx_key = f"__sparse_3d__/{key}::indices"
            val_key = f"__sparse_3d__/{key}::values"
            sel_long = changed_idx.to(torch.long)
            if storage_mode == "value":
                vals = w_exp[sel_long].to(dtype=w_base.dtype).contiguous()
                kind = "sparse_3d_value"
            else:
                out_dtype = delta_dtype or w_base.dtype
                vals = (w_exp[sel_long].float() - w_base[sel_long].float()).to(dtype=out_dtype).contiguous()
                kind = "sparse_3d_delta"
            return (
                kind,
                {idx_key: changed_idx.contiguous(), val_key: vals},
                {
                    "kind": kind,
                    "indices_key": idx_key,
                    "values_key": val_key,
                    "shape": list(w_exp.shape),
                    "num_experts": num_experts,
                    "num_changed_experts": k_changed,
                    "dtype": TORCH_TO_ST_DTYPE[vals.dtype],
                },
            )
    else:
        if atol > 0.0 or w_exp.dtype != w_base.dtype:
            max_abs = float((w_exp.float() - w_base.float()).abs().max().item()) if w_exp.numel() else 0.0
            if max_abs <= atol:
                return None

    if storage_mode == "value":
        stored = w_exp.to(dtype=w_base.dtype).contiguous()
        kind = "dense_value"
    else:
        out_dtype = delta_dtype or w_base.dtype
        stored = (w_exp.float() - w_base.float()).to(dtype=out_dtype).contiguous()
        kind = "dense_delta"
    return (
        kind,
        {key: stored},
        {
            "kind": kind,
            "key": key,
            "shape": list(stored.shape),
            "dtype": TORCH_TO_ST_DTYPE[stored.dtype],
        },
    )


class _DeltaShardWriter:
    """Buffers extracted delta tensors and flushes bounded safetensors shards."""

    def __init__(self, output_dir: Path, max_shard_bytes: int, dry_run: bool = False):
        self.output_dir = output_dir
        self.max_shard_bytes = max(1, int(max_shard_bytes))
        self.dry_run = dry_run
        self._buf_tensors: dict[str, torch.Tensor] = {}
        self._buf_entries: list[tuple[str, dict[str, Any]]] = []
        self._buf_bytes = 0
        self._shard_seq = 0
        self.tmp_shard_names: list[str] = []
        self.entries: dict[str, dict[str, Any]] = {}
        self.total_stored_bytes = 0

    def add(self, base_key: str, tensors: dict[str, torch.Tensor], entry: dict[str, Any]) -> None:
        item_bytes = sum(_tensor_nbytes(t) for t in tensors.values())
        if self._buf_tensors and self._buf_bytes + item_bytes > self.max_shard_bytes:
            self.flush()
        self._buf_tensors.update(tensors)
        self._buf_entries.append((base_key, entry))
        self._buf_bytes += item_bytes
        self.total_stored_bytes += item_bytes

    def flush(self) -> None:
        if not self._buf_tensors:
            return
        self._shard_seq += 1
        tmp_name = f"delta_part_{self._shard_seq:05d}.safetensors"
        if not self.dry_run:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            save_file(self._buf_tensors, str(self.output_dir / tmp_name))
        self.tmp_shard_names.append(tmp_name)
        for base_key, entry in self._buf_entries:
            ent = dict(entry)
            ent["shard"] = tmp_name
            self.entries[base_key] = ent
        self._buf_tensors.clear()
        self._buf_entries.clear()
        self._buf_bytes = 0
        gc.collect()

    def finalize_shard_names(self) -> list[str]:
        self.flush()
        total = len(self.tmp_shard_names)
        if total == 0:
            return []
        rename_map: dict[str, str] = {}
        final_names: list[str] = []
        for idx, tmp_name in enumerate(self.tmp_shard_names, start=1):
            final_name = f"delta-{idx:05d}-of-{total:05d}.safetensors"
            rename_map[tmp_name] = final_name
            final_names.append(final_name)
            if not self.dry_run:
                os.replace(self.output_dir / tmp_name, self.output_dir / final_name)
        for entry in self.entries.values():
            entry["shard"] = rename_map[entry["shard"]]
        return final_names


def _enumerate_local_shards(expert_dir: Path) -> tuple[list[str], dict[str, str]]:
    root = expert_dir.expanduser().resolve()
    indexes = sorted(p for p in root.glob("*.safetensors.index.json") if not p.name.startswith("adapter_model"))
    if len(indexes) > 1:
        raise ValueError(f"multiple safetensors indexes in {root}")
    if indexes:
        wmap = read_json(indexes[0]).get("weight_map")
        if not isinstance(wmap, dict) or not wmap:
            raise ValueError(f"invalid weight_map in {indexes[0]}")
        shards = sorted(set(wmap.values()))
        return shards, wmap
    shards = sorted(p.name for p in root.glob("*.safetensors") if not p.name.startswith("adapter_model"))
    if not shards:
        raise ValueError(f"no safetensors shards found in {root}")
    wmap = {}
    for s in shards:
        for k in read_st_header(safe_child(root, s)):
            if k in wmap:
                raise ValueError(f"duplicate tensor key across shards: {k}")
            wmap[k] = s
    return shards, wmap


def _validate_inventory(
    base: Checkpoint,
    expert_keys: set[str],
    exclude_prefixes: tuple[str, ...],
    exclude_regexes: list[re.Pattern[str]],
) -> None:
    bkeys = {k for k in base.specs if not _should_exclude(k, exclude_prefixes, exclude_regexes)}
    ekeys = {k for k in expert_keys if not _should_exclude(k, exclude_prefixes, exclude_regexes)}
    if bkeys != ekeys:
        missing = sorted(bkeys - ekeys)[:8]
        extra = sorted(ekeys - bkeys)[:8]
        raise ValueError(
            f"expert tensor inventory differs from base (non-excluded): "
            f"missing={len(bkeys - ekeys)} {missing}; extra={len(ekeys - bkeys)} {extra}"
        )


def _process_shard_file(
    shard_path: Path,
    base: Checkpoint,
    writer: _DeltaShardWriter,
    stats: dict[str, int],
    *,
    exclude_prefixes: tuple[str, ...],
    exclude_regexes: list[re.Pattern[str]],
    atol: float,
    storage_mode: str,
    delta_dtype: torch.dtype | None,
    sparse_3d_threshold: float,
) -> None:
    hdr = read_st_header(shard_path)
    with safe_open(shard_path, framework="pt", device="cpu") as stream:
        for key in sorted(hdr):
            if _should_exclude(key, exclude_prefixes, exclude_regexes):
                stats["excluded_tensors"] += 1
                continue
            if key not in base.specs:
                raise ValueError(f"unexpected expert tensor not present in base: {key}")
            w_exp = stream.get_tensor(key)
            w_base = base.get(key)
            diff = _diff_single_tensor(
                key,
                w_base,
                w_exp,
                atol=atol,
                storage_mode=storage_mode,
                delta_dtype=delta_dtype,
                sparse_3d_threshold=sparse_3d_threshold,
            )
            del w_exp, w_base
            if diff is None:
                stats["skipped_identical_tensors"] += 1
                continue
            kind, tensors, entry = diff
            writer.add(key, tensors, entry)
            stats["touched_tensors"] += 1
            if kind.startswith("sparse_3d_"):
                stats["sparse_3d_tensors"] += 1
                stats["sparse_3d_changed_slices"] += int(entry["num_changed_experts"])
                stats["sparse_3d_total_slices"] += int(entry["num_experts"])
            else:
                stats["dense_delta_tensors"] += 1


def _build_manifest(
    base: Checkpoint,
    source_id: str,
    writer: _DeltaShardWriter,
    stats: dict[str, int],
    *,
    participation_mode: str,
    storage_mode: str,
    atol: float,
    sparse_3d_threshold: float,
    exclude_prefixes: tuple[str, ...],
    exclude_regex: list[str],
    elapsed_seconds: float,
) -> dict[str, Any]:
    base_total_bytes = sum(math.prod(v["shape"]) * BYTES[v["dtype"]] for v in base.specs.values())
    stored_bytes = writer.total_stored_bytes
    compression_ratio = round(base_total_bytes / stored_bytes, 3) if stored_bytes > 0 else float("inf")
    return {
        "format": SPARSE_DELTA_FORMAT,
        "schema_version": 1,
        "participation_mode": participation_mode,
        "storage_mode": storage_mode,
        "base_model_type": base.config.get("model_type"),
        "base_architectures": list(base.config.get("architectures") or []),
        "base_tensor_signature": _base_tensor_signature(base),
        "source_repo_or_path": source_id,
        "atol": float(atol),
        "sparse_3d_threshold": float(sparse_3d_threshold),
        "exclude_prefixes": list(exclude_prefixes),
        "exclude_regex": list(exclude_regex),
        "stats": {
            "base_total_tensors": len(base.specs),
            "base_total_bytes": int(base_total_bytes),
            **stats,
            "delta_tensor_bytes": int(stored_bytes),
            "compression_ratio": compression_ratio,
            "elapsed_seconds": round(elapsed_seconds, 2),
        },
        "entries": writer.entries,
    }


def verify_sparse_delta(
    base_dir: str | Path,
    delta_dir: str | Path,
    *,
    expert_dir: str | Path | None = None,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Fail-closed structural + optional exact tensor verification of a SparseDeltaCheckpoint."""
    base = Checkpoint(base_dir)
    reader = SparseDeltaCheckpoint(delta_dir, base)
    verified_tensors = 0
    max_abs_err = 0.0
    if expert_dir is not None:
        expert = Checkpoint(expert_dir)
        exclude_prefixes = tuple(reader.manifest.get("exclude_prefixes") or ())
        exclude_regexes = [re.compile(p) for p in (reader.manifest.get("exclude_regex") or ())]
        for key in sorted(base.specs):
            if _should_exclude(key, exclude_prefixes, exclude_regexes):
                continue
            expected = expert.get(key)
            actual = reader.get(key)
            if expected.shape != actual.shape:
                raise ValueError(f"verification shape mismatch for {key}")
            if expected.is_floating_point():
                err = float((expected.float() - actual.float()).abs().max().item()) if expected.numel() else 0.0
                max_abs_err = max(max_abs_err, err)
                tol = max(atol, 0.0) if reader.manifest.get("storage_mode", "value") == "value" else max(atol, 1e-2)
                if err > tol:
                    raise ValueError(f"verification error {err} > {tol} on {key}")
            else:
                if not torch.equal(expected, actual):
                    raise ValueError(f"verification exact mismatch on non-float tensor {key}")
            verified_tensors += 1
    return {
        "verified": True,
        "touched_keys": len(reader.touched_keys),
        "participation_mode": reader.participation_mode,
        "verified_against_expert_tensors": verified_tensors,
        "max_abs_error": max_abs_err,
    }


def extract_sparse_delta_local(
    base_dir: str | Path,
    expert_dir: str | Path,
    output_dir: str | Path,
    *,
    participation_mode: str = "full",
    storage_mode: str = "value",
    delta_dtype: str | None = None,
    atol: float = 0.0,
    sparse_3d_threshold: float = 0.5,
    exclude_prefixes: tuple[str, ...] = DEFAULT_EXCLUDE_PREFIXES,
    exclude_regex: list[str] | None = None,
    max_shard_gb: float = 4.0,
    allow_empty: bool = False,
    dry_run: bool = False,
    verify: bool = False,
    delete_source: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    if participation_mode not in VALID_PARTICIPATION_MODES:
        raise ValueError(f"invalid participation_mode: {participation_mode!r}")
    if storage_mode not in ("value", "delta"):
        raise ValueError(f"invalid storage_mode: {storage_mode!r}")
    parsed_delta_dtype = DTYPE_MAP[delta_dtype.lower()] if delta_dtype else None
    exclude_regex = list(exclude_regex or [])
    exclude_regexes = [re.compile(p) for p in exclude_regex]

    t0 = time.monotonic()
    base = Checkpoint(base_dir)
    exp_root = Path(expert_dir).expanduser().resolve()
    out_root = Path(output_dir).expanduser().resolve()
    if out_root == base.root or out_root == exp_root:
        raise ValueError("output_dir must be distinct from base_dir and expert_dir")
    if not dry_run and out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(f"output directory already exists and is non-empty: {out_root}")

    shards, wmap = _enumerate_local_shards(exp_root)
    _validate_inventory(base, set(wmap.keys()), exclude_prefixes, exclude_regexes)

    writer = _DeltaShardWriter(out_root, int(max_shard_gb * 1024**3), dry_run=dry_run)
    stats = {
        "touched_tensors": 0,
        "dense_delta_tensors": 0,
        "sparse_3d_tensors": 0,
        "sparse_3d_changed_slices": 0,
        "sparse_3d_total_slices": 0,
        "skipped_identical_tensors": 0,
        "excluded_tensors": 0,
    }
    for i, shard_name in enumerate(shards, start=1):
        _process_shard_file(
            safe_child(exp_root, shard_name),
            base,
            writer,
            stats,
            exclude_prefixes=exclude_prefixes,
            exclude_regexes=exclude_regexes,
            atol=atol,
            storage_mode=storage_mode,
            delta_dtype=parsed_delta_dtype,
            sparse_3d_threshold=sparse_3d_threshold,
        )
        if verbose and (i % 10 == 0 or i == len(shards)):
            print(
                f"[extract_sparse_delta] shard {i}/{len(shards)} "
                f"touched={stats['touched_tensors']} skipped={stats['skipped_identical_tensors']} "
                f"sparse3d={stats['sparse_3d_tensors']} stored_GiB={writer.total_stored_bytes / 1024**3:.3f}",
                flush=True,
            )

    if stats["touched_tensors"] == 0 and not allow_empty:
        raise ValueError(f"no changed tensors found between {exp_root} and {base.root}; refusing empty delta")

    writer.finalize_shard_names()
    manifest = _build_manifest(
        base,
        str(exp_root),
        writer,
        stats,
        participation_mode=participation_mode,
        storage_mode=storage_mode,
        atol=atol,
        sparse_3d_threshold=sparse_3d_threshold,
        exclude_prefixes=exclude_prefixes,
        exclude_regex=exclude_regex,
        elapsed_seconds=time.monotonic() - t0,
    )
    if not dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out_root / SPARSE_DELTA_MANIFEST, manifest)
        if verify:
            manifest["verification"] = verify_sparse_delta(
                base.root, out_root, expert_dir=exp_root, atol=atol
            )
        if delete_source:
            # Always perform structural verification before deleting source checkpoint
            if "verification" not in manifest:
                manifest["verification"] = verify_sparse_delta(base.root, out_root, atol=atol)
            shutil.rmtree(exp_root)
            manifest["source_deleted"] = True
    return manifest


def _hf_download_file(repo_id: str, filename: str, local_dir: Path, revision: str | None = None, token: str | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    kw: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "local_dir": str(local_dir),
    }
    if revision:
        kw["revision"] = revision
    if token:
        kw["token"] = token
    # huggingface_hub >= 0.23 dropped local_dir_use_symlinks; inspect signature safely
    import inspect

    sig = inspect.signature(hf_hub_download)
    if "local_dir_use_symlinks" in sig.parameters:
        kw["local_dir_use_symlinks"] = False
    downloaded = hf_hub_download(**kw)
    return Path(downloaded).resolve()


def extract_sparse_delta_hf_streaming(
    base_dir: str | Path,
    hf_repo: str,
    output_dir: str | Path,
    *,
    revision: str | None = None,
    token: str | None = None,
    staging_dir: str | Path | None = None,
    participation_mode: str = "full",
    storage_mode: str = "value",
    delta_dtype: str | None = None,
    atol: float = 0.0,
    sparse_3d_threshold: float = 0.5,
    exclude_prefixes: tuple[str, ...] = DEFAULT_EXCLUDE_PREFIXES,
    exclude_regex: list[str] | None = None,
    max_shard_gb: float = 4.0,
    allow_empty: bool = False,
    dry_run: bool = False,
    verify: bool = False,
    resume: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream-download ONE HF shard at a time, diff against base, and delete immediately."""
    if participation_mode not in VALID_PARTICIPATION_MODES:
        raise ValueError(f"invalid participation_mode: {participation_mode!r}")
    if storage_mode not in ("value", "delta"):
        raise ValueError(f"invalid storage_mode: {storage_mode!r}")
    parsed_delta_dtype = DTYPE_MAP[delta_dtype.lower()] if delta_dtype else None
    exclude_regex = list(exclude_regex or [])
    exclude_regexes = [re.compile(p) for p in exclude_regex]

    t0 = time.monotonic()
    base = Checkpoint(base_dir)
    out_root = Path(output_dir).expanduser().resolve()
    if out_root == base.root:
        raise ValueError("output_dir must be distinct from base_dir")
    progress_file = out_root / ".extract_progress.json"
    if not dry_run and out_root.exists() and any(out_root.iterdir()):
        if not (resume and progress_file.is_file()):
            raise FileExistsError(
                f"output directory already exists and is non-empty: {out_root} (pass --resume to continue)"
            )

    tmp_ctx = tempfile.TemporaryDirectory(prefix="unimerge_hf_stream_") if staging_dir is None else None
    stage_root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(staging_dir).expanduser().resolve()
    stage_root.mkdir(parents=True, exist_ok=True)
    try:
        # 1) Pre-flight metadata check BEFORE downloading any weight shard
        cfg_path = _hf_download_file(hf_repo, "config.json", stage_root, revision=revision, token=token)
        remote_cfg = read_json(cfg_path)
        if remote_cfg.get("quantization_config"):
            raise ValueError(f"quantized HF repo is not supported: {hf_repo}")
        if remote_cfg.get("model_type") != base.config.get("model_type"):
            raise ValueError(
                f"HF repo model_type mismatch: {hf_repo} has {remote_cfg.get('model_type')!r}, "
                f"base has {base.config.get('model_type')!r}"
            )
        try:
            idx_path = _hf_download_file(
                hf_repo, "model.safetensors.index.json", stage_root, revision=revision, token=token
            )
            wmap = read_json(idx_path).get("weight_map")
            if not isinstance(wmap, dict) or not wmap:
                raise ValueError(f"invalid model.safetensors.index.json in {hf_repo}")
            shards = sorted(set(wmap.values()))
            _validate_inventory(base, set(wmap.keys()), exclude_prefixes, exclude_regexes)
        except Exception as exc:
            # Single-shard checkpoint fallback
            if "404" in str(exc) or "EntryNotFoundError" in type(exc).__name__:
                shards = ["model.safetensors"]
            else:
                raise

        writer = _DeltaShardWriter(out_root, int(max_shard_gb * 1024**3), dry_run=dry_run)
        stats = {
            "touched_tensors": 0,
            "dense_delta_tensors": 0,
            "sparse_3d_tensors": 0,
            "sparse_3d_changed_slices": 0,
            "sparse_3d_total_slices": 0,
            "skipped_identical_tensors": 0,
            "excluded_tensors": 0,
        }
        completed_shards: set[str] = set()
        if resume and progress_file.is_file():
            prog = read_json(progress_file)
            completed_shards = set(prog.get("completed_shards") or [])
            writer.entries = dict(prog.get("entries") or {})
            writer.tmp_shard_names = list(prog.get("tmp_shard_names") or [])
            writer._shard_seq = len(writer.tmp_shard_names)
            writer.total_stored_bytes = int(prog.get("total_stored_bytes") or 0)
            stats.update(prog.get("stats") or {})
            if verbose:
                print(
                    f"[extract_sparse_delta] resuming {hf_repo}: {len(completed_shards)}/{len(shards)} shards done",
                    flush=True,
                )

        for i, shard_name in enumerate(shards, start=1):
            if shard_name in completed_shards:
                continue
            shard_path = _hf_download_file(hf_repo, shard_name, stage_root, revision=revision, token=token)
            try:
                _process_shard_file(
                    shard_path,
                    base,
                    writer,
                    stats,
                    exclude_prefixes=exclude_prefixes,
                    exclude_regexes=exclude_regexes,
                    atol=atol,
                    storage_mode=storage_mode,
                    delta_dtype=parsed_delta_dtype,
                    sparse_3d_threshold=sparse_3d_threshold,
                )
            finally:
                # Immediately unlink downloaded shard + any HF cache blob if inside stage_root
                try:
                    shard_path.unlink(missing_ok=True)
                except OSError:
                    pass
                local_copy = stage_root / shard_name
                if local_copy.exists() or local_copy.is_symlink():
                    try:
                        local_copy.unlink()
                    except OSError:
                        pass

            completed_shards.add(shard_name)
            if not dry_run and resume:
                writer.flush()
                out_root.mkdir(parents=True, exist_ok=True)
                _atomic_write_json(
                    progress_file,
                    {
                        "hf_repo": hf_repo,
                        "completed_shards": sorted(completed_shards),
                        "tmp_shard_names": writer.tmp_shard_names,
                        "total_stored_bytes": writer.total_stored_bytes,
                        "stats": stats,
                        "entries": writer.entries,
                    },
                )
            if verbose:
                print(
                    f"[extract_sparse_delta] {hf_repo} shard {i}/{len(shards)} ({shard_name}) "
                    f"touched={stats['touched_tensors']} skipped={stats['skipped_identical_tensors']} "
                    f"sparse3d={stats['sparse_3d_tensors']} stored_GiB={writer.total_stored_bytes / 1024**3:.3f}",
                    flush=True,
                )

        if stats["touched_tensors"] == 0 and not allow_empty:
            raise ValueError(f"no changed tensors found between {hf_repo} and {base.root}; refusing empty delta")

        writer.finalize_shard_names()
        manifest = _build_manifest(
            base,
            hf_repo,
            writer,
            stats,
            participation_mode=participation_mode,
            storage_mode=storage_mode,
            atol=atol,
            sparse_3d_threshold=sparse_3d_threshold,
            exclude_prefixes=exclude_prefixes,
            exclude_regex=exclude_regex,
            elapsed_seconds=time.monotonic() - t0,
        )
        if not dry_run:
            out_root.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(out_root / SPARSE_DELTA_MANIFEST, manifest)
            progress_file.unlink(missing_ok=True)
            if verify:
                manifest["verification"] = verify_sparse_delta(base.root, out_root, atol=atol)
        return manifest
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract a zero-copy SparseDeltaCheckpoint from a local or HF full checkpoint."
    )
    p.add_argument("--base", required=True, help="Path to local full Base checkpoint directory")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--expert", help="Path to local full expert checkpoint directory")
    src.add_argument("--hf-repo", help="Hugging Face repo_id to stream shard-by-shard")
    p.add_argument("--output", required=True, help="Destination SparseDeltaCheckpoint directory")
    p.add_argument("--revision", default=None, help="Optional HF branch/tag/commit revision")
    p.add_argument("--token", default=None, help="Optional HF access token (defaults to HF_TOKEN env)")
    p.add_argument("--staging-dir", default=None, help="Temporary single-shard staging directory for --hf-repo")
    p.add_argument(
        "--participation",
        choices=sorted(VALID_PARTICIPATION_MODES),
        default="full",
        help="Merge participation semantics: 'full' (bit-exact full parity) or 'active_only' (LoRA-like zero-dilution)",
    )
    p.add_argument(
        "--storage-mode",
        choices=("value", "delta"),
        default="value",
        help="'value' stores exact target BF16 weights (bit-exact, 0 rounding error); 'delta' stores residuals",
    )
    p.add_argument(
        "--delta-dtype",
        choices=("bf16", "fp16", "fp32"),
        default=None,
        help="Residual dtype when --storage-mode=delta (defaults to base tensor dtype)",
    )
    p.add_argument("--atol", type=float, default=0.0, help="Max abs diff threshold to treat a tensor/slice as identical")
    p.add_argument(
        "--sparse-3d-threshold",
        type=float,
        default=0.5,
        help="Compress 3D [E, out, in] tensors to row-sparse when changed fraction < threshold (0 disables)",
    )
    p.add_argument(
        "--exclude-prefix",
        action="append",
        dest="exclude_prefixes",
        default=None,
        help="Tensor key prefix to skip (repeatable; default: 'mtp.')",
    )
    p.add_argument(
        "--exclude-regex",
        action="append",
        default=[],
        help="Additional regex pattern of tensor keys to skip (repeatable)",
    )
    p.add_argument("--max-shard-gb", type=float, default=4.0, help="Target max GiB per output delta shard")
    p.add_argument("--allow-empty", action="store_true", help="Allow extraction when 0 tensors differ")
    p.add_argument("--dry-run", action="store_true", help="Compute exact compression stats without writing files")
    p.add_argument("--verify", action="store_true", help="Verify extracted SparseDeltaCheckpoint before exit")
    p.add_argument(
        "--delete-source",
        action="store_true",
        help="(--expert only) Delete source checkpoint directory ONLY after verified extraction",
    )
    p.add_argument("--resume", action="store_true", help="(--hf-repo only) Resume interrupted shard-by-shard extraction")
    p.add_argument("--quiet", action="store_true", help="Suppress per-shard progress logs")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    exclude_prefixes = tuple(args.exclude_prefixes) if args.exclude_prefixes is not None else DEFAULT_EXCLUDE_PREFIXES
    if args.expert:
        manifest = extract_sparse_delta_local(
            args.base,
            args.expert,
            args.output,
            participation_mode=args.participation,
            storage_mode=args.storage_mode,
            delta_dtype=args.delta_dtype,
            atol=args.atol,
            sparse_3d_threshold=args.sparse_3d_threshold,
            exclude_prefixes=exclude_prefixes,
            exclude_regex=args.exclude_regex,
            max_shard_gb=args.max_shard_gb,
            allow_empty=args.allow_empty,
            dry_run=args.dry_run,
            verify=args.verify,
            delete_source=args.delete_source,
            verbose=not args.quiet,
        )
    else:
        if args.delete_source:
            raise ValueError("--delete-source is only valid with --expert")
        manifest = extract_sparse_delta_hf_streaming(
            args.base,
            args.hf_repo,
            args.output,
            revision=args.revision,
            token=args.token,
            staging_dir=args.staging_dir,
            participation_mode=args.participation,
            storage_mode=args.storage_mode,
            delta_dtype=args.delta_dtype,
            atol=args.atol,
            sparse_3d_threshold=args.sparse_3d_threshold,
            exclude_prefixes=exclude_prefixes,
            exclude_regex=args.exclude_regex,
            max_shard_gb=args.max_shard_gb,
            allow_empty=args.allow_empty,
            dry_run=args.dry_run,
            verify=args.verify,
            resume=args.resume,
            verbose=not args.quiet,
        )
    summary = {
        "format": manifest["format"],
        "participation_mode": manifest["participation_mode"],
        "storage_mode": manifest["storage_mode"],
        "stats": manifest["stats"],
        "verification": manifest.get("verification"),
        "source_deleted": manifest.get("source_deleted", False),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
