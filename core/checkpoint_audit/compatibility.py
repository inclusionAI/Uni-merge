"""Explicit Qwen3.5 shared-backbone/base-I/O contract; no global ignore list."""

from __future__ import annotations

import copy

from .checkpoints import FLOAT_DTYPES, architecture
from .tokenizer_contract import validate_registries
from .util import digest_json, read_json, safe_child


PROFILE = "qwen35_base_io_v1"
POLICY_FIELDS = {"profile", "input_contract", "mtp_policy", "expected_shared_tensors", "expected_base_mtp_tensors"}


def enabled(config):
    policy = config.get("compatibility")
    if policy is None:
        return False
    if not isinstance(policy, dict) or set(policy) != POLICY_FIELDS:
        raise ValueError("compatibility must contain exactly the registered policy fields")
    if policy["profile"] != PROFILE or policy["input_contract"] != "base_all_models" or policy["mtp_policy"] != "copy_base_exclude_from_merge":
        raise ValueError("unknown compatibility or input/MTP policy")
    for field in ("expected_shared_tensors", "expected_base_mtp_tensors"):
        if type(policy[field]) is not int or policy[field] < 1:
            raise ValueError(f"{field} must be a positive integer")
    return True


def normalized_config(raw):
    value = copy.deepcopy(architecture(raw))
    if value.get("model_type") != "qwen3_5" or value.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError("qwen35 profile only supports Qwen3_5ForConditionalGeneration")
    text, vision = value.get("text_config"), value.get("vision_config")
    if not isinstance(text, dict) or text.get("model_type") != "qwen3_5_text" or not isinstance(vision, dict):
        raise ValueError("missing Qwen3.5 text/vision structural configs")
    changes = []
    if "hidden_size" in value:
        if type(value["hidden_size"]) is not int or value["hidden_size"] != text.get("hidden_size"):
            raise ValueError("top-level hidden_size conflicts with text_config")
        value.pop("hidden_size")
        changes.append("top-level hidden_size verified as duplicate of text_config")
    if vision.get("model_type") not in {"qwen3_5", "qwen3_5_vision"}:
        raise ValueError("unexpected vision_config.model_type")
    vision["model_type"] = "qwen3_5_vision"
    changes.append("vision model_type serialized alias normalized for comparison only")
    mtp_layers = text.pop("mtp_num_hidden_layers", None)
    if type(mtp_layers) is not int or mtp_layers not in {0, 1}:
        raise ValueError("only explicitly declared 0/1 MTP layers supported by this profile")
    changes.append(f"mtp_num_hidden_layers={mtp_layers}: compared separately against weight inventory")
    for field in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if field in value:
            value.pop(field)
            changes.append(f"top-level {field} replaced at inference by explicit base generation contract")
    rope_candidates = []
    for field in ("rope_scaling", "rope_parameters"):
        if field not in text:
            continue
        rope = text.pop(field)
        if not isinstance(rope, dict) or not rope:
            raise ValueError("RoPE parameters must be explicit, nonempty flat dictionaries")
        rope = copy.deepcopy(rope)
        if "type" in rope:
            old_type = rope.pop("type")
            if "rope_type" in rope and rope["rope_type"] != old_type:
                raise ValueError("conflicting RoPE type aliases")
            rope["rope_type"] = old_type
        for key in ("rope_theta", "partial_rotary_factor"):
            if key in text:
                if key in rope and rope[key] != text[key]:
                    raise ValueError(f"conflicting RoPE {key} values")
                rope[key] = text[key]
        if "rope_theta" not in rope or "rope_type" not in rope:
            raise ValueError("no RoPE defaults are guessed")
        rope_candidates.append(rope)
    if not rope_candidates or any(r != rope_candidates[0] for r in rope_candidates[1:]):
        raise ValueError("missing or conflicting RoPE representations")
    for key in ("rope_theta", "partial_rotary_factor"):
        text.pop(key, None)
    text["rope_parameters"] = rope_candidates[0]
    changes.append("RoPE aliases/field locations normalized with values retained and conflicts rejected")
    return value, changes


def differing_paths(left, right, prefix="", limit=16):
    result = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            path = prefix + "/" + key
            if key not in left or key not in right:
                result.append(path)
            else:
                result.extend(differing_paths(left[key], right[key], path, limit))
            if len(result) >= limit:
                break
    elif left != right:
        result.append(prefix or "/")
    return result[:limit]


def validate(readers, config):
    if not enabled(config):
        raise ValueError("explicit qwen35 compatibility policy required")
    policy, base = config["compatibility"], readers[0]
    mtp_keys = {key for key in base.specs if key.startswith("mtp.")}
    shared = set(base.specs) - mtp_keys
    if len(shared) != policy["expected_shared_tensors"] or len(mtp_keys) != policy["expected_base_mtp_tensors"]:
        raise ValueError("shared/MTP tensor counts differ from the explicitly audited pair")
    if base.config.get("text_config", {}).get("mtp_num_hidden_layers") != 1:
        raise ValueError("base MTP policy requires an existing one-layer base MTP branch")
    normalized, notes = [], []
    for reader in readers:
        canonical, changes = normalized_config(reader.config)
        normalized.append(canonical)
        notes.append({"path": str(reader.root), "normalizations": changes,
                      "declared_mtp_layers": reader.config["text_config"]["mtp_num_hidden_layers"],
                      "actual_mtp_keys": len([k for k in reader.specs if k.startswith("mtp.")])})
    for reader, canonical in zip(readers[1:], normalized[1:]):
        # Config serialization differences do not block parameter merging.
        # Keep differences in the audit; tensor keys/shapes remain mandatory below.
        notes[readers.index(reader)]["config_differences"] = differing_paths(normalized[0], canonical)
        if set(reader.specs) != shared:
            extra = sorted(set(reader.specs) - shared)[:8]
            missing = sorted(shared - set(reader.specs))[:8]
            raise ValueError(f"expert must match ALL non-MTP keys exactly; extra={extra}; missing={missing}")
        for key in shared:
            a, b = base.specs[key], reader.specs[key]
            floating = a["dtype"] in FLOAT_DTYPES and b["dtype"] in FLOAT_DTYPES
            if a["shape"] != b["shape"] or (not floating and a["dtype"] != b["dtype"]):
                raise ValueError(f"shared tensor shape/type differs: {key}")
    registries, effective = validate_registries(readers)
    required = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
    if not required.issubset(base.assets) or not {"preprocessor_config.json", "processor_config.json"} & set(base.assets):
        raise ValueError("base input contract requires tokenizer, chat template, generation and processor sidecars")
    generation_path = base.root / "generation_config.json"
    if generation_path.is_file():
        generation = read_json(generation_path)
    else:
        # A standalone GenerationConfig is optional in HF checkpoints.
        text_config = base.config.get("text_config", {})
        generation = {key: base.config.get(key, text_config.get(key))
                      for key in ("bos_token_id", "eos_token_id", "pad_token_id")}
        generation_path = base.root / "config.json"
    known_ids = set(effective.values())
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if key not in generation or generation[key] is None:
            continue  # Unspecified optional token IDs use the model/runtime defaults.
        ids = generation[key] if isinstance(generation[key], list) else [generation[key]]
        if not ids or any(type(i) is not int or i not in known_ids for i in ids):
            raise ValueError(f"base generation {key} references an unknown token ID")
    contract = {"schema_version": 1, "profile": PROFILE, "input_model": str(base.root),
                "input_assets_sha256": base.assets,
                "generation_config": str(generation_path),
                "generation_config_sha256": base.assets[generation_path.name],
                "mtp_enabled": False, "runtime_equivalence_claim": False,
                "native_controls": "native tokenizer/processor/template; SAME base generation and MTP disabled"}
    contract["contract_id"] = digest_json(contract)
    source_differences = [{"path": str(r.root), "different_or_missing_assets": [
        name for name in sorted(set(base.assets) | set(r.assets)) if base.assets.get(name) != r.assets.get(name)]}
        for r in readers[1:]]
    return {"profile": PROFILE, "status": "SHARED_PARAMETER_COORDINATES_WITH_EXPLICIT_BASE_IO_NOT_NATIVE_EQUIVALENCE",
            "shared_tensors": len(shared), "base_mtp_tensors": len(mtp_keys), "base_mtp_keys": sorted(mtp_keys),
            "mtp_policy": policy["mtp_policy"], "normalized_structure_sha256": digest_json(normalized[0]),
            "model_normalizations": notes, "tokenizer_registries": registries,
            "source_sidecar_differences": source_differences, "input_contract": contract,
            "warnings": ["OCR/expert MTP declarations may be stale; actual key inventory controls merging.",
                         "Tokenizer pipeline and processor/template equivalence is NOT asserted.",
                         "Evaluate experts with base input protocol and separately with native input controls."]}
