"""Check coordinate identities, not runtime tokenizer/processor equivalence."""

from __future__ import annotations

from .util import digest_json, read_json, safe_child


TOKEN_ATTRIBUTES = {"content", "single_word", "lstrip", "rstrip", "normalized", "special"}


def merge_pairs(rows, *, text=False):
    if text:
        rows = rows.splitlines()
    if not isinstance(rows, list):
        raise ValueError("BPE merges must be an ordered list")
    result = []
    for row in rows:
        if text and (not row.strip() or row.startswith("#version:")):
            continue
        pair = row.split() if isinstance(row, str) else row
        if not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(x, str) or not x for x in pair):
            raise ValueError("ambiguous BPE merge pair; no guessed conversion")
        result.append(pair)
    return result


def vocabulary(value):
    if not isinstance(value, dict) or not value or any(
        not isinstance(k, str) or type(v) is not int or v < 0 for k, v in value.items()
    ) or len(set(value.values())) != len(value):
        raise ValueError("invalid or colliding token-to-ID vocabulary")
    return dict(value)


def registry(reader):
    """Union tokenizer.json added tokens and tokenizer_config decoder by explicit ID.

    Serialization location may differ. No missing AddedToken attribute is guessed.
    Unknown references that could allocate a new token at runtime fail closed.
    """
    backend = read_json(safe_child(reader.root, "tokenizer.json"))
    token_config = read_json(safe_child(reader.root, "tokenizer_config.json"))
    model = backend.get("model", {})
    if model.get("type") != "BPE" or "merges" not in model:
        raise ValueError("qwen35 profile requires explicit BPE tokenizer.json")
    vocab = vocabulary(model.get("vocab"))
    merges = merge_pairs(model["merges"])
    if "vocab.json" in reader.assets and vocabulary(read_json(safe_child(reader.root, "vocab.json"))) != vocab:
        raise ValueError(f"internal vocab.json/tokenizer.json conflict: {reader.root}")
    if "merges.txt" in reader.assets:
        external = safe_child(reader.root, "merges.txt").read_text(encoding="utf-8")
        if merge_pairs(external, text=True) != merges:
            raise ValueError(f"internal BPE merge-order conflict: {reader.root}")

    added, registrations = {}, {}

    def add(identifier, item, source):
        if type(identifier) is not int or identifier < 0 or not isinstance(item, dict):
            raise ValueError("invalid explicit added-token ID/record")
        value = dict(item)
        embedded_id = value.pop("id", identifier)
        if type(embedded_id) is not int or embedded_id != identifier:
            raise ValueError("added-token decoder ID conflicts with record ID")
        tag = value.pop("__type", "AddedToken")
        if tag != "AddedToken" or set(value) != TOKEN_ATTRIBUTES:
            raise ValueError(f"incomplete/unknown added-token attributes at ID {identifier}; no defaults assumed")
        if not isinstance(value["content"], str) or not value["content"] or any(
            type(value[key]) is not bool for key in TOKEN_ATTRIBUTES - {"content"}
        ):
            raise ValueError(f"invalid added-token attributes at ID {identifier}")
        if identifier in added and added[identifier] != value:
            raise ValueError(f"internal added-token attribute conflict at ID {identifier}: {reader.root}")
        added[identifier] = value
        registrations.setdefault(str(identifier), []).append(source)

    tokens = backend.get("added_tokens", [])
    if not isinstance(tokens, list):
        raise ValueError("added_tokens must be a list")
    seen_backend = set()
    for item in tokens:
        identifier = item.get("id") if isinstance(item, dict) else None
        if type(identifier) is not int or identifier in seen_backend:
            raise ValueError("missing/duplicate backend added-token ID")
        seen_backend.add(identifier)
        add(identifier, item, "tokenizer.json")
    decoder = token_config.get("added_tokens_decoder", {})
    if not isinstance(decoder, dict):
        raise ValueError("added_tokens_decoder must be an object")
    for key, item in decoder.items():
        if not key.isdigit() or str(int(key)) != key:
            raise ValueError("added-token decoder keys must be canonical nonnegative IDs")
        add(int(key), item, "tokenizer_config.json")
    effective = dict(vocab)
    inverse = {v: k for k, v in effective.items()}
    for identifier, item in added.items():
        content = item["content"]
        if content in effective and effective[content] != identifier:
            raise ValueError(f"token content maps to conflicting IDs: {identifier}")
        if identifier in inverse and inverse[identifier] != content:
            raise ValueError(f"added-token ID collides with another token: {identifier}")
        effective[content], inverse[identifier] = identifier, content

    def check_reference(value, where):
        if value is None:
            return
        content = value.get("content") if isinstance(value, dict) else value
        if not isinstance(content, str) or content not in effective:
            raise ValueError(f"unregistered special-token reference {where}; could allocate a new ID")

    for field, value in token_config.items():
        if field.endswith("_token") and field not in {"add_bos_token", "add_eos_token"}:
            check_reference(value, field)
        elif field == "additional_special_tokens":
            if not isinstance(value, list):
                raise ValueError("additional_special_tokens must be a list")
            for item in value:
                check_reference(item, field)
        elif field == "extra_special_tokens":
            if isinstance(value, dict):
                items = value.values()
            elif isinstance(value, list):
                items = value
            else:
                raise ValueError("extra_special_tokens must be a mapping or list")
            for item in items:
                check_reference(item, field)
    if "added_tokens.json" in reader.assets:
        for token, identifier in read_json(safe_child(reader.root, "added_tokens.json")).items():
            if type(identifier) is not int or effective.get(token) != identifier:
                raise ValueError("added_tokens.json changes the effective token ID map")
    if "special_tokens_map.json" in reader.assets:
        for field, value in read_json(safe_child(reader.root, "special_tokens_map.json")).items():
            for item in value if isinstance(value, list) else [value]:
                check_reference(item, field)
    options = {k: v for k, v in model.items() if k not in {"vocab", "merges"}}
    return {"vocab": vocab, "merges": merges, "model_options": options,
            "effective": effective, "added": {str(k): v for k, v in added.items()},
            "registrations": registrations,
            "backend_added_count": len(tokens), "decoder_added_count": len(decoder)}


def validate_registries(readers):
    reference, reports = None, []
    for reader in readers:
        current = registry(reader)
        if reference is None:
            reference = current
        else:
            for field in ("vocab", "merges", "model_options", "effective", "added"):
                if current[field] != reference[field]:
                    raise ValueError(f"tokenizer coordinate contract differs ({field}): {reader.root}")
        text = reader.config["text_config"]
        count = text.get("vocab_size")
        if type(count) is not int or count <= max(current["effective"].values()):
            raise ValueError("effective token ID is outside text_config.vocab_size")
        tied = bool(reader.config.get("tie_word_embeddings", text.get("tie_word_embeddings", False)))
        for suffix in ("embed_tokens.weight", "lm_head.weight"):
            matches = [spec for key, spec in reader.specs.items() if not key.startswith("mtp.") and key.endswith(suffix)]
            if suffix == "lm_head.weight" and tied and len(matches) == 0:
                continue
            if len(matches) != 1 or matches[0]["shape"] != [count, text["hidden_size"]]:
                raise ValueError(f"cannot bind token coordinates to {suffix}")
        reports.append({"path": str(reader.root), "status": "RAW_REGISTRY_COORDINATES_MATCH_NOT_RUNTIME_EQUIVALENCE",
                        "vocab_count": len(current["vocab"]), "effective_count": len(current["effective"]),
                        "added_count": len(current["added"]), "backend_added_count": current["backend_added_count"],
                        "decoder_added_count": current["decoder_added_count"],
                        "fingerprints": {field: digest_json({"value": current[field]})
                                         for field in ("vocab", "merges", "model_options", "effective", "added")},
                        "added_token_registrations": current["registrations"]})
    return reports, reference["effective"]
