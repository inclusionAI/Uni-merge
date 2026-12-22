"""Strict JSON, streaming digests, and non-overwriting output helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(text):
    def invalid(value):
        raise ValueError(f"non-finite JSON value: {value}")
    return json.loads(text, object_pairs_hook=unique_pairs, parse_constant=invalid)


def read_json(path):
    result = parse_json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"expected JSON object: {path}")
    return result


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def safe_child(root, name):
    if not isinstance(name, str) or not name or name in {".", ".."} or any(c in name for c in ("/", "\\", "\x00")):
        raise ValueError(f"expected a plain filename, not a path: {name!r}")
    result = root / name
    if result.is_symlink() or result.resolve().parent != root.resolve():
        raise ValueError(f"symlink or escaping path rejected: {result}")
    return result


def validate_output(output, sources):
    output = Path(output).resolve()
    for source in sources:
        source = Path(source).resolve()
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError(f"output overlaps source checkpoint: {output}")
    if output.exists():
        raise FileExistsError(f"output already exists; use a new directory: {output}")
    return output
