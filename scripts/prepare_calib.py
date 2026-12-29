#!/usr/bin/env python3
"""Build, import or validate local Uni-merge calibration inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from http.client import HTTPException
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.calibration_inputs import first_prompt
from core.checkpoint_audit.util import parse_json
from backends.smb.smb.data import input_record

UPSTREAM = "Upstream Dataset Terms"


def source(dataset, modality, license=UPSTREAM, config="default"):
    return dict(dataset=dataset, config=config, split="train", modality=modality, license=license)


CAULDRON = "HuggingFaceM4/the_cauldron"
ANCHOR = [
    source("databricks/databricks-dolly-15k", "LLM", "CC-BY-SA-3.0"),
    source(CAULDRON, "MLLM", config="vqav2"),
]
DOMAIN_REGISTRY = {
    "reasoning": source("openai/gsm8k", "LLM", "MIT", "main"),
    "code": source("ise-uiuc/Magicoder-OSS-Instruct-75K", "LLM", "MIT"),
    "ocr": source("HuggingFaceM4/DocumentVQA", "MLLM"),
    "gui": source("showlab/ShowUI-desktop", "MLLM"),
    "grounding": source(CAULDRON, "MLLM", config="visual7w"),
    "translation": source("Helsinki-NLP/opus-100", "LLM", "OPUS / Public", "en-zh"),
    "medical_text": source("openlifescienceai/medmcqa", "LLM", "Apache-2.0"),
    "medical_vl": source("flaviagiammarino/vqa-rad", "MLLM", "CC0-1.0"),
    "general_vqa": source("HuggingFaceM4/A-OKVQA", "MLLM"),
    "general_anchor": dict(source([s["dataset"] for s in ANCHOR], "Mixed (50% LLM + 50% MLLM)",
                                  "CC-BY-SA-3.0 + Upstream", [s["config"] for s in ANCHOR]),
                           sources=ANCHOR),
}
REFERENCE_KEYS = {"answer", "answers", "response", "solution", "ground_truth", "label", "cop",
                  "assistant", "correct_choice_idx", "direct_answers", "rationales", "bbox", "point"}


def pillow():
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Image verification requires Pillow. Install with python -m pip install pillow") from exc
    return Image


def verify_image(path):
    Image = pillow()
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
    except Exception as exc:
        raise ValueError(f"Unreadable image {path}: {exc}") from exc


def references(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in REFERENCE_KEYS or (key == "role" and child == "assistant"):
                yield "assistant" if key == "role" else key
            yield from references(child)
    elif isinstance(value, list):
        for child in value:
            yield from references(child)


def validate_jsonl(path, min_samples=1, check_images=True, strict_answer_free=False):
    errors, warnings, seen = [], [], set()
    usable = lines = duplicates = 0
    try:
        with Path(path).expanduser().open("rb") as stream:
            for lines, raw in enumerate(stream, 1):
                try:
                    row = parse_json(raw.decode("utf-8"))
                    record = input_record(row, "validate", path, lines)
                    keys = sorted(set(references(row)))
                    if keys:
                        msg = f"reference fields: {', '.join(keys)}"
                        if strict_answer_free:
                            raise ValueError(msg)
                        warnings.append(f"line {lines}: {msg}")
                    if record["images"]:
                        if check_images:
                            for image in record["images"]:
                                verify_image(image)
                    else:
                        prompt = record["system"], record["question"]
                        if prompt in seen:
                            duplicates += 1
                            continue
                        seen.add(prompt)
                    usable += 1
                except (ValueError, TypeError, RecursionError) as exc:
                    errors.append(f"line {lines}: {exc}")
    except OSError as exc:
        errors.append(str(exc))
    if duplicates:
        warnings.append(f"Skipped {duplicates} duplicate text prompts")
    if usable < min_samples:
        errors.append(f"Only {usable}/{min_samples} usable samples")
    return dict(path=str(path), ok=not errors, lines=lines, usable=usable, duplicates=duplicates,
                errors=errors, warnings=warnings)


def download(url, timeout, *, authenticate=False):
    request = Request(url, headers={"User-Agent": "UniMerge-PrepareCalib/1.1"})
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if authenticate and token:
        request.add_unredirected_header("Authorization", "Bearer " + token)
    for attempt in range(4):
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read()
        except (URLError, TimeoutError, HTTPException) as exc:
            if attempt == 3 or (isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504)):
                raise
            time.sleep(2 ** attempt)


def fetch_rows_page(dataset, config, split, offset, length, timeout=25):
    query = urlencode(dict(dataset=dataset, config=config, split=split, offset=offset,
                           length=min(100, max(1, length))))
    return json.loads(download("https://datasets-server.huggingface.co/rows?" + query,
                               timeout, authenticate=True))


def field(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Empty input field")
    return value.strip()


def format_row(domain, row, index=0):
    """Allowlist input fields. Return prompt and optional temporary image URL."""
    url = None
    if domain == "translation":
        lang, direction = ("zh", "Chinese text to English") if index % 2 else ("en", "English text to Chinese")
        question = f"Translate the following {direction}:\n" + field(row["translation"][lang])
    elif domain == "code":
        question = field(row["problem"])
    elif domain == "general_anchor" and "instruction" in row:
        question = field(row["instruction"])
        context = (row.get("context") or "").strip()
        if context:
            question += "\n\nContext:\n" + context
    elif domain in ("grounding", "general_anchor"):
        question = field(row["texts"][0]["user"])
        url = field(row["images"][0]["src"])
    else:
        if domain == "gui":
            question = "Locate the UI element described as: " + field(row["instruction"])
        else:
            question = field(row["question"])
        if domain in ("general_vqa", "medical_text"):
            choices = [row["op" + letter] for letter in "abcd"] if domain == "medical_text" else row.get("choices")
            if choices:
                if not isinstance(choices, list):
                    raise ValueError("Invalid choices")
                for i, option in enumerate(choices):
                    question += f"\n{chr(65+i)}. {field(option)}"
        if DOMAIN_REGISTRY[domain]["modality"] == "MLLM":
            url = field(row["image"]["src"])
    if "<image>" in question:
        raise ValueError("Unexpected placeholder in source text")
    return ("<image>\n" + question if url else question), url


def fetch_image(url, path, timeout):
    Image = pillow()
    if not url.startswith("https://"):
        return False
    try:
        data = download(url, timeout)
        with Image.open(BytesIO(data)) as image:
            image.verify()
        with Image.open(BytesIO(data)) as image:
            image.load()
            rgb = image.convert("RGB")
    except Exception:
        # Pillow plugins raise different exceptions for malformed streams.
        return False
    rgb.save(path, format="PNG")
    verify_image(path)
    return True


def pages(spec, quota, seed, timeout):
    """Walk the split once from a reproducible position, wrapping at the end."""
    def get(offset, count):
        return fetch_rows_page(spec["dataset"], spec["config"], spec["split"], offset, count, timeout)

    total = get(0, 1)["num_rows_total"]
    if quota > total:
        raise ValueError(f"{spec['dataset']} has only {total} training rows")
    offset = random.Random(seed).randrange(total)
    remaining = total
    while remaining:
        count = min(100, quota, total - offset, remaining)
        batch = get(offset, count)["rows"]
        if not batch or len(batch) > count:
            raise ValueError(f"Invalid training page for {spec['dataset']} at offset {offset}")
        yield [item["row"] for item in batch if not set(item.get("truncated_cells") or []) - REFERENCE_KEYS]
        step = len(batch)
        remaining -= step
        offset = (offset + step) % total


def collect(domain, spec, quota, seed, timeout, pool, staging, image_dir):
    def save(item):
        i, (_, url) = item
        path = staging / f"candidate-{i}"
        if fetch_image(url, path, timeout):
            return hashlib.sha256(path.read_bytes()).digest()
        return None

    records, seen = [], set()
    if not quota:
        return records
    visual = spec["modality"] == "MLLM"
    if visual:
        pillow()
    for batch in pages(spec, quota, seed, timeout):
        candidates = []
        for row in batch:
            try:
                question, url = format_row(domain, row, len(records))
                if bool(url) != visual or question in seen:
                    continue
                if not visual:
                    seen.add(question)
                    records.append({"question": question, "images": []})
                else:
                    candidates.append((question, url))
            except (KeyError, ValueError, IndexError, TypeError, AttributeError):
                continue
            if len(records) + len(candidates) == quota:
                break
        for i, digest in enumerate(pool.map(save, enumerate(candidates))):
            prompt = candidates[i][0], digest
            if digest is None or prompt in seen:
                continue
            seen.add(prompt)
            name = f"{len(records):05d}.png"
            (staging / f"candidate-{i}").replace(staging / name)
            records.append({"question": prompt[0], "images": [str(image_dir / name)]})
        if len(records) == quota:
            return records
    raise ValueError(f"{domain}: only {len(records)}/{quota} usable rows from {spec['dataset']}")


def atomic_write(path, data, *, replace=True):
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        if replace:
            tmp.replace(path)
        else:
            os.link(tmp, path)  # Publish only if the destination is still unused.
    finally:
        tmp.unlink(missing_ok=True)


def prepare_domain(domain, out, samples=256, seed=42, workers=4, timeout=25, overwrite=False):
    out = Path(out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = DOMAIN_REGISTRY[domain]
    target = out / f"{domain}.jsonl"
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists. Use --overwrite to replace it.")
    manifest = out / "manifest.json"
    metadata = json.loads(manifest.read_bytes()) if manifest.exists() else {}
    image_dir = (out / "images" / domain).resolve()
    with tempfile.TemporaryDirectory(dir=out) as work, ThreadPoolExecutor(workers) as pool:
        staging = Path(work)
        if domain == "general_anchor":
            text = collect(domain, ANCHOR[0], (samples + 1)//2, seed, timeout, pool, staging, image_dir)
            visual = collect(domain, ANCHOR[1], samples//2, seed, timeout, pool, staging, image_dir)
            rows = text + visual
            random.Random(seed).shuffle(rows)
        else:
            rows = collect(domain, spec, samples, seed, timeout, pool, staging, image_dir)
        for row in rows:
            first_prompt(row)
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        for image in staging.glob("*.png"):
            image_dir.mkdir(parents=True, exist_ok=True)
            image.replace(image_dir / image.name)
        atomic_write(target, data)
    entry = dict(spec, samples=samples, seed=seed, answer_free=True, jsonl_path=str(target),
                 sha256=hashlib.sha256(data).hexdigest(), created_at_utc=datetime.now(timezone.utc).isoformat())
    metadata[domain] = entry
    atomic_write(manifest, (json.dumps(metadata, indent=2) + "\n").encode())
    return entry


def import_mergebench(source, out, image_root=None, check_images=True):
    """Export prompts from one MergeBench-VL pool without modifying the download."""
    source = Path(source).expanduser().absolute()
    if image_root:
        root = Path(image_root).expanduser().resolve()
    else:
        parent2 = source.parent.parent
        parent3 = parent2.parent
        use_parent3 = not (parent2 / "image").is_dir() and (
            (parent3 / "image").is_dir() or parent3.name == "validation_dataset"
        )
        root = (parent3 if use_parent3 else parent2).resolve()
    target = Path(out).expanduser().resolve() / source.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"{target} exists. Choose a fresh output directory.")

    records = []
    skipped = 0
    with source.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            try:
                row = parse_json(raw.decode("utf-8"))
                system, question = first_prompt(row)
                # Some Chart queries embed earlier assistant replies in the prompt itself.
                if row.get("history_turns"):
                    skipped += 1
                    continue
                paths = row.get("images")
                if not isinstance(paths, list) or not paths:
                    raise ValueError("expected a nonempty images list")
                images = []
                for name in paths:
                    if not isinstance(name, str) or Path(name).is_absolute():
                        raise ValueError(f"expected a relative image path: {name!r}")
                    path = (root / name).resolve()
                    if not path.is_relative_to(root) or not path.is_file():
                        raise ValueError(f"expected an image file under {root}: {name!r}")
                    if check_images:
                        verify_image(path)
                    images.append(str(path))
                record = dict(question=question, images=images)
                if system is not None:
                    record["system"] = system
                input_record(record, "import", source, line)
                records.append(json.dumps(record, ensure_ascii=False) + "\n")
            except (ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"{source} line {line}: {exc}") from exc
    if not records:
        raise ValueError(f"{source}: no usable prompts")
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(target, "".join(records).encode("utf-8"), replace=False)
    return dict(path=str(target), imported=len(records), skipped_history=skipped)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list-domains", action="store_true")
    mode.add_argument("--domains", help="Comma-separated domain keys or all")
    mode.add_argument("--validate", nargs="+", metavar="PATH")
    mode.add_argument("--import-mergebench", nargs="+", metavar="JSONL",
                      help="Convert all eligible MergeBench-VL prompts to JSONL in --out")
    parser.add_argument("--image-root", help="Image path base for --import-mergebench "
                        "(default: validation_dataset/ directory above <model>/<pool>/ or <pool>/)")
    parser.add_argument("--samples", type=positive, help="Samples per domain for --domains (default: 256)")
    parser.add_argument("--out")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=positive, default=4)
    parser.add_argument("--timeout", type=float, default=25)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--min-samples", type=positive, help="Required count for --validate (default: 1)")
    parser.add_argument("--check-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-answer-free", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.image_root and not args.import_mergebench:
        parser.error("--image-root requires --import-mergebench")
    if args.import_mergebench:
        if not args.out or args.overwrite:
            parser.error("--import-mergebench requires --out DIR and does not overwrite files")
        if args.samples or args.min_samples:
            parser.error("Import includes all eligible rows. Use --validate --min-samples to check counts.")
        targets = [Path(args.out).expanduser() / Path(p).name for p in args.import_mergebench]
        if len(set(targets)) != len(targets):
            parser.error("Duplicate filenames. Import each MergeBench-VL pool into a separate directory.")
        for target in targets:
            if target.exists() or target.is_symlink():
                parser.error(f"{target} exists. Choose a fresh output directory.")
        results = [import_mergebench(p, args.out, args.image_root, args.check_images)
                   for p in args.import_mergebench]
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            for r in results:
                print(f"{r['path']}: {r['imported']} imported, {r['skipped_history']} with history skipped")
    elif args.list_domains:
        if args.json:
            print(json.dumps(DOMAIN_REGISTRY, indent=2))
        else:
            for key, spec in DOMAIN_REGISTRY.items():
                sources = ", ".join(f"{s['dataset']} ({s['config']}/train)" for s in spec.get("sources", [spec]))
                print(f"{key:15} {spec['modality']:24} {sources}")
    elif args.validate:
        results = [validate_jsonl(p, args.min_samples or 1, args.check_images, args.strict_answer_free)
                   for p in args.validate]
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            for r in results:
                print(f"{'PASS' if r['ok'] else 'FAIL'} {r['path']}: {r['usable']}/{r['lines']} usable")
                for level in ("errors", "warnings"):
                    for msg in r[level][:10]:
                        print(f"  {level}: {msg}")
        return int(any(not r["ok"] for r in results))
    else:
        if not args.out or not math.isfinite(args.timeout) or args.timeout <= 0:
            parser.error("--domains requires --out DIR and a positive finite timeout")
        domains = DOMAIN_REGISTRY if args.domains == "all" else dict.fromkeys(d.strip() for d in args.domains.split(","))
        for key in domains:
            if key not in DOMAIN_REGISTRY:
                parser.error(f"Unknown domain: {key}. See --list-domains")
            path = Path(args.out).expanduser() / f"{key}.jsonl"
            if path.exists() and not args.overwrite:
                raise FileExistsError(f"{path} exists. Use --overwrite to replace it.")
        result = {d: prepare_domain(d, args.out, args.samples or 256, args.seed, args.workers, args.timeout, args.overwrite)
                  for d in domains}
        print(json.dumps(result, indent=2) if args.json else "\n".join(r["jsonl_path"] for r in result.values()))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, KeyError, HTTPException) as error:
        sys.exit(f"Calibration failed: {error}")
