#!/usr/bin/env python3
"""Discover same-base experts and plan or run a local Uni-merge workflow."""
import argparse
import json
from http.client import HTTPException
import math
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import baseline
from scripts.prepare_calib import DOMAIN_REGISTRY, positive, validate_jsonl

ROUTES = {
    "math_formal": "reasoning", "ifeval_safety": "reasoning", "tool_struct": "reasoning",
    "writing_rp": "reasoning", "finance_law": "reasoning", "security_web3": "reasoning",
    "coding_swe": "code", "ocr_doc_chart": "ocr", "gui_web": "gui", "game_interactive": "gui",
    "fine_grained_spatial": "grounding", "embodied_robotics": "grounding",
    "multilingual_rag": "translation",
}
VERTICAL = {"translation", "medical_vl", "medical_text", "general_vqa"}
PERMISSIVE = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc0-1.0", "isc", "unlicense"}
ATTRIBUTION = {"cc-by-4.0", "cc-by-3.0", "cc-by-sa-4.0", "cc-by-sa-3.0"}


def load_radar_catalog(path=None):
    text = (Path(path).expanduser() if path else ROOT / "docs/index.html").read_text(encoding="utf-8")
    match = re.search(r"""<script\b[^>]*\bid=["']radar-data["'][^>]*>(.*?)</script>""", text, re.S)
    records = json.loads(match[1] if match else text)
    if not isinstance(records, list) or not all(isinstance(r, dict) and r.get("repo") for r in records):
        raise ValueError("Expected a Radar JSON array or HTML with radar-data")
    return records


def audit_license(license):
    token = str(license or "").strip().lower()
    if token in PERMISSIVE:
        status, note = "permissive", "Retain upstream notices."
    elif token in ATTRIBUTION:
        status, note = "attribution", "Attribution notice required. Check share-alike terms."
    elif any(key in token for key in ("openrail", "ocria", "non-commercial", "nc", "gpl",
                                      "llama", "qwen-research", "other")):
        status, note = "restricted", "WARNING: review derivative-use restrictions before redistribution."
    else:
        status, note = "unspecified", "Verify upstream terms manually before redistribution."
    return dict(license=license, status=status, note=note)


def infer_calibration_domain(role="", repo_or_path="", modality="LLM", domain=None):
    visual = modality == "MLLM"
    default = "general_vqa" if visual else "reasoning"
    medical = "medical_vl" if visual else "medical_text"
    if domain == "medical_bio":
        return medical
    if domain == "ecommerce":
        return default
    if domain in ROUTES:
        return ROUTES[domain]
    for name in (role, Path(repo_or_path).name):
        name = name.lower().replace("_", "-")
        for pattern, key in [
            ("ocr|doc|chart", "ocr"), (r"gui|\b(os|ui)\b|screen|web", "gui"),
            ("ground|spatial|robo|embodied|3d|zoom", "grounding"), ("code|swe|coder", "code"),
            ("math|reason|think|r1|ifeval", "reasoning"), ("med|bio|clinic|health", medical),
            ("translat|afrique|multi|lang|arab|jap|kor", "translation"),
            (r"ecom|vqa|vision|vl|omni", "general_vqa"),
        ]:
            if re.search(pattern, name):
                return key
    return default


def discover(args):
    domains = {key.strip().lower() for part in args.domain for key in part.split(",")}
    allowed = {s.strip().lower() for s in args.license_allow.split(",")} if args.license_allow else None
    results = []
    for row in load_radar_catalog(args.catalog):
        if not any(args.base.lower() in row.get(k, "").lower() for k in ("verifiedBase", "scale")):
            continue
        if any(v != "all" and row.get(k) != v for k, v in (("modality", args.modality), ("tier", args.tier))):
            continue
        if domains and row["domain"].lower() not in domains:
            continue
        if not any(args.query.lower() in str(row.get(k, "")).lower() for k in ("repo", "domain", "bench", "benchesA")):
            continue
        audit = audit_license(row.get("lic"))
        if allowed is not None and (audit["status"] in ("restricted", "unspecified")
                                    or row["lic"].lower() not in allowed):
            continue
        key = infer_calibration_domain("", row["repo"], row["modality"], row["domain"])
        results.append(dict(row, license_status=audit["status"], calibration_domain=key))
    return sorted(results, key=lambda r: r.get(args.sort, 0), reverse=True)[:args.limit]


def read_inventory(path):
    index = path / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_bytes())["weight_map"]
        return list(mapping), all((path / shard).is_file() for shard in set(mapping.values()))
    weights = path / "model.safetensors"
    if not weights.is_file():
        return [], False
    with weights.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header: {weights}")
        length, = struct.unpack("<Q", prefix)
        if not 0 < length <= 100_000_000:
            raise ValueError(f"Invalid safetensors header length: {weights}")
        raw = stream.read(length)
        if len(raw) != length:
            raise ValueError(f"Truncated safetensors header: {weights}")
        header = json.loads(raw)
    return [k for k in header if k != "__metadata__"], True


def card_license(path):
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        front = re.match(r"^---[ \t]*\n(.*?)\n---(?:\n|$)", text, re.S)
        if front:
            match = re.search(r"^license:[ \t]*([^#\n]+)", front[1], re.M)
            if match:
                return match[1].strip(" \t'\"")
    return None


def profile_checkpoint(source, role, catalog, offline=False):
    path = Path(source).expanduser()
    local = path.is_dir()
    remote = not path.exists() and re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]*", source)
    repo = source if remote else "/".join(path.resolve().parts[-2:])
    radar = next((r for r in catalog if r["repo"].lower() == repo.lower()), {})
    config, tags, gated, warnings = {}, [], None, []
    license = radar.get("lic")
    keys, complete, guidance = [], False, None
    if local:
        if (path / "config.json").is_file():
            config = json.loads((path / "config.json").read_bytes())
        keys, complete = read_inventory(path)
        license = card_license(path / "README.md") or license
    elif remote:
        path = Path("checkpoints") / source
        guidance = shlex.join(["hf", "download", source, "--local-dir", str(path.resolve())])
        if not offline:
            try:
                request = Request("https://huggingface.co/api/models/" + source,
                                  headers={"User-Agent": "UniMerge-AutoMerge/1.1"})
                with urlopen(request, timeout=5) as response:
                    info = json.load(response)
                config = info.get("config") or {}
                tags, gated = info.get("tags") or [], info.get("gated")
                license = (info.get("cardData") or {}).get("license") or license
            except (OSError, ValueError, AttributeError, HTTPException) as exc:
                warnings.append(f"HF metadata unavailable for {source}: {exc}")
    visual = any(k.startswith(("model.visual.", "visual.")) for k in keys)
    if keys:
        modality = "MLLM" if visual else "LLM"
    else:
        guess = infer_calibration_domain(role, source)
        multimodal = (config.get("vision_config") is not None or "image-text-to-text" in tags
                      or DOMAIN_REGISTRY[guess]["modality"] == "MLLM"
                      or re.search(r"vl|vision|vqa|omni", role + " " + Path(source).name, re.I))
        modality = radar.get("modality") or ("MLLM" if multimodal else "LLM")
    model_type, architectures = config.get("model_type"), config.get("architectures") or []
    supported_types = {"qwen3_5", "qwen3_5_moe", "qwen3_vl_moe", "qwen3_moe", "qwen2_moe", "qwen4_moe", "qwen4_exp"}
    supported_archs = {
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3MoeForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
    }
    mismatch = bool((model_type and model_type not in supported_types) or
                    (architectures and not any(a in supported_archs for a in architectures)))
    if mismatch:
        warnings.append(f"Architecture mismatch for {source}: {model_type} {architectures}. "
                        f"Supported model_types: {sorted(supported_types)}.")
    ready = bool(local and config and complete and keys)
    if not ready:
        warnings.append(guidance or f"Missing local config or safetensors files at {path.resolve()}")
    domain = infer_calibration_domain(role, source, modality, radar.get("domain"))
    return dict(role=role, source=source, path=str(path.resolve()), local_ready=ready,
                download_command=guidance, model_type=model_type, architectures=architectures,
                vision_config=config.get("vision_config"), architecture_mismatch=mismatch,
                has_visual_weights=visual if keys else None, has_mtp_weights=any(k.startswith("mtp.") for k in keys)
                if keys else None, tensor_count=len(keys), modality=modality, tags=tags, gated=gated,
                verifiedBase=radar.get("verifiedBase"), domain=radar.get("domain"),
                tier=radar.get("tier"), calibration_domain=domain, license=audit_license(license),
                warnings=warnings)


def recommend_strategy(experts, args):
    method = args.baseline
    tiers = {x["tier"] for x in experts}
    if method == "auto":
        if args.objective == "data_free":
            method = "wudi"
        elif args.objective == "general_retention" or (
                args.objective == "balanced" and (len(experts) >= 8 or {"vertical", "general"} <= tiers)):
            method = "calibflow"
        else:
            method = "cads-flow"
    scope = args.parameter_scope
    modalities = {x["modality"] for x in experts}
    if scope == "auto":
        scope = "with-vision" if "MLLM" in modalities else "without-vision"
    policy = None
    if method in baseline.CADS_METHODS and scope == "with-vision":
        policy = "exclude_text_only" if "LLM" in modalities else "include_all"
    samples = None
    if method in baseline.SAMPLES:
        samples = args.samples_per_expert or baseline.SAMPLES[method]
    return dict(baseline=method, parameter_scope=scope, visual_policy=policy, samples_per_expert=samples,
                lambda_gen=args.lambda_gen if method == "calibflow" else None)


def pairs(values):
    result = {}
    for item in values:
        name, _, source = item.partition("=")
        name = name.lower()
        if not source or name in result:
            raise ValueError("Expected distinct ROLE=SOURCE entries")
        baseline.pairs([name + "=" + str(ROOT)], "expert")
        result[name] = source
    return result


def release_note(profiles):
    statuses = {p["license"]["status"] for p in profiles}
    if statuses == {"permissive"}:
        return "All specialists and the base report permissive licenses. Preserve upstream notices."
    notes = []
    if all(p["license"]["status"] == "permissive" for p in profiles[1:]):
        notes.append("All experts report permissive licenses. Review the base separately.")
    if "restricted" in statuses:
        notes.append("Restricted terms detected. Check derivative rights before release and review license: other.")
    if "attribution" in statuses:
        notes.append("Include attribution and check share-alike requirements.")
    if "unspecified" in statuses:
        notes.append("Manual upstream license verification required before public redistribution.")
    return " ".join(notes)


def build_plan(args):
    baseline.gpus(args.gpus)
    if not math.isfinite(args.lambda_gen) or args.lambda_gen < 0:
        raise ValueError("--lambda-gen must be finite and nonnegative")
    entries = args.expert
    if args.experts_json:
        data = json.loads(Path(args.experts_json).expanduser().read_bytes())
        if isinstance(data, dict):
            entries = [f"{k}={v}" for k, v in data.items()]
        else:
            entries = [x["name"] + "=" + x["path"] for x in data]
    sources = pairs(entries)
    if len(sources) < 2:
        raise ValueError("At least two experts required")
    overrides = pairs(args.dataset)
    if overrides.keys() - sources.keys():
        raise ValueError("Each --dataset needs a matching expert role")
    catalog = load_radar_catalog(args.catalog)
    base = profile_checkpoint(args.base, "base", catalog, args.offline)
    experts = [profile_checkpoint(src, role, catalog, args.offline) for role, src in sources.items()]
    profiles = [base, *experts]
    if len({p["path"] for p in profiles}) != len(profiles):
        raise ValueError("Source checkpoints must be distinct")
    calib = Path(args.calib_dir).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    for expert in experts:
        inferred = expert["calibration_domain"]
        value = overrides.get(expert["role"], inferred)
        if value in DOMAIN_REGISTRY:
            expert["calibration_domain"] = value
            expert["dataset"] = str(calib / (value + ".jsonl"))
        elif value.endswith(".jsonl") or (Path(value).is_absolute() and Path(value).is_file()):
            expert["calibration_domain"] = None
            expert["dataset"] = str(Path(value).expanduser().resolve())
        else:
            raise ValueError(f"Unknown calibration domain or JSONL file: {value}")
        if not expert["tier"]:
            route = expert["calibration_domain"] or inferred
            expert["tier"] = "vertical" if route in VERTICAL else "general"
    strategy = recommend_strategy(experts, args)
    method, samples = strategy["baseline"], strategy["samples_per_expert"]
    command = ["python", "scripts/merge.py", "--baseline", method, "--base", base["path"]]
    required, domains = {}, {}
    for expert in experts:
        role = expert["role"]
        command += ["--expert", role + "=" + expert["path"]]
        if samples:
            command += ["--dataset", role + "=" + expert["dataset"]]
            required[expert["dataset"]] = samples
            if expert["calibration_domain"]:
                domains[expert["calibration_domain"]] = samples
        else:
            expert["dataset"] = None
    if samples:
        command += ["--samples-per-expert", str(samples)]
    command += ["--parameter-scope", strategy["parameter_scope"]]
    if strategy["visual_policy"]:
        command += ["--visual-policy", strategy["visual_policy"]]
    if method == "calibflow":
        command += ["--lambda-gen", str(args.lambda_gen)]
        if args.lambda_gen > 0:
            anchor = str(calib / "general_anchor.jsonl")
            command += ["--general-data", anchor, "--general-samples", str(args.general_samples)]
            domains["general_anchor"] = required[anchor] = max(args.general_samples, required.get(anchor, 0))
    command += ["--gpus", args.gpus, "--output", str(output)]
    missing = [name for name in domains if not (calib / (name + ".jsonl")).is_file()]

    def prepare(keys):
        if not keys:
            return ""
        return shlex.join(["python", "scripts/prepare_calib.py", "--domains", ",".join(keys),
                           "--samples", str(max(domains[k] for k in keys)), "--out", str(calib)])
    warnings = [w for p in profiles for w in p["warnings"]]
    expected = {p["verifiedBase"].lower() for p in experts if p["verifiedBase"]}
    if len(expected) > 1 or (expected and base["download_command"] and args.base.lower() not in expected):
        warnings.append("Radar shared base mismatch: " + ", ".join(sorted(expected)))
        base["architecture_mismatch"] = True
    missing_files = [p for p in required if not Path(p).is_file()]
    return dict(**strategy, base=base, experts=experts, output=str(output), gpus=args.gpus,
                recommended_release_license_note=release_note(profiles), warnings=warnings,
                required_datasets=required, missing_datasets=missing_files, calibration_domains=list(domains),
                prepare_calib_command=prepare(domains), prepare_missing_command=prepare(missing),
                merge_command=shlex.join(command),
                dry_run_command=shlex.join(command + ["--dry-run"]),
                cache_note="Optional --cads-gram-cache for multi-λ sweeps only. Use fast local scratch with a frozen anchor.")


def markdown(plan):
    tick = chr(96)
    lines = ["# Uni-merge plan", "", f"**{plan['baseline']}** · {plan['parameter_scope']} · GPUs {plan['gpus']}", ""]
    for p in [plan["base"], *plan["experts"]]:
        audit = p["license"]
        route = " → " + p["dataset"] if p.get("dataset") else ""
        lines.append(f"- {p['role']} · {p['source']} ({p['modality']}){route} · "
                     f"{audit['license'] or 'unknown'} [{audit['status']}] {audit['note']}")
    lines += ["", plan["recommended_release_license_note"], ""]
    for warning in plan["warnings"]:
        lines.append(("- Download with " + tick + warning + tick) if warning.startswith("hf download")
                     else "- " + warning)
    lines += ["- Missing dataset: " + p for p in plan["missing_datasets"]]
    for label, key in [("Prepare missing domains", "prepare_missing_command"), ("Dry run", "dry_run_command"),
                       ("Merge", "merge_command")]:
        if plan[key]:
            lines += ["", "## " + label, "", tick * 3 + "sh", plan[key], tick * 3]
    return "\n".join(lines + ["", plan["cache_note"], ""])


def invoke(command):
    subprocess.run([sys.executable, *shlex.split(command)[1:]], cwd=ROOT, stdout=sys.stderr, check=True)


def run_plan(args):
    plan = build_plan(args)
    if args.prepare_calib and plan["prepare_missing_command"]:
        invoke(plan["prepare_missing_command"])
        plan["missing_datasets"] = [p for p in plan["required_datasets"] if not Path(p).is_file()]
        plan["prepare_missing_command"] = ""
    report = markdown(plan)
    payload = json.dumps(plan, ensure_ascii=False, indent=2)
    if args.write_plan:
        path = Path(args.write_plan).expanduser()
        if path.suffix not in (".md", ".json"):
            raise ValueError("--write-plan expects a .json or .md path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report if path.suffix == ".md" else payload + "\n", encoding="utf-8")
    print(payload if args.json else report, flush=True)
    if args.run_dry_run or args.execute:
        if any(not p["local_ready"] or p["architecture_mismatch"] for p in [plan["base"], *plan["experts"]]):
            raise ValueError("Supply complete, compatible local checkpoints. " + " ".join(plan["warnings"]))
        if plan["missing_datasets"]:
            raise ValueError("Use --prepare-calib or supply local files: " + ", ".join(plan["missing_datasets"]))
        for path, quota in plan["required_datasets"].items():
            result = validate_jsonl(path, quota, strict_answer_free=True)
            if not result["ok"]:
                raise ValueError(path + ": " + " / ".join(result["errors"][:3]))
        invoke(plan["dry_run_command"])
        if args.execute:
            invoke(plan["merge_command"])


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    search = actions.add_parser("discover", help="Rank specialists from the Expert Radar")
    search.add_argument("--base", default="")
    search.add_argument("--modality", choices=["all", "LLM", "MLLM"], default="all")
    search.add_argument("--tier", choices=["all", "general", "vertical"], default="all")
    search.add_argument("--domain", action="append", default=[])
    search.add_argument("--query", default="")
    search.add_argument("--license-allow")
    search.add_argument("--sort", choices=["dl30", "likes"], default="dl30")
    search.add_argument("--limit", type=positive, default=15)
    plan = actions.add_parser("plan", help="Profile checkpoints and generate local commands")
    for command in (search, plan):
        command.add_argument("--catalog", help="Radar JSON or HTML override")
        command.add_argument("--json", action="store_true")
    plan.add_argument("--base", required=True)
    group = plan.add_mutually_exclusive_group(required=True)
    group.add_argument("--expert", action="append", metavar="ROLE=SOURCE")
    group.add_argument("--experts-json", help="JSON role mapping or list of name/path objects")
    plan.add_argument("--dataset", action="append", default=[], metavar="ROLE=DOMAIN_OR_JSONL")
    plan.add_argument("--objective", choices=["balanced", "general_retention", "data_free", "fast"], default="balanced")
    plan.add_argument("--baseline", choices=["auto", *baseline.METHOD_CHOICES], default="auto")
    plan.add_argument("--parameter-scope", choices=["auto", "with-vision", "without-vision"], default="auto")
    plan.add_argument("--calib-dir", default="./calib_data")
    plan.add_argument("--samples-per-expert", type=positive)
    plan.add_argument("--lambda-gen", type=float, default=1.0)
    plan.add_argument("--general-samples", type=positive, default=256)
    plan.add_argument("--gpus", default="0,1,2,3")
    plan.add_argument("--output", default="./outputs/unimerge-auto/model")
    plan.add_argument("--write-plan")
    plan.add_argument("--offline", action="store_true", help="Skip model metadata API requests")
    plan.add_argument("--prepare-calib", action="store_true", help="Download missing built-in calibration data")
    plan.add_argument("--run-dry-run", action="store_true", help="Validate local inputs and run launcher preflight")
    plan.add_argument("--execute", action="store_true", help="Run the real merge after preflight")
    return cli


def main():
    args = parser().parse_args()
    if args.action == "plan":
        return run_plan(args)
    rows = discover(args)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print("Repo | Base | Modality | Tier | Domain | License | 30d | Likes | Calibration")
        for row in rows:
            print("{repo} | {verifiedBase} | {modality} | {tier} | {domain} | {lic} [{license_status}] "
                  "| {dl30} | {likes} | {calibration_domain}".format(**row))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Auto-merge failed: {error}")
