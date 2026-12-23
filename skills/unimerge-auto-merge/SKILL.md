---
name: unimerge-auto-merge
description: >-
  Discover compatible same-base LLM/MLLM specialists, audit upstream licenses, prepare
  answer-free calibration datasets across 9 domains plus a general anchor, and run
  training-free model merging via Uni-merge (CADS-Flow, CalibFlow, WUDI, and 18 baselines).
---

Run from the Uni-merge repository root. Keep the requested base, specialist roles, GPU allocation and output location. Stop at the requested stage.

## 1. Discover, profile and audit licenses

```bash
python scripts/auto_merge.py discover --base Qwen3.5-9B --license-allow apache-2.0,mit
python scripts/auto_merge.py plan --base /models/base --expert ocr=/models/ocr \
  --expert code=/models/code --calib-dir /data/calib --gpus 0,1 \
  --output /outputs/ocr-code/model --write-plan /outputs/ocr-code/plan.json
```

Confirm the same exact base revision and dense Qwen3.5 architecture for every checkpoint. A matching scale alone is insufficient. For remote IDs, report the generated download commands. After authorized downloads, replan with local paths and inspect the actual tensor inventory. Use `--offline` to skip model API calls.

Surface all upstream terms before publishing weights. Flag **restricted** (OpenRAIL-M or other) for derivative-use review, **attribution** (CC-BY-4.0) for notices, and **unspecified** for manual verification. Check base and expert model cards, licenses and redistribution rights. The automated summary is a screening step. Do not publish without explicit authorization.

## 2. Prepare and validate answer-free calibration data

Use the plan's domains and quotas. Skip this step for data-free WUDI. For CADS-Flow with OCR and code, run

```bash
python scripts/prepare_calib.py --domains ocr,code --samples 192 --out /data/calib
python scripts/prepare_calib.py --validate /data/calib/ocr.jsonl /data/calib/code.jsonl \
  --min-samples 192 --strict-answer-free
```

Use training splits only. Exclude evaluation overlaps, assistant turns, labels and targets. Verify absolute local image paths and placeholder counts. For CalibFlow with positive general weight, include and validate the mixed general anchor. Bind private inputs with `--dataset ROLE=/absolute/path.jsonl`. See the [calibration guide](../../docs/CALIBRATION_DATA.md).

## 3. Run the preflight

Run the plan's `dry_run_command` (`python scripts/merge.py … --dry-run`) or repeat the local plan with `--run-dry-run`. Check the base, tokenizer, GPU IDs and free space for inputs, scratch and output. Confirm `--parameter-scope with-vision` for visual merging and `--visual-policy exclude_text_only` for mixed CADS-Flow or CalibFlow pools. Check sample counts and resolve every mismatch before launching.

## 4. Execute, verify and clean up

Only for an authorized merge, run the reviewed `merge_command` or repeat the local plan with `--execute`. Keep Gram caching off for a single run. For multiple λ values use a dedicated local cache with a frozen anchor.

Check the launcher records for `DELIVERY.json`, `COMPLETE.json` and `merge_manifest.json` when emitted. Confirm the published checkpoint and report paths and verification results. The launcher removes its staging area. Remove only job-owned temporary staging and Gram caches after verification and any planned reuse. Preserve inputs, outputs and audit records.

## Prompts for Antigravity, Claude Code, Codex or OpenClaw

- Use unimerge-auto-merge to shortlist Qwen3.5-9B OCR and coding specialists with MIT or Apache-2.0 licenses. Show the plan and stop before downloads.
- Use unimerge-auto-merge with /models/base, /models/ocr and /models/code on GPUs 0,1. Prepare and validate the calibration pack, then stop after the dry run.
- Use unimerge-auto-merge to merge /models/math and /models/medical from /models/base with general retention. Prepare the anchor, preflight and run on GPUs 0,1. Verify /outputs/retention/model and report any redistribution concerns.
