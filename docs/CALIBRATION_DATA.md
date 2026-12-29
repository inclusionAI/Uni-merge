# Answer-free calibration data

Activation-calibrated merging methods in Uni-merge — including **CalibFlow**, **CADS-Flow**, **ModuleFit**, **RegMean++**, **ESM**, and **RegMean** — use the activations produced by prompts and images to estimate which parameter updates matter for each specialist. They never optimize against reference labels, preventing answer overfitting and allowing unlabeled private prompts. Data-free methods (`wudi`, `optmerge`, `ta`, `mean`) skip this step.

## Two ways to supply calibration data

1. **Agent-sourced public training data (zero-friction)**: Give any coding agent the prompt template below (backed by `skills/unimerge-auto-merge/SKILL.md`). The agent inspects each expert's model card and task focus, reuses a built-in domain from `scripts/prepare_calib.py` or constructs a tailored `train`-only JSONL from Hugging Face Datasets, strips all labels, and runs `--validate --strict-answer-free`.
2. **Self-provided / private data**: Export your own unlabeled prompts (and local absolute image paths) into the JSONL contract below, verify with `scripts/prepare_calib.py --validate`, and bind via `--dataset ROLE=/abs/path.jsonl`.

## 6-angle expert data sourcing protocol

When selecting or discovering calibration data for a specific expert (whether manually or via an Agent), match the expert across six concrete angles:

| Angle | What to check | Concrete examples (OCR / GUI / Verticals) |
| :--- | :--- | :--- |
| **1. Model card & lineage** | Read the expert's HF model card, tags, `config.json`, and `chat_template.jinja` for authors' training style, language mix, and cited eval sets. | If an OCR expert targets Chinese invoices/tables, avoid using only English scene-text prompts. |
| **2. Sub-task granularity** | Match the expert's exact capability focus rather than only a broad label. | **OCR**: document/form QA (`DocumentVQA`) vs handwritten/formulas (`MathWriting-human`) vs scene text.<br>**GUI**: single-step UI element grounding (`ShowUI-desktop`, `wave-ui`) vs multi-step web trajectories (`Multimodal-Mind2Web`). |
| **3. Prompt & resolution fidelity** | Preserve `<image>` placement, optional system prompts, and native image readability; keep text-only experts strictly `images: []`. | Keep high-res document scans and UI screenshots crisp so visual-tower activations reflect real inference. |
| **4. Train-only anti-leakage** | Sample strictly from `train` splits; never touch benchmark `test`/`val` holdouts, and strip all answer/label/bbox/assistant fields. | Exclude `DocVQA-val`, `ScreenSpot`, `MATH-500`, `MMStar`, etc. from every calibration file. |
| **5. Budget, diversity & anchor** | Flexible `16–256` samples/expert for `cads-flow` / `calibflow` (default `256`; `16` works for fast or scarce-data runs, `192–256` recommended for large pools; `K ≥ 2` experts unrestricted); add `general_anchor` (`256` rows default) for `calibflow --lambda-gen 1.0`. | Mix document types for OCR, desktop+web screens for GUI, and 50% text + 50% visual for `general_anchor`. |
| **6. License & strict validation** | Prefer ungated public datasets, save verified local absolute-path PNGs, and pass `prepare_calib.py --validate --strict-answer-free`. | Reject relative paths, placeholder mismatches, corrupt images, duplicates, or leaked answer keys before merging. |

### Copy-and-run Agent prompt (discover data & preflight)

Fill in the `[...]` fields and paste into Antigravity, Claude Code, Codex, or OpenClaw:

```markdown
Follow `skills/unimerge-auto-merge/SKILL.md` and `docs/CALIBRATION_DATA.md` in Uni-merge.
- Shared Base: `[Qwen/Qwen3.5-9B or /abs/path/to/base]`
- Specialists & Focus:
  1. `ocr` = `[HF repo or /abs/path]` (Focus: `[document & table OCR]`)
  2. `gui` = `[HF repo or /abs/path]` (Focus: `[desktop/web GUI element grounding]`)
  3. `code` = `[HF repo or /abs/path]` (Focus: `[Python/C++ coding]`)
- Data Mode: `[Auto-source public train splits / Use my local ROLE=/abs/path.jsonl + auto-source the rest]`
- Method & GPUs: `[calibflow (--lambda-gen 1.0) / cads-flow]`, `[16-256, default 256]` samples/expert, GPUs `[0,1,2,3]`, output `[/abs/path/to/output/model]`

Audit upstream licenses, source strictly answer-free `train`-only calibration JSONLs matching each specialist's focus (plus `general_anchor.jsonl` for CalibFlow), print an Expert Data Selection & Anti-Leakage Table, validate with `scripts/prepare_calib.py --validate --strict-answer-free`, and stop after `scripts/merge.py --dry-run` for my review.
```

## Build and check a pack

Run these commands from the repository root. Listing and text preparation use the Python standard library. For visual data, install Pillow from the existing requirements. The builder reads pages from the Hugging Face Datasets Server without installing the datasets library.

```bash
python scripts/prepare_calib.py --list-domains
python scripts/prepare_calib.py --domains reasoning,code,ocr,general_anchor \
  --samples 256 --seed 42 --workers 4 --out ./calib_data
python scripts/prepare_calib.py --validate ./calib_data/*.jsonl \
  --min-samples 256 --strict-answer-free
```

Use `--domains all` in a fresh directory to build all ten files. Each domain gets its own quota. Use `--overwrite` only when replacing the selected files and their images. The builder retries transient failures and skips unusable rows until it fills the quota or exhausts the split. Image download order does not affect selection. The same seed reproduces the starting offset and anchor shuffle for the same upstream rows and availability. Upstream datasets can change. Keep the files with `manifest.json` to record sources, seed, counts and JSONL SHA-256 hashes.

## Import MergeBench-VL

Extract [`image.zip`](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/validation_dataset/README.md) under `validation_dataset/` so that `image/` sits alongside `Qwen3.5-9B/` and `Gemma-4-12B-IT/`. Import each model family and pool into a separate directory. For example, to prepare the `Qwen3.5-9B` `3k/` random training pool for calibration (replace `Qwen3.5-9B` with `Gemma-4-12B-IT` for Gemma-4 merges), run

```bash
python scripts/prepare_calib.py --import-mergebench ./validation_dataset/Qwen3.5-9B/3k/*.jsonl \
  --out ./calib_qwen_3k
python scripts/prepare_calib.py --validate ./calib_qwen_3k/*.jsonl --strict-answer-free
```

The importer automatically resolves image paths relative to `validation_dataset/` (supporting both `validation_dataset/<model>/<pool>/*.jsonl` and legacy `validation_dataset/<pool>/*.jsonl` layouts). Use `--image-root /path/to/validation_dataset` if the JSONL files were moved elsewhere. It preserves image order, the first user prompt and any system prompt, drops reference fields and later turns, and reports how many rows it skips because `history_turns` flags replies embedded in the question.

Pass the new files to the launcher, for example `--dataset chart=/absolute/path/to/calib_qwen_3k/chart.jsonl`. Images stay in place. Existing files are never overwritten.

## Prevent leakage

- Use **train only**. Keep validation, test, leaderboard and private evaluation examples out of every pool, including the general anchor. Check for overlapping prompts and image content across sources before measuring retention.
- Export only the input. Remove solutions, labels, assistant turns, bounding boxes, target translations, rationales and answer indices. Keep multiple-choice alternatives only when they are part of the user task.
- Inspect prompts, context and images for embedded answers or private information. Schema checks cannot establish split provenance or detect text copied from an evaluation set. Record provenance separately.
- Review upstream terms for the intended use of prompts, images and any redistribution. The registry describes source labels and does not grant rights to rehost data.

### MergeBench-VL chart erratum

> **Resolved upstream (revision [`5fd5145`](https://huggingface.co/inclusionAI/MergeBench-VL/commit/5fd51452438ca061513daa6f001f8941c603fc66) and later):** `bar_188` and three other upstream-defective `ChartX` entries (`bar_103`, `bar_161`, and `3D-Bar_191`) have been replaced directly in `validation_dataset/{Qwen3.5-9B,Gemma-4-12B-IT}/{1k,3k}/chart.jsonl` and `validation_dataset/image.zip`, preserving full `1,024` and `3,000` sample counts. Users on the current `MergeBench-VL` release do **not** need any manual `jq` filtering.
>
> *(Historical note for reproducing legacy revision [`94a9f05`](https://huggingface.co/inclusionAI/MergeBench-VL/blob/94a9f0528ca22c23b92cd1b3be32766bcb33c962/validation_dataset/3k/chart.jsonl): line 1199 of `3k/chart.jsonl` inherited a mismatched `bar_188` image-query pair from upstream [ChartX validation](https://huggingface.co/datasets/InternScience/ChartX/blob/31d1c7bd971a5209a45988fb6d706e1767176b6a/ChartX_annotation_val.json).)*

## JSONL contract

Write one UTF-8 JSON object per line, without comments or blank lines. These are alternative forms.

```jsonl
{"question":"Write a stable sort in Python.","images":[]}
{"system":"Be concise.","query":"Explain the distributive law."}
{"messages":[{"role":"system","content":"Read the document."},{"role":"user","content":"<image>\nWhat date appears on the invoice?"}],"images":["/absolute/path/to/invoice.png"]}
```

- [first_prompt](../core/calibration_inputs.py) reads a string `question` or its fallback `query`. Either can also be a one-element list containing a string. Optional `system` is text. With `messages`, supply an optional initial system turn followed by a user turn with string content. The initial system turn overrides the top-level system. Never combine `question` and `messages`. Only the first user prompt is consumed.
- [input_record and sample_source](../backends/smb/smb/data.py) accept omitted `images` or a list of absolute local paths. Without placeholders the backend places images first. If present, each literal `<image>` must match one image in order. A prompt must contain non-whitespace text after leading placeholders are removed.
- Text uniqueness uses the exact pair of system and prompt. Duplicate text rows do not count toward the minimum. The same question may accompany different images. Some runs additionally require distinct image bytes. Every file must pass both Pillow verification and full decoding.
- The validator warns about reference keys or assistant turns by default. Use `--strict-answer-free` to fail on them. Use `--json` for machine-readable results. Exit code 1 indicates invalid data. Use `--no-check-images` only for a preliminary schema check.

## Public training registry

Every config below uses the **train** split. The last column specifies the complete input selection. All other fields are discarded. Visual prompts start with `<image>\n`. Image sources become verified local PNGs under `images/<domain>/`.

| Domain | Modality and target | Hugging Face dataset | Config / split | Source license or terms | Input fields |
| --- | --- | --- | --- | --- | --- |
| `reasoning` | LLM General · math and reasoning | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | main / train | MIT | `question` |
| `code` | LLM General · programming | [ise-uiuc/Magicoder-OSS-Instruct-75K](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) | default / train | MIT | `problem` |
| `ocr` | MLLM General · document reading | [HuggingFaceM4/DocumentVQA](https://huggingface.co/datasets/HuggingFaceM4/DocumentVQA) | default / train | Upstream Dataset Terms | `image.src` and `question` |
| `gui` | MLLM General · interface navigation | [showlab/ShowUI-desktop](https://huggingface.co/datasets/showlab/ShowUI-desktop) | default / train | Upstream Dataset Terms | `image.src` and `Locate the UI element described as: ` followed by `instruction` |
| `grounding` | MLLM General · spatial localization | [HuggingFaceM4/the_cauldron](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron) | visual7w / train | Upstream Dataset Terms | `images[0].src` and `texts[0].user` |
| `translation` | LLM Vertical · English and Chinese | [Helsinki-NLP/opus-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) | en-zh / train | OPUS / Public | Alternate `Translate the following English text to Chinese:\n` + `translation.en` and `Translate the following Chinese text to English:\n` + `translation.zh`. Use only one side per example. |
| `medical_text` | LLM Vertical · medical questions | [openlifescienceai/medmcqa](https://huggingface.co/datasets/openlifescienceai/medmcqa) | default / train | Apache-2.0 | `question` then `opa` through `opd` on separate lines labeled A. through D. |
| `medical_vl` | MLLM Vertical · radiology | [flaviagiammarino/vqa-rad](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) | default / train | CC0-1.0 | `image.src` and `question` |
| `general_vqa` | MLLM Vertical · visual questions | [HuggingFaceM4/A-OKVQA](https://huggingface.co/datasets/HuggingFaceM4/A-OKVQA) | default / train | Upstream Dataset Terms | `image.src`, `question` and lettered `choices` when present |
| `general_anchor` | Mixed · CalibFlow retention | [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) + [HuggingFaceM4/the_cauldron](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron) | default / train + vqav2 / train | CC-BY-SA-3.0 + Upstream Dataset Terms | 50% LLM `instruction` plus `\n\nContext:\n` and nonempty `context`, 50% MLLM `images[0].src` and `texts[0].user` |

## Bring a private domain

1. Select training examples representative of the intended workload. Keep holdouts separate, remove references and redact sensitive content.
2. Convert each input to one of the forms above. Save any images on the merge host and resolve their paths there. Moving a pack requires rewriting absolute paths.
3. Validate the required sample count, then bind the file to the matching role. The following example uses a private support set alongside the public coding pool.

```bash
python scripts/prepare_calib.py --validate /data/support.jsonl --min-samples 256 --strict-answer-free
python scripts/auto_merge.py plan --offline --base /models/base \
  --expert support=/models/support --expert code=/models/code \
  --dataset support=/data/support.jsonl --dataset code=code --calib-dir ./calib_data
```

If validation reports too few inputs, add distinct training prompts. For placeholder errors, count literal tags and check image order. Replace corrupt downloads, convert URLs to absolute paths and confirm read permissions on the host. The backend also enforces processor token limits, so check long prompts before a full run.

## CalibFlow general anchor

For retention, start with `--objective general_retention`. The planner adds `--lambda-gen 1.0 --general-data /absolute/path/to/general_anchor.jsonl --general-samples 256` (two-pass `smooth_tanh` IRLS and the frozen Base carrier are enabled by default). The anchor supplies general inputs alongside specialist inputs. Choose an even builder quota for equal halves. With an odd quota the extra example is text. Use `--lambda-gen 0` to disable the anchor. Leave Gram caching off for single runs. For repeated λ sweeps, use a frozen anchor and a dedicated fast local scratch directory outside the output tree.
