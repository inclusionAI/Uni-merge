# Answer-free calibration data

CADS-Flow and CalibFlow use the activations produced by prompts and images to estimate which parameter changes matter for a task. They do not optimize against reference labels. This avoids fitting calibration answers and lets you use unlabeled private prompts. WUDI and other data-free methods skip this step.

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

## Prevent leakage

- Use **train only**. Keep validation, test, leaderboard and private evaluation examples out of every pool, including the general anchor. Check for overlapping prompts and image content across sources before measuring retention.
- Export only the input. Remove solutions, labels, assistant turns, bounding boxes, target translations, rationales and answer indices. Keep multiple-choice alternatives only when they are part of the user task.
- Inspect prompts, context and images for embedded answers or private information. Schema checks cannot establish split provenance or detect text copied from an evaluation set. Record provenance separately.
- Review upstream terms for the intended use of prompts, images and any redistribution. The registry describes source labels and does not grant rights to rehost data.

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
python scripts/prepare_calib.py --validate /data/support.jsonl --min-samples 192 --strict-answer-free
python scripts/auto_merge.py plan --offline --base /models/base \
  --expert support=/models/support --expert code=/models/code \
  --dataset support=/data/support.jsonl --dataset code=code --calib-dir ./calib_data
```

If validation reports too few inputs, add distinct training prompts. For placeholder errors, count literal tags and check image order. Replace corrupt downloads, convert URLs to absolute paths and confirm read permissions on the host. The backend also enforces processor token limits, so check long prompts before a full run.

## CalibFlow general anchor

For retention, start with `--objective general_retention`. The planner adds `--lambda-gen 1.0 --general-data /absolute/path/to/general_anchor.jsonl --general-samples 256` (two-pass `smooth_tanh` IRLS and the frozen Base carrier are enabled by default). The anchor supplies general inputs alongside specialist inputs. Choose an even builder quota for equal halves. With an odd quota the extra example is text. Use `--lambda-gen 0` to disable the anchor. Leave Gram caching off for single runs. For repeated λ sweeps, use a frozen anchor and a dedicated fast local scratch directory outside the output tree.
