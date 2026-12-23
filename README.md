<div align="center">

<a href="https://www.inclusion-ai.org/Uni-merge/">
  <img src="docs/assets/unimerge-banner.png" alt="Uni-merge: Fuse the Best Open LLMs & MLLMs. Zero Retraining." width="100%">
</a>

<br>

<h1>Uni-merge</h1>

<p>
  <strong>Unified Training-Free Model Merging Toolkit &amp; Open-Weight Checkpoints for LLMs and MLLMs</strong>
</p>

<p>
  <a href="https://www.inclusion-ai.org/Uni-merge/"><img src="https://img.shields.io/badge/Project%20Page-Live%20Hub-0d9488?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/collections/inclusionAI/uni-merge"><img src="https://img.shields.io/badge/HuggingFace-6%20Checkpoints-fbbf24?style=flat-square&logo=huggingface&logoColor=111827" alt="HuggingFace Collection"></a>
  <a href="#methods"><img src="https://img.shields.io/badge/Baselines-18%20Methods-4f46e5?style=flat-square&logo=pytorch&logoColor=white" alt="18 Merging Baselines"></a>
  <a href="#models"><img src="https://img.shields.io/badge/Qwen3.5-2B%20%C2%B7%204B%20%C2%B7%209B-059669?style=flat-square" alt="Qwen3.5 Scales"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Toolkit%20License-Apache--2.0-2563eb?style=flat-square&logo=apache&logoColor=white" alt="Toolkit License"></a>
</p>

<p>
  <a href="#news"><strong>🔥 News &amp; Releases</strong></a> ·
  <a href="#models"><strong>📦 Released Checkpoints</strong></a> ·
  <a href="#methods"><strong>🧠 18 Merging Methods</strong></a> ·
  <a href="#installation"><strong>🔧 Installation</strong></a> ·
  <a href="#quick-start"><strong>⚡ Quick Start</strong></a> ·
  <a href="https://www.inclusion-ai.org/Uni-merge/"><strong>🌐 Project Page ↗</strong></a>
</p>

</div>

---

Uni-merge is a unified, training-free model merging toolkit for multimodal large language models (MLLMs) and language models (LLMs). It combines specialist checkpoints derived from a shared Base into a single deployable model without additional supervised training. The native runtime supports dense `Qwen3_5ForConditionalGeneration` checkpoints, including language-only experts represented within a compatible multimodal architecture.

<a id="news"></a>
## 🔥 News & Releases

> Follow the latest **open-weight merged checkpoints**, **in-house merging algorithms**, and **toolkit releases** from `inclusionAI/Uni-merge` — synced with our [Project Page](https://www.inclusion-ai.org/Uni-merge/#releases).

| Date | Category | Release & Highlights | Links |
| :--- | :---: | :--- | :--- |
| **`2026-12`** | ![Models](https://img.shields.io/badge/Models-0d9488?style=flat-square&logo=huggingface&logoColor=white) | 🚀 **UniMerge-Qwen3.5 Domain-Mix 16-in-1 (`2B / 4B / 9B`)** — Flagship 16-specialist General + Vertical merge (`5+5` general + `3+3` medical, e-commerce, embodied spatial, and multilingual). Achieves **101.15%–110.62%** Common-8 retention; `9B` hits **99.33%** overall absorption across all four quadrants (`99.73%` LLM Gen · `100.19%` LLM Vert · `98.76%` MLLM Gen · `98.92%` MLLM Vert). | [Weights](#domain-mix-16in1) · [🤗 HF](https://huggingface.co/collections/inclusionAI/uni-merge) |
| **`2026-12`** | ![Models](https://img.shields.io/badge/Models-0284c7?style=flat-square&logo=huggingface&logoColor=white) | ✨ **UniMerge-Qwen3.5 General-10in1 (`2B / 4B / 9B`)** — Recommended 10-specialist general-domain release fused via `CADS-Flow`. `9B` reaches **102.71%** overall absorption and **69.73%** 16K reasoning (`+23.68 pp`); `4B` reaches **113.73%** Common-8 retention. | [Weights](#general-10in1) · [🤗 HF](https://huggingface.co/collections/inclusionAI/uni-merge) |
| **`2026-12`** | ![Method](https://img.shields.io/badge/Method-7c3aed?style=flat-square) | 🔬 **CalibFlow** — In-house general-anchor (`λ_gen`) two-pass smooth-tanh IRLS spectral flow with a frozen Base carrier and optional Gram caching *(powers Domain-Mix 16-in-1 `9B`)*. | [Table](#methods) · [⚡ CLI](#example-2-calibflow-with-a-general-anchor) |
| **`2026-12`** | ![Method](https://img.shields.io/badge/Method-4f46e5?style=flat-square) | 🧭 **CADS-Flow & CADS-Flow-IRLS** — In-house training-free conflict-aware dual-subspace spectral flow for unified LLM + MLLM merging with declarative visual-policy isolation *(powers General-10in1 & Domain-Mix 16-in-1 `4B`)*. | [Table](#methods) · [⚡ CLI](#example-1-cads-flow-10-in-1-general-merge) |
| **`2026-12`** | ![Toolkit](https://img.shields.io/badge/Toolkit-334155?style=flat-square&logo=github&logoColor=white) | 🧰 **Uni-merge Toolkit** — Open-source training-free merging framework unifying **18 baselines** (`PMB` / `SMB` / `EMPP`), declarative `with-vision` / `without-vision` scopes, answer-free calibration, and strict checkpoint audits. | [🌐 Hub](https://www.inclusion-ai.org/Uni-merge/) · [🔧 Install](#installation) |

<a id="capabilities"></a>
## ✨ Key Capabilities

Uni-merge provides:

- **18 merging baselines**, including CADS-Flow, CADS-Flow-IRLS, CalibFlow, ModuleFit, WUDI, RegMean++, OptMerge, ProDistill, and Expert Merging++.
- Declarative `with-vision` and `without-vision` parameter scopes with per-method tensor selection.
- Mixed-modality merging with `--visual-policy` to control which experts contribute to the vision tower and merger.
- Answer-free calibration from system instructions, user prompts, and images, with deterministic sampling and zero reference-label leakage.
- Strict `safetensors` inventory, tokenizer contract, checkpoint compatibility, and export checksum audits.
- Multi-GPU execution with backend-specific expert, operator, or layer parallelization.

<a id="models"></a>
## 📦 Released Checkpoints

> [!TIP]
> **Which series should I use?** Choose **[Domain-Mix 16-in-1](#domain-mix-16in1)** for the broadest General + Vertical coverage (10 general + 6 medical/e-commerce/embodied/multilingual specialists), or **[General-10in1](#general-10in1)** for peak pure-general reasoning (`69.73%` 16K avg at 9B) and general retention (`113.73%` at 4B).

<a id="domain-mix-16in1"></a>
### 🚀 UniMerge Domain-Mix 16-in-1 Series (Flagship · General + Vertical)

**Domain-Mix 16-in-1** is our training-free General + Vertical flagship, fusing 10 general and 6 vertical specialists spanning medical, e-commerce, embodied spatial, and multilingual tasks, with 99.33% overall absorption at 9B (98.76%–100.19% across all four quadrants) and >101% Common-8 retention at every scale.

| Model | Base | Method | Common-8 Retention | LLM Gen | LLM Vert | MLLM Gen | MLLM Vert | Overall Absorption | 16K Reasoning 3-Bench Avg |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [UniMerge 9B DomainMix-16in1](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-9B-DomainMix-16in1) | Qwen3.5-9B | CalibFlow (λ_gen=1.0, 2-Pass) | 101.15% | 99.73% | 100.19% | 98.76% | 98.92% | 99.33% | 59.63% |
| [UniMerge 4B DomainMix-16in1](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-4B-DomainMix-16in1) | Qwen3.5-4B | CADS-Flow | 110.62% | 94.11% | 106.71% | 94.77% | 105.66% | 98.35% | 54.30% |
| [UniMerge 2B DomainMix-16in1](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-2B-DomainMix-16in1) | Qwen3.5-2B | ModuleFit | 105.48% | 91.52% | 90.37% | 78.18% | 98.90% | 91.47% | 30.91% |

Chinese-EcomQA is evaluated under MLLM Vertical.

`9B` and `2B` are released under Apache-2.0. The `9B` model includes `McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1` under CC-BY-4.0. The `4B` model carries `license: other` due to upstream `llamaindex/OCRia-1` (Modified OpenRAIL-M, restricting non-research commercial use for organizations with > USD 2M prior-year revenue or > USD 2M total funding and prohibiting competing services, with use restrictions inherited by derivative weights). It also includes `McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1` under CC-BY-4.0 (see model cards for upstream terms and attribution).

<a id="general-10in1"></a>
### ✨ UniMerge General-10in1 Series (Recommended · General)

**General-10in1** fuses a vetted pool of 10 general specialists via CADS-Flow, achieving 102.71% overall absorption and 69.73% 16K reasoning at 9B, with 113.73% Common-8 retention at 4B.

| Model | Base | Common-8 Retention | LLM Absorption | MLLM Absorption | Overall Absorption | 16K Reasoning 3-Bench Avg |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| [UniMerge 9B](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-9B-General-10in1) | Qwen3.5-9B | 101.62% | 108.81% | 98.64% | 102.71% | 69.73% |
| [UniMerge 4B](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-4B-General-10in1) | Qwen3.5-4B | 113.73% | 94.92% | 96.03% | 95.47% | 57.06% |
| [UniMerge 2B](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-2B-General-10in1) | Qwen3.5-2B | 104.91% | 94.76% | 90.64% | 93.39% | 40.04% |

`9B` and `2B` are released under Apache-2.0. The `4B` model carries `license: other` due to upstream `llamaindex/OCRia-1` (Modified OpenRAIL-M, see model card).

The retention and absorption columns report relative performance; values above 100% indicate improvement over the corresponding reference. The reasoning column reports the mean score across three benchmarks with a 16K reasoning budget.

<a id="methods"></a>
## 🧠 Supported Merging Methods (18 Baselines)

Calibration budgets are per expert. A dash indicates a data-free method. The optional general calibration budget for CalibFlow is independent of the per-expert budget.

| Backend | Method (`--baseline`) | Aliases | Default samples | Description |
| :--- | :--- | :--- | ---: | :--- |
| PMB | `mean` | — | — | Equal-weight parameter averaging. |
| PMB | `ta` | `task-arithmetic` | — | Task Arithmetic over expert updates relative to the Base. |
| PMB | `ta-svc` | `svc` | — | Task Arithmetic followed by Singular Value Calibration. |
| PMB | `mean-svc` | — | — | Weight averaging followed by Singular Value Calibration. |
| PMB | `ta-csp` | `csp` | — | Task Arithmetic with Conflict Subspace Projection. |
| PMB | `mean-csp` | — | — | Averaging with Conflict Subspace Projection. |
| PMB | `optmerge` | — | — | Compact-SVD matrix optimization of expert updates. |
| PMB | `poe-ebm` | `poe` | — | Product-of-experts energy-based merging. |
| PMB | `wudi` | — | — | Data-free task-interference reduction with matrix-level optimization. |
| SMB | `regmean` | — | 256 | Activation-Gram regression with a closed-form solve. |
| SMB | `esm` | — | 32 | Essential Subspace Merging using activation displacement. |
| SMB | `regmean-plusplus` | `regmean++` | 256 | Sequential blockwise regression using the merged prefix. |
| SMB | `modulefit` | `module-fit` | 256 | Hierarchical linear, attention, FFN, and block fitting with an FP64 linear solve. |
| SMB | **`cads-flow`** | `cads`, `cads-step1` | 16 | Conflict-aware dual-subspace spectral flow with one solve. |
| SMB | **`cads-flow-irls`** | `cads-irls` | 16 | Two-pass spectral flow with functional-residual reweighting. |
| SMB | **`calibflow`** | `cads-flow-v2` | 256 | General-anchor regularization (λ_gen) and two-pass smooth-tanh IRLS with a frozen Base carrier. |
| SMB | `prodistill` | — | 256 | Progressive blockwise fitting of merge coefficients. |
| EMPP | `expert-merging-plus` | `empp`, `em++`, `expert-merging++` | 10 | Two-stage teacher–student hidden-state and output alignment. |

CalibFlow extends CADS-Flow-IRLS with a general-domain Gram regularizer whose target update is zero relative to the Base. A pilot spectral solve estimates specialist functional residuals. Robust, bounded smooth-tanh weights then determine a second solve. The frozen activation carrier makes it possible to reuse verified Gram statistics across runs with different solver settings. The default `lambda_gen` is 0, and a positive value requires an independent general-domain calibration source.

## 🗂️ Repository Structure

```text
Uni-merge/
|-- backends/
|   |-- pmb/                  # Parameter-space merging and WUDI
|   |-- smb/                  # Sample-dependent merging and RegMean
|   |   |-- smb/               # CADS-Flow, CalibFlow, ModuleFit, and others
|   |   |-- regmean/           # Layer-partitioned RegMean
|   |   `-- tests/
|   `-- empp/                 # Expert Merging++ and tests
|-- configs/
|   |-- launcher.json         # Default seed and calibration budgets
|   |-- with-vision/          # 18 full-modality scope presets
|   `-- without-vision/       # 18 language-only scope presets
|-- core/
|   |-- baseline.py           # Planning and backend orchestration
|   |-- parameter_scope.py    # Declarative parameter selection
|   `-- checkpoint_audit/     # Safetensors and tokenizer audits
|-- scripts/
|   |-- merge.py              # Unified command-line launcher
|   |-- check_dependencies.py # Structural and runtime checks
|   `-- run_tests.py          # Unified test runner
|-- tests/                    # Interface, solver, and integration tests
|-- LEGAL.md
`-- LICENSE
```

<a id="installation"></a>
## 🔧 Installation and Self-Check

Use Python with a CUDA-enabled PyTorch installation appropriate for your host GPU and driver. Preserve the host's existing CUDA-enabled `torch` package when installing the toolkit dependencies. The native SMB runtime requires Transformers 5.5.4.

```bash
git clone https://github.com/inclusionAI/Uni-merge.git
cd Uni-merge
pip install -r requirements.txt

python core/baseline.py verify-package
python scripts/check_dependencies.py
python scripts/run_tests.py
```

The dependency checker validates all 36 baseline/scope plans and Python syntax, and reports runtime availability. Use `--strict-runtime` to require the computational dependencies. Use `--report /absolute/path/report.json` to select a report location. The test runner supports `--require-full` for full validation on a compatible runtime.

<a id="quick-start"></a>
## ⚡ Quick Start

Supply a shared Base checkpoint, at least two distinct expert checkpoint directories, and a new output directory. Use absolute paths. For sample-dependent methods, provide one calibration JSONL per expert. Append `--dry-run` to validate the request and inspect the scope and calibration configuration before loading model weights.

### Command-line options

| Option | Purpose |
| :--- | :--- |
| `--baseline` | Required method name or alias from the table above. |
| `--base` | Required path to the shared Base checkpoint. |
| `--expert NAME=PATH` | Required at least twice. Associates a unique role with an expert checkpoint. |
| `--dataset NAME=PATH`, `--data` | Per-expert calibration JSONL for sample-dependent methods. |
| `--samples-per-expert N` | Override the default per-expert calibration budget for a sample-dependent method. |
| `--parameter-scope` | `with-vision` (default), `without-vision`, or a custom scope directory or JSON file. |
| `--visual-policy` | `exclude_text_only`, `include_all` (alias `weight_only`), or `freeze_base` (alias `freeze_vision`). Applies to RegMean++, ModuleFit, and the CADS family. |
| `--gpus` | Required comma-separated physical GPU IDs, e.g. `0,1,2,3`. |
| `--output` | Required new absolute directory for the merged checkpoint. |
| `--dry-run` | Print the validated input and scope plan without loading model weights. |
| `--cads-gram-mode` | `paper_prompt_norm` (default; equal, trace-normalized prompt statistics) or `pooled_all_token`. |
| `--cads-max-positions N` | Maximum sampled token positions per prompt in prompt-normalized collection (default 32). |
| `--cads-anchor-model PATH` | Optional frozen activation carrier; CalibFlow defaults to the Base. |
| `--cads-anchor-mode` | `anchor` or `expert_native`. CADS-Flow and CADS-Flow-IRLS default to native expert activations; CalibFlow defaults to `anchor`. |
| `--cads-visual-policy` | Alias for `--visual-policy`. The CADS family defaults to `exclude_text_only`. |
| `--cads-gram-cache PATH` | Optional persistent Gram cache directory for a frozen carrier. Use a directory outside the output run. |
| `--sample-seed-mode` | `role_hash` (default), `position` for positional seeds with quota-independent sampling, or `legacy` for the original positional-seed reservoir sampler. |
| `--lambda-gen FLOAT` | CalibFlow general-anchor strength (default 0; nonnegative). |
| `--general-data PATH` | CalibFlow general-domain JSONL. Required when `lambda_gen > 0`. |
| `--general-samples N` | General-domain calibration budget (default 256). |
| `--calibflow-reweight-mode` | `smooth_tanh` (default), `hard_clip`, or `none`. |
| `--calibflow-time-horizon FLOAT` | Nonnegative spectral flow horizon (default 2.5; dimension-scaled by default). |
| `--calibflow-gamma-max FLOAT` | Maximum smooth log-weight magnitude (default log(1.26)). |
| `--calibflow-tau FLOAT` | Positive smooth-tanh temperature (default 2.0). |
| `--calibflow-min-scale FLOAT` | Positive minimum robust residual scale (default 0.25). |
| `--prodistill-smoke` | Limited real-input block and step check for ProDistill. |

With `exclude_text_only`, only experts with sampled image inputs contribute to the visual modules. If none have image inputs, visual weights are copied from the Base. ModuleFit and RegMean++ copy the visual donor directly when only one image-calibrated expert participates. All expert roles remain eligible for the language model. `include_all` includes all experts in the visual weight pool, and `freeze_base` preserves the Base vision tower.

### Example 1. CADS-Flow (10-in-1 General merge)

This ten-expert command illustrates the General-10in1 merge workflow. To reproduce a released checkpoint, supply its original shared Base, ten specialist checkpoints, calibration sets, and corresponding role names. The role names determine the default sampling seed.

```bash
# Bash: replace these ten labels with the corresponding expert roles.
roles=(expert01 expert02 expert03 expert04 expert05 expert06 expert07 expert08 expert09 expert10)
args=()
for role in "${roles[@]}"; do
  args+=(--expert "${role}=/abs/path/to/experts/${role}")
  args+=(--dataset "${role}=/abs/path/to/calibration/${role}.jsonl")
done

python scripts/merge.py \
  --baseline cads-flow \
  --parameter-scope with-vision \
  --visual-policy exclude_text_only \
  --base /abs/path/to/Qwen3.5-9B-Base \
  "${args[@]}" \
  --gpus 0,1,2,3,4,5,6,7 \
  --output /abs/path/to/outputs/general-10in1/model
```

### Example 2. CalibFlow with a general anchor

```bash
python scripts/merge.py \
  --baseline calibflow \
  --parameter-scope with-vision \
  --visual-policy exclude_text_only \
  --base /abs/path/to/Qwen3.5-9B-Base \
  --expert ocr=/abs/path/to/expert-ocr \
  --expert math=/abs/path/to/expert-math \
  --dataset ocr=/abs/path/to/ocr-calib.jsonl \
  --dataset math=/abs/path/to/math-calib.jsonl \
  --lambda-gen 1.0 \
  --general-data /abs/path/to/general-anchor.jsonl \
  --general-samples 256 \
  --calibflow-reweight-mode smooth_tanh \
  --cads-gram-cache /abs/path/to/gram-cache \
  --gpus 0,1,2,3 \
  --output /abs/path/to/outputs/calibflow/model
```

With the default frozen Base carrier, the general-domain inputs contribute curvature to the regularized objective without introducing another expert checkpoint. Gram cache entries are tied to the carrier weights, encoded inputs, collection settings, and operator inventory. The cache stores statistics rather than raw hidden states.

### Example 3. Data-free merging and language-only scope

```bash
python scripts/merge.py \
  --baseline wudi \
  --parameter-scope without-vision \
  --base /abs/path/to/Qwen3.5-9B-Base \
  --expert math=/abs/path/to/expert-math \
  --expert code=/abs/path/to/expert-code \
  --gpus 0,1,2,3 \
  --output /abs/path/to/outputs/wudi-language/model
```

Use `--baseline optmerge` with a different output path to run OptMerge. Both methods are data-free. The `without-vision` scope preserves the Base vision tower and merger while applying the selected method to language parameters.

### Calibration data format

Each calibration file is a UTF-8 JSONL file with one JSON object per line. Supported forms include text questions, multimodal questions with local absolute image paths, and chat records.

```jsonl
{"question": "Explain how binary search works.", "images": []}
{"question": "<image>\nWhat does this chart show?", "images": ["/abs/path/to/chart.png"]}
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "<image>\nRead the text in this image."}], "images": ["/abs/path/to/document.png"]}
```

The `query` field is also accepted for question-style records. If present, image placeholders must match the image list. The parser uses the optional system instruction, the first user prompt, and images. Assistant turns and reference fields such as `answer` and `response` are ignored. Supply at least the requested number of usable examples per expert and, for CalibFlow with a general source, the requested number of general examples. Calibration uses deterministic sampling without replacement with default seed 42.

### Parameter scope customization

The 36 preset files under `configs/with-vision/` and `configs/without-vision/` specify tensor treatment independently for each method. Copy a preset to customize it, then pass its absolute path or a directory of per-method JSON files to `--parameter-scope`.

For example, a language-only CalibFlow scope can be declared as follows.

```json
{
  "schema_version": 1,
  "baseline": "calibflow",
  "include_regex": [".*"],
  "exclude_regex": ["^(?:model\\.)?visual\\..*"],
  "exclude_prefixes": ["mtp."],
  "solver_ndim": 2,
  "expert_mean_keys": [
    "model.language_model.embed_tokens.weight",
    "lm_head.weight"
  ],
  "non_solver_policy": "mean_delta",
  "excluded_policy": "base",
  "solve_external_tables": true,
  "cads_visual_policy": "exclude_text_only"
}
```

The include and exclude expressions select eligible tensors. `solver_ndim` specifies matrix-valued solver inputs. `expert_mean_keys` selects equal-weight averaging for designated tables. `non_solver_policy` defines the treatment of other selected tensors, while `excluded_policy` preserves excluded Base parameters. Additional method-specific settings include `modulefit_blocks`, `modulefit_stages`, `optimized_blocks`, and `compact_svd`.

Inspect the tensor manifest without loading model weights:

```bash
python core/parameter_scope.py \
  --base /abs/path/to/Qwen3.5-9B-Base \
  --baseline calibflow \
  --parameter-scope without-vision \
  --output /abs/path/to/scope-manifest.json
```

## 📑 Output Artifacts

A successful merge produces a checkpoint directory compatible with Hugging Face containing `safetensors` weights, the shard index when applicable, and Base model, tokenizer, and processor configuration files. The checkpoint is ready for downstream inference and evaluation in compatible runtimes.

The launcher retains audit and execution records under `<output-parent>/records/merge-<baseline>-*/`, or under `MERGE_RECORDS_ROOT` when configured. Records include the request, resolved configuration, logs, calibration selection where applicable, delivery receipt, and completion marker. SMB methods with blockwise solvers also export `merge_manifest.json` with per-tensor actions, calibration role participation, numerical diagnostics, and file checksums. CalibFlow records general-anchor and reweighting diagnostics and Gram cache hit/miss counts.

## 🙏 Acknowledgements

Uni-merge builds on the model merging literature and the open-source PyTorch, Hugging Face Transformers, Safetensors, and Qwen ecosystems. We thank the authors of the merging methods integrated here. Original method references and implementation provenance are recorded in the backend `UPSTREAM.json` files.

## 📄 License

The Uni-merge toolkit is released under the [Apache License 2.0](LICENSE). See [LEGAL.md](LEGAL.md) for the accompanying legal notice.
