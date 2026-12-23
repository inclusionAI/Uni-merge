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
  <strong>🌐 English</strong> &nbsp;|&nbsp; <a href="README_ZH.md">简体中文</a>
</p>

<p>
  <a href="https://www.inclusion-ai.org/Uni-merge/"><img src="https://img.shields.io/badge/Project%20Page-Live%20Hub-0d9488?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/collections/inclusionAI/uni-merge"><img src="https://img.shields.io/badge/HuggingFace-6%20Checkpoints-fbbf24?style=flat-square&logo=huggingface&logoColor=111827" alt="HuggingFace Collection"></a>
  <a href="#methods"><img src="https://img.shields.io/badge/Baselines-17%20Methods-4f46e5?style=flat-square&logo=pytorch&logoColor=white" alt="17 Merging Baselines"></a>
  <a href="#agent-auto-merge"><img src="https://img.shields.io/badge/Agent-Auto--Merge%20Skill-0ea5e9?style=flat-square" alt="Agent · Auto-Merge Skill"></a>
</p>

<p>
  <a href="#news"><strong>🔥 News &amp; Releases</strong></a> ·
  <a href="#models"><strong>📦 Released Checkpoints</strong></a> ·
  <a href="#methods"><strong>🧠 17 Merging Methods</strong></a> ·
  <a href="#installation"><strong>🔧 Installation</strong></a> ·
  <a href="#agent-auto-merge"><strong>🤖 Auto-Merge Agent</strong></a> ·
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
| **`2026-12`** | ![Agent & Data](https://img.shields.io/badge/Agent%20%26%20Data-0ea5e9?style=flat-square) | 🤖 **v1.1 Auto-Merge Ecosystem** — 9-domain calibration builder, license-auditing CLI planner, and one-click Agent Skill. | [🤖 Agent](#agent-auto-merge) · [📊 Data](docs/CALIBRATION_DATA.md) · [🧩 Skill](skills/unimerge-auto-merge/SKILL.md) |
| **`2026-12`** | ![Models](https://img.shields.io/badge/Models-0d9488?style=flat-square&logo=huggingface&logoColor=white) | 🚀 **Domain-Mix 16-in-1 (`2B/4B/9B`)** — 10 general + 6 vertical experts; **99.33%** absorption (`9B`) & **101%–111%** retention. | [Weights](#domain-mix-16in1) · [🤗 HF](https://huggingface.co/collections/inclusionAI/uni-merge) |
| **`2026-12`** | ![Models](https://img.shields.io/badge/Models-0284c7?style=flat-square&logo=huggingface&logoColor=white) | ✨ **General-10in1 (`2B/4B/9B`)** — 5 LLM + 5 MLLM general experts; **102.71%** absorption & **69.73%** 16K reasoning (`9B`). | [Weights](#general-10in1) · [🤗 HF](https://huggingface.co/collections/inclusionAI/uni-merge) |
| **`2026-12`** | ![Method](https://img.shields.io/badge/Method-7c3aed?style=flat-square) | 🔬 **CalibFlow** — Flagship training-free spectral flow with general anchor (`λ_gen`) & smooth 2-pass IRLS. | [Table](#methods) · [⚡ CLI](#example-2-calibflow-with-a-general-anchor) |
| **`2026-12`** | ![Method](https://img.shields.io/badge/Method-4f46e5?style=flat-square) | 🧭 **CADS-Flow** — Lightweight training-free dual-subspace spectral flow needing only `16–256` specialist prompts. | [Table](#methods) · [⚡ CLI](#example-1-cads-flow-10-in-1-general-merge) |
| **`2026-12`** | ![Toolkit](https://img.shields.io/badge/Toolkit-334155?style=flat-square&logo=github&logoColor=white) | 🧰 **Uni-merge Toolkit** — Unified LLM + MLLM merging framework with **17 baselines** & strict checkpoint audits. | [🌐 Hub](https://www.inclusion-ai.org/Uni-merge/) · [🔧 Install](#installation) |

<a id="capabilities"></a>
## ✨ Key Capabilities

Uni-merge provides:

- **17 merging baselines**, led by our in-house **CADS-Flow** (lightweight specialist-only) and **CalibFlow** (full general-anchor edition), alongside ModuleFit, WUDI, RegMean++, OptMerge, and Expert Merging++.
- Declarative `with-vision` and `without-vision` parameter scopes with per-method tensor selection.
- Mixed-modality merging with `--visual-policy` to control which experts contribute to the vision tower and merger.
- Answer-free calibration from system instructions, user prompts, and images, with deterministic sampling and zero reference-label leakage.
- Strict `safetensors` inventory, tokenizer contract, checkpoint compatibility, and export checksum audits.
- Multi-GPU execution with backend-specific expert, operator, or layer parallelization.

<a id="models"></a>
## 📦 Released Checkpoints

> [!TIP]
> **Which series should I use?** Choose **[Domain-Mix 16-in-1](#domain-mix-16in1)** for the broadest General + Vertical coverage (10 general + 6 medical/e-commerce/embodied/multilingual specialists), or **[General-10in1](#general-10in1)** for peak general reasoning (`69.73%` 16K avg at 9B) and general retention (`113.73%` at 4B).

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
## 🧠 Supported Merging Methods (17 Baselines)

Calibration budgets are per expert and configurable via `--samples-per-expert` (no upper limit on the number of experts, `K ≥ 2`). A dash indicates a data-free method. The optional general calibration budget for CalibFlow is independent of the per-expert budget.

| Backend | Method (`--baseline`) | Aliases | Samples / expert | Description |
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
| SMB | **`cads-flow`** | `cads`, `cads-step1` | 16–256 (default 256) | Conflict-aware dual-subspace spectral flow with one solve. |
| SMB | **`cads-flow-irls`** | `cads-irls` | 16–256 (default 256) | Two-pass spectral flow with functional-residual reweighting. |
| SMB | **`calibflow`** | `cads-flow-v2` | 16–256 (default 256) | General-anchor regularization (λ_gen) and two-pass smooth-tanh IRLS with a frozen Base carrier. |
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
|   |-- with-vision/          # 17 full-modality scope presets
|   `-- without-vision/       # 17 language-only scope presets
|-- core/
|   |-- baseline.py           # Planning and backend orchestration
|   |-- parameter_scope.py    # Declarative parameter selection
|   `-- checkpoint_audit/     # Safetensors and tokenizer audits
|-- docs/
|   |-- CALIBRATION_DATA.md   # Public registry and private data guide
|   `-- index.html            # Bilingual project page and Expert Radar
|-- scripts/
|   |-- prepare_calib.py      # Build and validate answer-free packs
|   |-- auto_merge.py         # Discover, audit, plan and run
|   |-- merge.py              # Unified command-line launcher
|   |-- check_dependencies.py # Structural and runtime checks
|   `-- run_tests.py          # Unified test runner
|-- skills/unimerge-auto-merge/SKILL.md  # Portable agent workflow
|-- tests/                    # Interface, solver, and integration tests
|-- LEGAL.md
`-- LICENSE
```

<a id="installation"></a>
## 🔧 Environment & Installation

### Supported Environment Matrix

| Component | Requirement / Recommendation | Notes |
| :--- | :--- | :--- |
| **OS & Python** | Linux (Ubuntu 20.04/22.04+), **Python 3.10–3.12** (3.12 recommended) | Standard CUDA Linux environment |
| **PyTorch & CUDA** | **PyTorch `>= 2.4`** with **CUDA 12.1 / 12.4** | Install CUDA-matched `torch` first; preserve host `torch` when installing requirements |
| **Core Runtime** | **`transformers==5.5.4`** (`requirements.txt`) | Required for native `Qwen3_5ForConditionalGeneration` (verified by `check_dependencies.py`) |
| **Supported Architecture** | **Qwen3.5 Dense (`2B / 4B / 9B`)** | Supports mixed LLM + MLLM merging under shared Base |
| **Optional Acceleration & Serving** | `flash-linear-attention` (`fla`), `vllm>=0.18.0` | `fla` accelerates Qwen3.5 Gated DeltaNet (strongly recommended for `ModuleFit`); `vllm` is for post-merge serving. `scripts/prepare_calib.py` needs only Python stdlib + `Pillow` (no `datasets` package required). |

### Step-by-Step Setup & Self-Check

```bash
# 1. Create a clean Python 3.12 environment (skip if reusing an existing CUDA PyTorch env)
conda create -n unimerge python=3.12 -y
conda activate unimerge

# 2. Install CUDA-enabled PyTorch matching your GPU driver (example: CUDA 12.4)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 3. Clone Uni-merge and install toolkit dependencies (preserving host torch)
git clone https://github.com/inclusionAI/Uni-merge.git
cd Uni-merge
pip install -r requirements.txt

# (Optional) Accelerated Qwen3.5 kernels (recommended for ModuleFit) & vLLM serving
# pip install flash-linear-attention
# pip install "vllm>=0.18.0"

# 4. Verify package integrity, runtime readiness, and unit tests
python core/baseline.py verify-package
python scripts/check_dependencies.py --strict-runtime
python scripts/run_tests.py
```

`check_dependencies.py` validates all 34 baseline/scope plans, Python syntax, and runtime imports (`--strict-runtime` enforces `transformers==5.5.4` and `Qwen3_5ForConditionalGeneration`; omit it on CPU-only machines to run structural checks only). Use `--report /abs/path/report.json` to choose a custom report path, and `run_tests.py --require-full` for full runtime validation.

### Hardware, VRAM & Storage Guidelines

| Method Family | Typical GPU Requirement (`2B / 4B / 9B`) | Disk & Scratch Notes |
| :--- | :--- | :--- |
| **`WUDI` / `OptMerge`** *(Data-free)* | 1 × 24 GB GPU covers `2B / 4B / 9B` | Reserve ~`(K + 2) × model_size` for `K` experts + Base + merged export |
| **`CADS-Flow` / `CalibFlow`** *(Recommended)* | 1 × 24 GB for `2B / 4B`; 1 × 40–80 GB or multi-GPU (`--gpus 0,1,2,3`) for `9B` (minutes for 10–16 experts) | Same as above; if using `--cads-gram-cache` for multi-`λ` sweeps, point it to local fast scratch (e.g., `/tmp`) and remove it afterward |
| **`ModuleFit`** *(Hierarchical fitting)* | Higher activation & solve memory; multi-GPU 80 GB class recommended for `9B` | Install `flash-linear-attention` for fast Qwen3.5 forward passes |

> **Quick troubleshooting**:
> - If `Qwen3_5ForConditionalGeneration` import fails, verify `python -c "import transformers; print(transformers.__version__)"` prints **`5.5.4`**.
> - Always append `--dry-run` on a new expert pool to validate checkpoint compatibility, visual policies, and calibration counts before loading model weights onto GPUs.

<a id="agent-auto-merge"></a>
## 🤖 One-Click Agent & Calibration Pipeline (v1.1)

**Open Weights + Merging Toolkit + Calibration Data (Agent-Sourced or Self-Provided) + One-Click Agent**. Start with [released checkpoints](#models) or build a new merge from same-base specialists. Calibration packs work across all activation-calibrated baselines (`CalibFlow`, `CADS-Flow`, `ModuleFit`, `RegMean++`, etc.), while data-free baselines (`WUDI`, `OptMerge`) skip data prep.

**1. Supply or auto-build answer-free calibration data.** Either build from the 9 built-in domains + mixed `general_anchor` below, bind your own private JSONLs via `--dataset ROLE=/abs/path.jsonl`, or let an Agent discover tailored `train`-only datasets via our [6-angle data sourcing protocol](docs/CALIBRATION_DATA.md#6-angle-expert-data-sourcing-protocol).

```bash
python scripts/prepare_calib.py --domains all --samples 256 --out ./calib_data
python scripts/prepare_calib.py --validate ./calib_data/*.jsonl --min-samples 256 --strict-answer-free
```

**2. Discover specialists and audit licenses.** Review the suggested method, roles, upstream terms and download commands before running a merge.

```bash
python scripts/auto_merge.py discover --base Qwen3.5-9B --license-allow apache-2.0,mit --limit 5
python scripts/auto_merge.py plan --base Qwen/Qwen3.5-9B \
  --expert ocr=OpenTensorLab/Qwen3.5-9B-Signature --expert code=Tesslate/OmniCoder-9B \
  --calib-dir ./calib_data --gpus 0,1,2,3 --output ./outputs/merged/model --write-plan plan.md
```

Replan with local checkpoint paths after downloading. Use `--prepare-calib` for missing pools and `--run-dry-run` for preflight. Only `--execute` starts the real merge. Verify redistribution rights before publishing.

**3. Copy-and-run Agent prompt (Antigravity / Claude Code / Codex / OpenClaw).** Hand [the portable skill](skills/unimerge-auto-merge/SKILL.md) to any coding agent — fill in your Base, specialist focus (e.g., document OCR, desktop GUI grounding, coding), and data mode so the agent automatically audits licenses, selects or builds `train`-only answer-free calibration data along 6 angles, validates it, and runs `--dry-run`:

```markdown
Follow `skills/unimerge-auto-merge/SKILL.md` and `docs/CALIBRATION_DATA.md` in Uni-merge.
- Shared Base: `[Qwen/Qwen3.5-9B or /abs/path/to/base]`
- Specialists & Focus:
  1. `ocr` = `[HF repo or /abs/path]` (Focus: `[high-res document & table OCR]`)
  2. `gui` = `[HF repo or /abs/path]` (Focus: `[desktop & web UI element grounding]`)
  3. `code` = `[HF repo or /abs/path]` (Focus: `[Python/C++ coding]`)
- Data Mode: `[Auto-source public train splits / Use my local ROLE=/abs/path.jsonl + auto-source rest]`
- Method & GPUs: `[calibflow (--lambda-gen 1.0) / cads-flow]`, `[16-256, default 256]` samples/expert, GPUs `[0,1,2,3]`, output `[/abs/path/to/output/model]`

Profile each specialist & audit upstream licenses, source strictly answer-free `train`-only calibration JSONLs matching each expert's focus (plus `general_anchor.jsonl` for CalibFlow), show an Expert Data Selection & Anti-Leakage Table, validate with `--strict-answer-free`, and stop after `scripts/merge.py --dry-run` for review.
```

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
| `--visual-policy` | `exclude_text_only`, `include_all` (alias `weight_only`), or `freeze_base` (alias `freeze_vision`). Applies to RegMean++, ModuleFit, and the CADS/CalibFlow family. |
| `--lambda-gen FLOAT` | CalibFlow general-anchor strength (default `0`; recommended `1.0` with `--general-data`). |
| `--general-data PATH` | CalibFlow general-domain calibration JSONL. Required when `--lambda-gen > 0`. |
| `--general-samples N` | CalibFlow general-domain calibration budget (default `256`). |
| `--gpus` | Required comma-separated physical GPU IDs, e.g. `0,1,2,3`. |
| `--output` | Required new absolute directory for the merged checkpoint. |
| `--dry-run` | Print the validated input and scope plan without loading model weights. |

> Solver hyperparameters (prompt-normalized Gram collection, two-pass `smooth_tanh` IRLS schedule, frozen Base anchor carrier, deterministic `role_hash` sampling, and optional Gram caching) use tuned defaults automatically. Run `python scripts/merge.py --help` to inspect advanced and research/ablation flags.

With `exclude_text_only`, only experts with sampled image inputs contribute to the visual modules. If none have image inputs, visual weights are copied from the Base. ModuleFit and RegMean++ copy the visual donor directly when only one image-calibrated expert participates. All expert roles remain eligible for the language model. `include_all` includes all experts in the visual weight pool, and `freeze_base` preserves the Base vision tower.

<a id="example-1-cads-flow-10-in-1-general-merge"></a>
### Example 1. CADS-Flow *(Recommended · Lightweight Specialist-Only Merge)*

> **Data required**: Answer-free **specialist validation / calibration data** (**`16–256` samples/expert**, default `256` — `16` already works for fast runs or scarce-data domains; `192–256` is recommended for large multi-expert pools). You can either **supply your own domain JSONL files manually**, or use our built-in **[Auto-Merge Agent](#agent-auto-merge)** / `scripts/prepare_calib.py` to automatically discover, collect, and validate answer-free prompts for each specialist.

The number of merged experts is **unrestricted (`K ≥ 2`)**—simply add as many `--expert` / `--dataset` pairs as needed (the example below shows 10 experts in the style of `General-10in1`). To reproduce the released `General-10in1` checkpoints, supply the original shared Base, ten specialist checkpoints, calibration sets, corresponding role names (which control the default sampling seed), and `--samples-per-expert 192`.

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

<a id="example-2-calibflow-with-a-general-anchor"></a>
### Example 2. CalibFlow *(Recommended Flagship · Specialist + General Anchor)*

> **Data required**: Answer-free **specialist validation / calibration data** (**`16–256` samples/expert**, default `256`) **+ general-domain anchor data** (`--general-data`, `16–256` samples, default `256`). Supports **any number of experts (`K ≥ 2`)**. You can either **supply both manually**, or use our built-in **[Auto-Merge Agent](#agent-auto-merge)** / `scripts/prepare_calib.py` to automatically collect and validate both specialist packs and `general_anchor.jsonl`.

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
  --gpus 0,1,2,3 \
  --output /abs/path/to/outputs/calibflow/model
```

By default, **CalibFlow** uses the frozen Base activation carrier and two-pass `smooth_tanh` IRLS, so general-domain inputs regularize curvature without introducing another expert checkpoint—making it our flagship choice for large general + vertical pools (such as `Domain-Mix 16-in-1`). When sweeping multiple `--lambda-gen` values on the same expert pool, you may optionally pass `--cads-gram-cache /abs/path/to/local-scratch` to reuse verified Gram statistics.

<a id="example-3-modulefit-baseline"></a>
### Example 3. ModuleFit *(Hierarchical Fitting Baseline)*

> **Data required**: Answer-free **specialist validation / calibration data** (`256` samples/expert by default). You can either **supply your own domain JSONL files manually**, or use our built-in **[Auto-Merge Agent](#agent-auto-merge)** / `scripts/prepare_calib.py` to automatically collect and validate them.

```bash
python scripts/merge.py \
  --baseline modulefit \
  --parameter-scope with-vision \
  --visual-policy exclude_text_only \
  --base /abs/path/to/Qwen3.5-9B-Base \
  --expert ocr=/abs/path/to/expert-ocr \
  --expert math=/abs/path/to/expert-math \
  --dataset ocr=/abs/path/to/ocr-calib.jsonl \
  --dataset math=/abs/path/to/math-calib.jsonl \
  --gpus 0,1,2,3 \
  --output /abs/path/to/outputs/modulefit/model
```

ModuleFit provides a strong hierarchical linear, attention, FFN, and block fitting comparison baseline. Because it requires substantially higher GPU memory and longer runtime than closed-form spectral flow, we recommend starting with **CADS-Flow** (Example 1) or **CalibFlow** (Example 2) for most multi-expert merges.

<a id="example-4-wudi-data-free"></a>
### Example 4. WUDI *(Data-Free Baseline & Language-Only Scope)*

> **Data required**: **None (data-free)** — merges directly from checkpoint deltas with no calibration or validation datasets required.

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

The 34 preset files under `configs/with-vision/` and `configs/without-vision/` specify tensor treatment independently for each method. Copy a preset to customize it, then pass its absolute path or a directory of per-method JSON files to `--parameter-scope`.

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

The include and exclude expressions select eligible tensors. `solver_ndim` specifies matrix-valued solver inputs. `expert_mean_keys` selects equal-weight averaging for designated tables. `non_solver_policy` defines the treatment of other selected tensors, while `excluded_policy` preserves excluded Base parameters. Additional method-specific settings include `modulefit_blocks`, `modulefit_stages`, and `compact_svd`.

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
