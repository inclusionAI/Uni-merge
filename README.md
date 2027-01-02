<div align="center">

<a href="https://www.inclusion-ai.org/Uni-merge/">
  <img src="https://raw.githubusercontent.com/inclusionAI/Uni-merge/refs/assets/live/unimerge-banner.svg" alt="Uni-merge: Standing on Open Giants. Zero Retraining." width="100%">
</a>

<br>

<h1>
  <img src="docs/assets/unimerge-logo.png" alt="Uni-merge Logo" width="44" align="absmiddle">&nbsp;&nbsp;Uni-merge
</h1>

<p>
  <strong>Standing on the Shoulders of Open Giants — Unified Training-Free Model Merging for LLMs and MLLMs</strong>
</p>

<p>
  <strong>🌐 English</strong> &nbsp;|&nbsp; <a href="README_ZH.md">简体中文</a>
</p>

<p>
  <a href="https://www.inclusion-ai.org/Uni-merge/"><img src="https://img.shields.io/badge/Project%20Page-Live%20Hub-1E4D9B?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/collections/inclusionAI/uni-merge"><img src="https://img.shields.io/badge/HuggingFace-Models%20%26%20Bench-fbbf24?style=flat-square&logo=huggingface&logoColor=111827" alt="HuggingFace Collection"></a>
  <a href="#research-benchmark"><img src="https://img.shields.io/badge/Papers-arXiv-b91c1c?style=flat-square&logo=arxiv&logoColor=white" alt="Papers"></a>
  <a href="#contact"><img src="https://img.shields.io/badge/Contact-Team-0d9488?style=flat-square&logo=gmail&logoColor=white" alt="Contact"></a>
</p>

<p>
  <a href="#news"><strong>🔥 News</strong></a> ·
  <a href="#models"><strong>📦 Models</strong></a> ·
  <a href="#methods"><strong>🧰 Toolkit</strong></a> ·
  <a href="#research-benchmark"><strong>📚 Papers &amp; Benchmark</strong></a> ·
  <a href="#quick-start"><strong>⚡ Quick Start</strong></a> ·
  <a href="#contact"><strong>📬 Contact</strong></a>
</p>

</div>

---

**Standing on the shoulders of open-source giants**, **Uni-merge** is an open-source, training-free model merging toolkit that fuses top general and vertical **LLM & MLLM** specialists into one stronger, deployable model — **zero retraining, zero inference overhead**.

<a id="news"></a>
## 🔥 News & Releases

**📦 Models**
<!-- releases:news-models:start -->
- `[2027-01-02]` **Qwen3.5-0.8B Ultra-Scale 24-in-1 & 32-in-1** (BF16 + 3-Tier `imatrix GGUF`, InvSpec + L23 ModuleFit): All-36 **`+8.89` / `+8.75`** (`+2.65` / `+2.51` over 16-in-1) · GSM8K **`+65.4`** · MATH-500 **`+41.8`** · GPQA **`+26.8`** · olmOCR **`45.4 / 46.1`** — [24/32-in-1 ↓](#domain-mix-24-32in1)
- `[2027-01-01]` **Qwen3.8-27B General 10-in-1** (5 LLM + 5 MLLM, BF16 + 3-Tier `imatrix GGUF`): **23/24 gains**, All-24 **`+4.81`** · GPQA **`+24.2`** · AIME-26 **`+16.7`** · LiveCode **`+14.2`** — [Qwen3.8-27B ↓](#qwen38-27b-10in1)
- `[2026-12-30]` **Embodied-9in1 (Qwen3.5-9B)** Embodied & Spatial flagship (8 Full + 1 LoRA, BF16 + `GGUF`): **18/18 gains**, All-18 **`+6.03`** · Embodied-6 **`+11.35`** · RefSpatial **`+19.1`** · MMSI **`+17.2`** — [Embodied-9in1 ↓](#embodied-9in1)
- `[2026-12-28]` **All-Scale Official `imatrix GGUF`** released in-repo across every published checkpoint (`Q8_0` / `Q6_K` / `Q4_K_M` + lossless `mmproj`) — [HF Collection ↗](https://huggingface.co/collections/inclusionAI/uni-merge)
- `[2026-12-27]` **Qwen4-35B-A3B MoE 10-in-1** (3 Full + 7 LoRA): All-19 **`+2.51`** · SecEval **`+17.4`** · C-Eval **`+16.3`** — [Qwen4 MoE ↓](#qwen4-moe-10in1)
- `[2026-12-23]` **Domain-Mix 16-in-1 (0.8B–9B)** General + Vertical flagship: 9B MATH-500 **`+29.8`** · EmbSpatial **`+11.2`** — [Domain-Mix 16 ↓](#domain-mix-16in1)
- `[2026-12-22]` **General-10in1 (0.8B–9B)** Reasoning flagship: 9B MATH-500 **`+36.2`** · LiveCode **`+21.7`** — [General-10in1 ↓](#general-10in1)
<!-- releases:news-models:end -->

**🔬 Methods**
- `[2026-12-30]` **`InvSpec` & `PythaFold`** released: quadruple-invariant single-Cholesky RDR-8 spectral solver + zero-Gram block-foldable nonlinear transport — [Toolkit ↓](#methods)
- `[2026-12-29]` **`ModuleFit`** paper released: FP64 4-stage hierarchical activation fitting for high-conflict **2B & 0.8B** merges — [arXiv:2612.44671 ↗](https://arxiv.org/abs/2612.44671)
- `[2026-12-24]` **`CalibFlow`** (incl. **`CADS-Flow`** & **`TR-CalibFlow-MoE`**) paper released: general anchor (`λ_gen`), 2-pass smooth IRLS & 3D sparse MoE slicing — [arXiv:2612.38977 ↗](https://arxiv.org/abs/2612.38977)

**🧰 Toolkit**
- `[2026-12-31]` **`Pre-Merge Expert Audit & Solver Router`** (`SKILL.md` + 3 CLIs): fail-closed 6-Gate screening (LoRA target check, ΔW norm, Base-template format-drift smoke test & auto solver routing) — [Audit Skill ↗](skills/expert-premerge-audit/SKILL.md)
- `[2026-12-30]` **`19 Solvers`** (13 community + 6 in-house) with native **`Gemma-4` hybrid RoPE** & **`6 MoE Families`** support — [MoE Support ↓](#moe-support)
- `[2026-12-27]` Zero-copy **Full + 3D MoE LoRA** hybrid loading with **`60×+ SparseDelta`** lossless streaming — [Quick Start ↓](#quick-start)
- `[2026-12-23]` **`Auto-Merge Agent`** (`SKILL.md`): automated license audit & answer-free calibration builder across **9 domains** — [Agent Skill ↗](skills/unimerge-auto-merge/SKILL.md)

**🧪 Benchmark**
- `[2026-12-29]` **MergeBench-VL Validation Pack**: model-grouped `1k / 3k / 256` calibration & validation sets across **`34,269 shared images`** — [Validation Data ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/validation_dataset/README.md)
- `[2026-12-23]` **MergeBench-VL (12 Experts · 6 MLLM Domains)**: Qwen3.5-9B `69.22 → 81.48` (**`+12.26`**), Gemma-4-12B-IT `55.10 → 68.81` (**`+13.71`**), **25 reproducible evals** — [HF Hub ↗](https://huggingface.co/inclusionAI/MergeBench-VL)

<a id="models"></a>
## 📦 Released Checkpoints

<!-- releases:models-tip:start -->
> [!TIP]
> **Which of the 13 released checkpoints should I use?** Choose **[Qwen3.8-27B 10-in-1](#qwen38-27b-10in1)** for 27B dense flagship reasoning & multimodal balance, **[Domain-Mix 24/32-in-1 (0.8B)](#domain-mix-24-32in1)** for ultra-scale edge merging (up to 32 specialists in 1.75 GB), **[Embodied-9in1](#embodied-9in1)** for 3D embodied & spatial perception, **[Qwen4-MoE 10-in-1](#qwen4-moe-10in1)** for Sparse-MoE efficiency, **[Domain-Mix 16-in-1](#domain-mix-16in1)** for broadest 0.8B–9B General + Vertical coverage, or **[General-10in1](#general-10in1)** for peak 0.8B–9B general & reasoning gains.
> Tables below mirror our [Project Page](https://www.inclusion-ai.org/Uni-merge/#models): each cell reports **category-level average gain vs Base** (`+Δ` across improved benchmarks) alongside top benchmark jumps. Full positive-gain breakdowns (`Category | Benchmark | Base | UniMerge | Δ vs Base`) live in each [HuggingFace model card](https://huggingface.co/collections/inclusionAI/uni-merge) and the interactive explorer.
<!-- releases:models-tip:end -->

<!-- releases:models-featured:start -->
<a id="domain-mix-24-32in1"></a>
### 🚀 UniMerge Qwen3.5-0.8B Ultra-Scale 24-in-1 & 32-in-1 Series (Edge Multi-Expert Flagship · Apache-2.0)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th rowspan="2" align="center">Avg Gain<br><sub>(vs Base)</sub></th>
      <th align="center">General Benchmarks</th>
      <th colspan="3" align="center">Specialist Benchmarks</th>
    </tr>
    <tr>
      <th align="center">Common-8 General</th>
      <th align="center">Reasoning & 16K Thinking</th>
      <th align="center">Agent, GUI & Decision</th>
      <th align="center">Multilingual Document & OCR</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-32in1"><strong>UniMerge 0.8B (32-in-1)</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-32in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-0.8B · 32 Experts (14 LLM + 18 MLLM) · InvSpec + L23 ModuleFit<br><strong>+2.51</strong> over 16-in-1 · Official 3-Tier <code>imatrix GGUF</code> (Q8_0 / Q6_K / Q4_K_M + mmproj-BF16)</sub></td>
      <td align="center"><strong>+8.8</strong><br><sub>24/36 gains (All-36 46.76)</sub></td>
      <td align="center"><strong>+14.9</strong><br><sub>ARC-C +27.7, MMMU +17.0, MMBench +15.0, BBH +9.3</sub></td>
      <td align="center"><strong>+37.7</strong><br><sub>GSM8K +62.6, MATH-500 +41.8, GPQA +26.8, LiveCode +6.3</sub></td>
      <td align="center"><strong>+8.9</strong><br><sub>Jev +14.4, When2Call +13.0, ScreenSpot-v2 +6.2, OR-Bench +13.4</sub></td>
      <td align="center"><strong>+6.7</strong><br><sub>ThaiOCR +10.8, JDocQA +5.7, olmOCR +3.7</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-24in1"><strong>UniMerge 0.8B (24-in-1)</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-24in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-0.8B · 24 Experts (10 LLM + 14 MLLM) · InvSpec + L23 ModuleFit<br><strong>+2.65</strong> over 16-in-1 · Common-8 <strong>55.80</strong> (#1) · Official 3-Tier <code>imatrix GGUF</code></sub></td>
      <td align="center"><strong>+8.9</strong><br><sub>26/36 gains (All-36 46.90)</sub></td>
      <td align="center"><strong>+13.0</strong><br><sub>ARC-C +27.8, MMMU +16.1, MMBench +16.0, BBH +10.1, IFEval +3.1</sub></td>
      <td align="center"><strong>+36.8</strong><br><sub>GSM8K +65.4, MMLU +51.4, MATH-500 +41.8, GPQA +18.7</sub></td>
      <td align="center"><strong>+9.6</strong><br><sub>OR-Bench +16.9, When2Call +16.5, Jev +14.2, ScreenSpot-Pro +4.8, BFCL +3.1</sub></td>
      <td align="center"><strong>+5.5</strong><br><sub>ThaiOCR +9.9, JDocQA +3.6, olmOCR +3.1</sub></td>
    </tr>
  </tbody>
</table>

<a id="qwen38-27b-10in1"></a>
### 🏆 UniMerge Qwen3.8-27B 10-in-1 Series (27B Dense Flagship · 5 LLM + 5 MLLM · Apache-2.0)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th rowspan="2" align="center">Avg Gain<br><sub>(vs Base)</sub></th>
      <th align="center">General Benchmarks</th>
      <th colspan="3" align="center">Specialist Benchmarks</th>
    </tr>
    <tr>
      <th align="center">General-7 (7/7 gains)</th>
      <th align="center">Reasoning & Code</th>
      <th align="center">Agent & Tool Use</th>
      <th align="center">MLLM Spatial & OCR</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.8-27B-General-10in1"><strong>UniMerge Qwen3.8-27B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.8-27B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.8-27B · 5 LLM + 5 MLLM · TR-CalibFlow<br>Retention <strong>105.15%</strong> · Official 3-Tier <code>imatrix GGUF</code> (Q8_0 / Q6_K / Q4_K_M + mmproj-BF16)</sub></td>
      <td align="center"><strong>+5.0</strong><br><sub>23/24 gains (All-24 +4.8)</sub></td>
      <td align="center"><strong>+4.0</strong><br><sub>Hallusion +7.5, MMStar +6.0, MMMU +4.2, MMLU-Pro +3.8</sub></td>
      <td align="center"><strong>+18.4</strong><br><sub>GPQA 48.0→72.2, AIME-26 +16.7, LiveCode +14.2</sub></td>
      <td align="center"><strong>+2.8</strong><br><sub>Terminal-Bench +9.5, BFCL-MT +3.5, MATH-500 +2.4</sub></td>
      <td align="center"><strong>+2.2</strong><br><sub>EmbSpatial 72.7→79.3, olmOCR +4.1, DocVQA +0.9</sub></td>
    </tr>
  </tbody>
</table>

<a id="embodied-9in1"></a>
### 🤖 UniMerge Embodied-9in1 Series (Embodied & Spatial Perception · 8 Full + 1 LoRA · Apache-2.0)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th rowspan="2" align="center">Avg Gain<br><sub>(vs Base)</sub></th>
      <th align="center">General Benchmarks</th>
      <th colspan="3" align="center">Specialist Benchmarks</th>
    </tr>
    <tr>
      <th align="center">General-7 (7/7 gains)</th>
      <th align="center">Embodied-6 (Spatial & 3D)</th>
      <th align="center">Fine-Grained-5 (GUI & High-Res)</th>
      <th align="center">Anti-Shortcut MM-Gain</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1"><strong>UniMerge Embodied 9B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-9B · 4 Core Embodied + 5 Perception · CalibFlow (λ<sub>gen</sub>=1.0)<br>Retention <strong>102.87%</strong> · Official <code>imatrix GGUF</code> (Q8_0 / Q4_K_M + mmproj-F16)</sub></td>
      <td align="center"><strong>+6.0</strong><br><sub>18/18 gains (All-18 +6.03)</sub></td>
      <td align="center"><strong>+2.1</strong><br><sub>MMMU +3.0, IFEval +2.6, MMStar +2.5</sub></td>
      <td align="center"><strong>+11.4</strong><br><sub>RefSpatial 47.3→66.4, MMSI +17.2, RoboSpatial +12.2, EmbSpatial +10.8</sub></td>
      <td align="center"><strong>+5.1</strong><br><sub>ScreenSpot-Pro 41.4→49.7, HR-4K +6.5, ZoomBench +4.4</sub></td>
      <td align="center"><strong>+5.3 ~ +16.0</strong><br><sub>MMSI +16.0, CV-Bench +5.7, BLINK +5.3</sub></td>
    </tr>
  </tbody>
</table>

<a id="qwen4-moe-10in1"></a>
### ⚡ UniMerge Qwen4-MoE 10-in-1 Series (Sparse-MoE Hybrid · 3 Full + 7 LoRA · Apache-2.0)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th rowspan="2" align="center">Avg Gain<br><sub>(vs Base)</sub></th>
      <th align="center">General Benchmarks</th>
      <th colspan="3" align="center">Specialist Benchmarks</th>
    </tr>
    <tr>
      <th align="center">General-9 (6 gains)</th>
      <th align="center">LLM Specialist</th>
      <th align="center">MLLM Specialist</th>
      <th align="center">Thinking Reasoning</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen4-35B-A3B-General-10in1"><strong>UniMerge Qwen4-35B-A3B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen4-35B-A3B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen4-35B-A3B · 3 Full + 7 LoRA · Base-Anchored CalibFlow<br>Retention <strong>103.59%</strong> · Strict Absorption <strong>99.09%</strong> (10/10 audited; gains <strong>101.95%</strong>)</sub></td>
      <td align="center"><strong>+4.7</strong><br><sub>14 gains (All-19 +2.5)</sub></td>
      <td align="center"><strong>+4.0</strong><br><sub>C-Eval 59.8→76.1, IFEval +5.4, MMMU +1.0</sub></td>
      <td align="center"><strong>+6.9</strong><br><sub>SecEval 60.6→78.0, CTI-MCQ +11.4, HE+ +3.1, BFCL +2.0</sub></td>
      <td align="center"><strong>+1.6</strong><br><sub>TVGBench-Halo 34.6→36.2</sub></td>
      <td align="center"><strong>+3.1</strong><br><sub>MATH-500 79.6→83.0, LiveCode +2.9</sub></td>
    </tr>
  </tbody>
</table>
<!-- releases:models-featured:end -->

<a id="domain-mix-16in1"></a>
### 🚀 UniMerge Domain-Mix 16-in-1 Series (Flagship · General + Vertical)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th rowspan="2" align="center">Avg Gain<br><sub>(vs Base)</sub></th>
      <th align="center">General Benchmarks</th>
      <th colspan="5" align="center">Specialist Benchmarks</th>
    </tr>
    <tr>
      <th align="center">Common-8</th>
      <th align="center">LLM General</th>
      <th align="center">LLM Vertical</th>
      <th align="center">MLLM General</th>
      <th align="center">MLLM Vertical</th>
      <th align="center">16K Thinking</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-DomainMix-16in1"><strong>UniMerge 9B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-DomainMix-16in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-9B</sub></td>
      <td align="center"><strong>+7.5</strong><br><sub>19 gains</sub></td>
      <td align="center"><strong>+1.6</strong><br><sub>MMStar +3.0</sub></td>
      <td align="center"><strong>+21.5</strong><br><sub>GSM8K 69.8→95.4</sub></td>
      <td align="center"><strong>+4.9</strong><br><sub>AfriMMLU +8.2</sub></td>
      <td align="center"><strong>+5.2</strong><br><sub>ScreenSpot +5.1, HR-4K +6.0</sub></td>
      <td align="center"><strong>+4.8</strong><br><sub>EmbSpatial 70.4→81.6</sub></td>
      <td align="center"><strong>+20.6</strong><br><sub>MATH-500 51.2→81.0</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-4B-DomainMix-16in1"><strong>UniMerge 4B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-4B-DomainMix-16in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-4B</sub></td>
      <td align="center"><strong>+8.0</strong><br><sub>22 gains</sub></td>
      <td align="center"><strong>+6.9</strong><br><sub>MMMU 40.4→56.3</sub></td>
      <td align="center"><strong>+18.1</strong><br><sub>MMLU 57.0→83.0</sub></td>
      <td align="center"><strong>+3.5</strong><br><sub>AfriMMLU +5.2, BLUEX +5.0</sub></td>
      <td align="center"><strong>+3.0</strong><br><sub>ZoomBench +4.4, OCR +3.4</sub></td>
      <td align="center"><strong>+6.5</strong><br><sub>EmbSpatial +11.0, EcomQA +6.9</sub></td>
      <td align="center"><strong>+15.7</strong><br><sub>MATH-500 50.4→79.0</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-2B-DomainMix-16in1"><strong>UniMerge 2B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-2B-DomainMix-16in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-2B</sub></td>
      <td align="center"><strong>+11.1</strong><br><sub>21 gains</sub></td>
      <td align="center"><strong>+3.2</strong><br><sub>MMMU 36.0→43.4</sub></td>
      <td align="center"><strong>+46.1</strong><br><sub>GSM8K 20.7→81.0</sub></td>
      <td align="center"><strong>+3.7</strong><br><sub>MedMCQA +3.7</sub></td>
      <td align="center"><strong>+4.7</strong><br><sub>ThaiOCR +14.1</sub></td>
      <td align="center"><strong>+5.2</strong><br><sub>VQA-RAD +6.6, PathVQA +6.5</sub></td>
      <td align="center"><strong>+24.8</strong><br><sub>MATH-500 12.0→57.8</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1"><strong>UniMerge 0.8B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-0.8B</sub></td>
      <td align="center"><strong>+12.1</strong><br><sub>20 gains</sub></td>
      <td align="center"><strong>+10.5</strong><br><sub>ARC-C 43.4→66.3, IFEval +4.8</sub></td>
      <td align="center"><strong>+49.0</strong><br><sub>MMLU 3.9→52.8, GSM8K +49.0</sub></td>
      <td align="center"><strong>+3.5</strong><br><sub>AfriMMLU +5.2, MedQA +3.3</sub></td>
      <td align="center"><strong>+1.7</strong><br><sub>Jev-Decisions +2.2, ScreenSpot +1.1</sub></td>
      <td align="center"><strong>+4.9</strong><br><sub>EmbSpatial 57.9→65.5, ThaiOCR +4.9</sub></td>
      <td align="center"><strong>+13.6</strong><br><sub>MATH-500 0.0→30.6, LiveCode +6.3</sub></td>
    </tr>
  </tbody>
</table>

<a id="general-10in1"></a>
### ✨ UniMerge General-10in1 Series (Recommended · General)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th rowspan="2" align="center">Avg Gain<br><sub>(vs Base)</sub></th>
      <th align="center">General Benchmarks</th>
      <th colspan="3" align="center">Specialist Benchmarks</th>
    </tr>
    <tr>
      <th align="center">Common-8</th>
      <th align="center">LLM General</th>
      <th align="center">MLLM General</th>
      <th align="center">16K Thinking</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-General-10in1"><strong>UniMerge 9B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-9B</sub></td>
      <td align="center"><strong>+8.4</strong><br><sub>18 gains</sub></td>
      <td align="center"><strong>+1.3</strong><br><sub>MMStar 67.5→70.8</sub></td>
      <td align="center"><strong>+22.8</strong><br><sub>GSM8K 69.8→96.1, MMLU +19.3</sub></td>
      <td align="center"><strong>+4.2</strong><br><sub>HR-4K +6.9, ScreenSpot +3.9</sub></td>
      <td align="center"><strong>+23.7</strong><br><sub>MATH-500 51.2→87.4, LiveCode +21.7</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-4B-General-10in1"><strong>UniMerge 4B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-4B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-4B</sub></td>
      <td align="center"><strong>+10.4</strong><br><sub>16 gains</sub></td>
      <td align="center"><strong>+8.5</strong><br><sub>MMMU 40.4→60.7, BBH +18.5</sub></td>
      <td align="center"><strong>+19.0</strong><br><sub>MMLU 57.0→80.4, GSM8K +18.9</sub></td>
      <td align="center"><strong>+3.6</strong><br><sub>ZoomBench +6.4, OCR +4.4</sub></td>
      <td align="center"><strong>+17.9</strong><br><sub>MATH-500 50.4→80.4</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-2B-General-10in1"><strong>UniMerge 2B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-2B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-2B</sub></td>
      <td align="center"><strong>+18.7</strong><br><sub>14 gains</sub></td>
      <td align="center"><strong>+4.5</strong><br><sub>MMMU 36.0→48.6</sub></td>
      <td align="center"><strong>+47.7</strong><br><sub>GSM8K 20.7→79.8, MMLU +36.4</sub></td>
      <td align="center"><strong>+12.5</strong><br><sub>ThaiOCR +21.4, TurkishOCR +14.0</sub></td>
      <td align="center"><strong>+34.0</strong><br><sub>MATH-500 12.0→65.8, GPQA +34.3</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-General-10in1"><strong>UniMerge 0.8B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-0.8B</sub></td>
      <td align="center"><strong>+16.1</strong><br><sub>14 gains</sub></td>
      <td align="center"><strong>+16.0</strong><br><sub>ARC-C 43.4→72.3, MMBench +18.8</sub></td>
      <td align="center"><strong>+39.9</strong><br><sub>GSM8K 0.0→46.1, MMLU +33.6</sub></td>
      <td align="center"><strong>+7.9</strong><br><sub>Jev-Decisions 35.0→60.0, HR-4K +3.6</sub></td>
      <td align="center"><strong>+11.1</strong><br><sub>GPQA 0.0→20.2, MATH-500 +12.0</sub></td>
    </tr>
  </tbody>
</table>

> Interactive category-level breakdowns (`Category | Benchmark | Base | UniMerge | Δ vs Base`), specialist rosters, and merging recipes (`9B` CalibFlow / `4B` CADS-Flow / `2B & 0.8B` ModuleFit for Domain-Mix; `9B/4B/2B` CADS-Flow / `0.8B` CalibFlow `λ_gen=1.0` for General-10in1) are on our [Project Page](https://www.inclusion-ai.org/Uni-merge/#models) and each [HuggingFace model card](https://huggingface.co/collections/inclusionAI/uni-merge). Under the unified default thinking protocol, `Qwen3.5-0.8B` Base loops without closing `</think>` on thinking benchmarks; merging restores normal `</think>` termination.

<a id="capabilities"></a>
<a id="merge-toolkit"></a>
<a id="methods"></a>
## 🧰 Merge Toolkit

- **19 merging methods** — Run InvSpec (RDR-8), PythaFold (0-GB Gram), CalibFlow (dense & Sparse-MoE), CADS-Flow, ModuleFit, and 14 baselines across PMB, SMB, and EMPP from one CLI.
- **Dense & Sparse-MoE LLM/MLLM merging** — Supports dense models (`Qwen3.5`, `Gemma-4`, etc.) and **6 Qwen Sparse-MoE families** with text-only vision isolation (see [Sparse-MoE Architecture Support](#moe-support)).
- **Zero-copy hybrid inputs** — Mix full BF16 weights, PEFT / 3D MoE LoRAs, and lossless streaming SparseDeltas without writing expanded intermediate checkpoints.
- **Auto-Merge Agent** — Discover experts, audit licenses, prepare answer-free calibration data (16–256 samples per expert for CADS-Flow, CalibFlow, InvSpec, and 24 for zero-Gram PythaFold), and plan the merge.

### Supported Merging Methods (19 Baselines)

Calibration budgets are per expert and configurable via `--samples-per-expert` (no upper limit on the number of experts, `K ≥ 2`). A dash indicates a data-free method. The optional general calibration budget for CalibFlow, InvSpec, and PythaFold is independent of the per-expert budget.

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
| SMB | **`modulefit`** | `module-fit` | 256 | Two-class (`image : non-image`) + expert-expectation energy normalized hierarchical linear, attention, FFN, and block fitting (`--use-response` supported). [Paper](#research-benchmark) |
| SMB | **`cads-flow`** | `cads`, `cads-step1` | 16–256 (default 256) | Conflict-aware dual-subspace spectral flow with one solve. [Paper](#research-benchmark) |
| SMB | **`cads-flow-irls`** | `cads-irls` | 16–256 (default 256) | Two-pass spectral flow with functional-residual reweighting. |
| SMB | **`calibflow`** | `cads-flow-v2` | 16–256 (default 256) | General-anchor regularization (λ_gen) and two-pass smooth-tanh IRLS with a frozen Base carrier. [Paper](#research-benchmark) |
| SMB | **`invspec`** | `inv-spec`, `calibflow-v2`, `calibflow-inv` | 16–256 (default 256) | Quadruple-invariant single-Cholesky RDR-8 rational spectral flow + quadratic FP64 leverage projection + 0-FLOP `CoNorm` (23–35× faster than `eigh`, zero clone/noise drift). |
| SMB | **`pythafold`** | `pytha-fold`, `foldmerge`, `fold-merge`, `pd-fbt` | 16–48 (default 24) | **0-GB Gram** pollution-proof subspace-constrained foldable Pythagorean block transport (`L_PD+` + auto `κ_PD`), natively unlocking joint MoE Top-K router + 3D expert co-adaptation with 0 inference overhead. |
| EMPP | `expert-merging-plus` | `empp`, `em++`, `expert-merging++` | 10 | Two-stage teacher–student hidden-state and output alignment. |

CalibFlow extends CADS-Flow-IRLS with a general-domain Gram regularizer whose target update is zero relative to the Base. **InvSpec** upgrades the spectral flow with Marchenko–Pastur noise gating, quality-weighted clone deduplication, deadzone-log scale invariance, quadratic FP64 leverage projection, single-Cholesky RDR-8 solves (`23–35×` faster than `eigh`), and 0-FLOP anchored `CoNorm` 1D norms. **PythaFold** eliminates FP32 Gram caches completely (`0 GB` Gram), performing block-wise foldable nonlinear functional transport directly inside the clean expert subspace (unlocking MoE routers `mlp.gate` alongside 3D experts and 1D norms, then algebraically folding back to native BF16 weights).

#### Frontier Solver Selection: `InvSpec`, `PythaFold`, `CalibFlow / TR-CalibFlow`, & `ModuleFit`

| Regime | Recommended Solver | Key Flags | Rationale |
| :--- | :--- | :--- | :--- |
| **9B–12B+ Dense / Hybrid VLM** | **`InvSpec`** | `--baseline invspec --lambda-gen 1.0 --general-data ...` | #1 Pareto on 25-bench Qwen3.5-9B (`98.10%`) & Gemma-4-12B-IT (`98.93%`), `23–35×` faster than `eigh`, `0.0002%` drift under clones/noise. |
| **256E+ Sparse-MoE / 0-GB Gram Budget** | **`PythaFold`** | `--baseline pythafold --parameter-scope qwen4-moe --general-data ... --general-samples 72` | **0 GB Gram** (saves `>360 GB`), unlocks Top-K MoE routers (`40/40` layers co-adapted, `+3.27 pp` over frozen-router `CalibFlow` on 35B MoE) & #1 on cross-regime 4B (`67.44%`). |
| **0.8B–2B Dense (high `K`)** | **`ModuleFit`** | `--baseline modulefit [--use-response]` | Two-class + expert-expectation energy hierarchical linear → attention → FFN → block fitting prevents compact-model collapse (`K=16`). |
| **27B–31B Heterogeneous Dense** | **`TR-CalibFlow`** | `--baseline calibflow --calibflow-init-mode zero --calibflow-trust-cap 0.35 --lambda-gen 1.0` | Tames heterogeneous community update energies (up to `185×` spread) without hurting generalist stability. |
| **35B–125B+ Sparse-MoE (Gram-anchored)** | **`TR-CalibFlow-MoE`** | `--baseline calibflow --calibflow-init-mode zero --calibflow-trust-cap 0.025 --lambda-gen 1.0 --calibflow-moe-lambda-ratio 1.0` | Adds 3D unrouted-slice protection (`α_{k,e}=0`) + MoE-level safety anchoring with manual trust-region cap. |

> **6-Gate Pre-Merge Audit & Solver Router** (executable CLIs + full rules in [`skills/expert-premerge-audit/SKILL.md`](skills/expert-premerge-audit/SKILL.md) and [`skills/unimerge-auto-merge/SKILL.md`](skills/unimerge-auto-merge/SKILL.md)): **(1) Remote lineage, license, gated, quant & abliteration screen** (`audit_remote_hf.py`) → **(2) Full/LoRA safetensors key diff, visual-graft check & `chat_template` diff** → **(3) CPU streaming `‖ΔW‖/‖W_base‖` norm, special-token drift, pairwise cosine & auto solver routing** (`audit_local_weights.py`) → **(4) Official Base-template 6-prompt format-drift & safety smoke test** (`audit_template_smoke.py`, quarantines empty post-think / looping / broken-vision experts) → **(5) Pool counterbalance & answer-free calibration validation** → **(6) `--dry-run` sign-off**.

<a id="moe-support"></a>
### 🧩 Sparse-MoE Architecture Support

Uni-merge natively adapts our in-house **CalibFlow** solver and checkpoint pipeline to **Sparse-MoE** backbones across **6 Qwen MoE families** (verified by 207 unit tests):

| MoE Architecture (`model_type`) | Preset Scope Dir (`--parameter-scope`) | Representative Backbones |
| :--- | :--- | :--- |
| `qwen4_moe` | [`configs/qwen4-moe/`](configs/qwen4-moe/) | `Qwen/Qwen4-35B-A3B` (256-expert Top-8 MoE + PLE + Vision) |
| `qwen4_exp` | [`configs/qwen4-exp/`](configs/qwen4-exp/) | `Qwen/Qwen3.8-Flash-Next` (125B+ Sparse-MoE + PLE + Vision) |
| `qwen3_5_moe` | [`configs/qwen35-moe/`](configs/qwen35-moe/) | `Qwen3.5-MoE` hybrid linear-attention + MoE models |
| `qwen3_vl_moe` · `qwen3_moe` · `qwen2_moe` | [`configs/qwen-moe/`](configs/qwen-moe/) | `Qwen3-VL-MoE`, `Qwen3-30B-A3B`, `Qwen2-57B-A14B` |

- **In-House MoE Merging (`CalibFlow` / `TR-CalibFlow`)**: Per-expert-slice calibration for 3D fused routed experts (`gate_up_proj`, `down_proj`, with automatic `alpha=0` fallback on unrouted slices), Base-Anchored Zero-Init (`--calibflow-init-mode zero`) + relative-norm trust-region cap (`--calibflow-trust-cap`) to tame outlier full-SFT experts, Active-Only per-layer participation (preventing `1/K` dilution of surgical adapters), and automatic protection of MoE routers (`mlp.gate`), PLE / N-gram tables, `mtp.*`, and untouched vision layers.
- **Zero-Copy Hybrid Full + PEFT LoRA** ([`core/checkpoint_audit/lora.py`](core/checkpoint_audit/lora.py)): Materializes standard 2D LoRAs, non-prefixed text-backbone LoRAs, `modules_to_save`, and 3D MoE `ParamWrapper` LoRAs on-the-fly alongside full BF16 checkpoints.
- **Lossless SparseDelta Streaming** ([`scripts/extract_sparse_delta.py`](scripts/extract_sparse_delta.py) · [`core/checkpoint_audit/sparse_delta.py`](core/checkpoint_audit/sparse_delta.py)): Extracts and streams lossless sparse deltas for 100B+ MoE checkpoints (`60×+` disk compression) without staging full duplicate weights.

<details><summary><strong>🗂️ Repository Structure</strong></summary>

```text
Uni-merge/
|-- backends/
|   |-- pmb/                  # Parameter-space merging and WUDI
|   |-- smb/                  # Sample-dependent merging and RegMean
|   |   |-- smb/               # CADS-Flow, CalibFlow, InvSpec, PythaFold, ModuleFit, and others
|   |   |-- regmean/           # Layer-partitioned RegMean
|   |   `-- tests/
|   `-- empp/                 # Expert Merging++ and tests
|-- configs/
|   |-- launcher.json         # Default seed and calibration budgets
|   |-- with-vision/          # 19 full-modality scope presets
|   |-- without-vision/       # 19 language-only scope presets
|   |-- gemma4/               # 19 Gemma-4-12B-IT (gemma4_unified / gemma4) scope presets
|   |-- qwen4-moe/            # Qwen4-35B-A3B Sparse-MoE presets & expert rosters
|   |-- qwen4-exp/            # Qwen3.8-Flash-Next (125B+) Sparse-MoE presets
|   |-- qwen35-moe/           # Qwen3.5-MoE scope presets
|   `-- qwen-moe/             # Generalized Qwen3-MoE / Qwen3-VL-MoE / Qwen2-MoE presets
|-- core/
|   |-- baseline.py           # Planning and backend orchestration
|   |-- parameter_scope.py    # Declarative parameter selection (incl. 3D MoE & routers)
|   |-- resource_probe.py     # GPU/VRAM & memory probe (dense + MoE PLE-aware)
|   `-- checkpoint_audit/     # Safetensors, virtual PEFT LoRA, SparseDelta & tokenizer audits
|-- docs/
|   |-- CALIBRATION_DATA.md   # Public registry and private data guide
|   `-- index.html            # Bilingual project page and Expert Radar
|-- scripts/
|   |-- prepare_calib.py      # Build and validate answer-free packs
|   |-- extract_sparse_delta.py # Streaming lossless sparse-delta extractor for 100B+ MoE
|   |-- auto_merge.py         # Discover, audit, plan and run
|   |-- merge.py              # Unified command-line launcher
|   |-- check_dependencies.py # Structural and runtime checks
|   `-- run_tests.py          # Unified test runner (207 tests incl. MoE/LoRA/SparseDelta)
|-- skills/unimerge-auto-merge/SKILL.md  # Portable agent workflow
|-- tests/                    # Interface, solver, and integration tests
|-- LEGAL.md
`-- LICENSE
```

</details>

<details><summary><strong>🎛️ Parameter Scope Customization &amp; Output Artifacts</strong></summary>

**Parameter scope customization**

The 38 preset files under `configs/with-vision/` and `configs/without-vision/` specify tensor treatment independently for each method. Copy a preset to customize it, then pass its absolute path or a directory of per-method JSON files to `--parameter-scope`.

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
  --base /abs/path/to/Base-Model \
  --baseline calibflow \
  --parameter-scope without-vision \
  --output /abs/path/to/scope-manifest.json
```

**Output Artifacts**

A successful merge produces a checkpoint directory compatible with Hugging Face containing `safetensors` weights, the shard index when applicable, and Base model, tokenizer, and processor configuration files. The checkpoint is ready for downstream inference and evaluation in compatible runtimes.

The launcher retains audit and execution records under `<output-parent>/records/merge-<baseline>-*/`, or under `MERGE_RECORDS_ROOT` when configured. Records include the request, resolved configuration, logs, calibration selection where applicable, delivery receipt, and completion marker. SMB methods with blockwise solvers also export `merge_manifest.json` with per-tensor actions, calibration role participation, numerical diagnostics, and file checksums. CalibFlow records general-anchor and reweighting diagnostics and Gram cache hit/miss counts.

</details>

<a id="research-benchmark"></a>
## 📚 Research & Merging Benchmark

### 📄 Research Papers

- **`[2026-12]` ModuleFit** — *ModuleFit: Preserving Module Composition in Model Merge* ([arXiv:2612.44671](https://arxiv.org/abs/2612.44671) · [PDF](https://arxiv.org/pdf/2612.44671) · `--baseline modulefit`): Hierarchical activation fitting for linear layers, attention, FFNs, and whole blocks with an FP64 solve, paired with MergeBench-VL.
- **`[2026-12]` CalibFlow** *(incl. CADS-Flow)* — *CalibFlow: Self-Calibrated Spectral Flow for Training-Free Model Merging* ([arXiv:2612.38977](https://arxiv.org/abs/2612.38977) · [PDF](https://arxiv.org/pdf/2612.38977) · `--baseline calibflow` / `cads-flow`): General-anchor spectral flow (`λ_gen`) and two-pass smooth-tanh IRLS with a frozen Base carrier for unified LLM and MLLM merging.

*All upcoming in-house model merging papers from our team will be listed here and natively integrated into Uni-merge.*

<a id="mergebench-vl"></a>
### 🧪 MergeBench-VL: Standardized Expert Suite & Validation Datasets for MLLM Merging

MergeBench-VL releases **12 task-specific specialist checkpoints** fine-tuned from two multimodal foundation backbones (**Qwen3.5-9B** and **Gemma-4-12B-IT**, 6 domains each), paired with **per-expert calibration/validation datasets** (`validation_dataset/`) and reproducible baselines across **18 domain benchmarks and 7 general benchmarks** so researchers can compare merging methods on identical experts and data.

| Foundation Backbone | 6-Domain Experts | 18-Bench Avg (`Base → Expert`) | Status & Links |
| :--- | :--- | ---: | :--- |
| **Qwen3.5-9B** | Grounding · Chart · VQA · OCR · GUI · Embodied | `69.22 → 81.48` (`+12.26`) | **Available Now** · [6 Experts ↗](https://huggingface.co/inclusionAI/MergeBench-VL/tree/main/experts/Qwen3.5-9B) · [Validation Data ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/validation_dataset/README.md) · [Per-Bench CSVs ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/results/README.md) |
| **Gemma-4-12B-IT** | Grounding · Chart · VQA · OCR · GUI · Embodied | `55.10 → 68.81` (`+13.71`) | **Available Now** · [6 Experts ↗](https://huggingface.co/inclusionAI/MergeBench-VL/tree/main/experts/Gemma-4-12B-IT) · [Validation Data ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/validation_dataset/README.md) · [Per-Bench CSVs ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/results/README.md) |

- **Model-Specific Validation / Calibration Datasets** ([`validation_dataset/` ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/validation_dataset/README.md)): grouped per backbone (`validation_dataset/{Qwen3.5-9B,Gemma-4-12B-IT}/`) across all 6 domains with **34,269 shared images** (`image.zip`, ~7.23 GB) — **`1k/`** (`1,024`/domain · 6,144 per family, base-wrong & expert-right), **`3k/`** (`3,000`/domain · 18,000 per family, random training-pool calibration samples), and **`expert_responses_256/`** (`256`/domain · 1,536 per family, greedy expert-generated responses).
- [Import the calibration files](docs/CALIBRATION_DATA.md#import-mergebench-vl) to resolve relative image paths and remove reference answers (`python scripts/prepare_calib.py --import-mergebench ...`).
- **Native Gemma-4-12B-IT Support (`gemma4_unified` & `gemma4`)**: Pass `--parameter-scope gemma4` (see [`configs/gemma4/`](configs/gemma4/)) to run all 19 baselines (PMB & SMB, including `invspec`, `pythafold`, `calibflow`, `cads-flow`, and `modulefit`) directly on MergeBench-VL Gemma-4 experts — with automatic tied-`lm_head.weight` compatibility, hybrid sliding/full attention replay, and audio-branch protection.

Download the experts and matching validation data from [HF Hub: inclusionAI/MergeBench-VL](https://huggingface.co/inclusionAI/MergeBench-VL) (Apache-2.0) and run them directly with [Uni-merge’s 19 baselines](#methods) for fair, reproducible comparisons.

<a id="quick-start"></a>
## ⚡ Quick Start

> **End-to-End Recommended Workflow** *(1:1 aligned with our [Project Homepage ↗](https://www.inclusion-ai.org/Uni-merge/#quickstart))*:
>
> **`0. Environment`** → **`1. Pre-Merge Expert Audit Skill`** *(6-Gate expert screening & solver router)* → **`2. Auto-Merge & Calibration Data Skill`** *(license audit & answer-free data mining)* → **`3. One-Click Merge`** *(`CalibFlow` · `InvSpec` · `PythaFold` · `ModuleFit` · `WUDI` · `CADS-Flow`)*

<a id="installation"></a>
### 0. Environment & Installation

- **OS & Python**: Linux (Ubuntu 20.04/22.04+), **Python 3.10–3.12** (`3.12` recommended).
- **PyTorch & CUDA**: **PyTorch `>= 2.4`** with **CUDA 12.1 / 12.4** (install CUDA-matched `torch` first and preserve host `torch` when installing `requirements.txt`).
- **Core Runtime**: **`transformers==5.5.4`** (`requirements.txt`, verified by `check_dependencies.py`).
- **Optional Acceleration & Serving**: `flash-linear-attention` (`fla`, recommended for `ModuleFit`), `vllm>=0.18.0` (Gate 4 smoke test & serving); `scripts/prepare_calib.py` needs only Python stdlib + `Pillow`.

<details>
<summary><strong>📦 Installation &amp; Verification Commands (Click to expand)</strong></summary>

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

# (Optional) Linear-attention acceleration (recommended for ModuleFit) & vLLM serving/audit
# pip install flash-linear-attention
# pip install "vllm>=0.18.0"

# 4. Verify package integrity, runtime readiness, and unit tests
python core/baseline.py verify-package
python scripts/check_dependencies.py --strict-runtime
python scripts/run_tests.py
```

`check_dependencies.py` validates all 38 baseline/scope plans, Python syntax, and runtime imports (`--strict-runtime` enforces `transformers==5.5.4` and runtime model-class availability; omit it on CPU-only machines to run structural checks only). Use `--report /abs/path/report.json` to choose a custom report path, and `run_tests.py --require-full` for full runtime validation.

</details>

<details>
<summary><strong>💻 Hardware, VRAM &amp; Troubleshooting</strong></summary>

- **`WUDI` / `OptMerge`** *(Data-free)*: 1 × 24 GB GPU covers `2B / 4B / 9B`; reserve ~`(K + 2) × model_size` disk for `K` experts + Base + export.
- **`CADS-Flow` / `CalibFlow` / `InvSpec`** *(Spectral)*: 1 × 24 GB for `2B / 4B`; 1 × 40–80 GB or multi-GPU (`--gpus 0,1,2,3`) for `9B+`. When sweeping multiple `λ` values or sharing Grams between `CalibFlow` and `InvSpec`, point `--cads-gram-cache` to fast local scratch (`/tmp`) and clean it afterward.
- **`PythaFold`** *(Zero-Gram nonlinear)*: **0 GB** Gram storage; runs block-by-block on a single 40–80 GB GPU (`9B / 27B / 35B-A3B`) or multi-GPU prefix capture, and folds cleanly back into standard BF16 weights.
- **`ModuleFit`** *(Hierarchical fitting)*: Higher activation & FP64 solve memory; multi-GPU 80 GB class recommended for `9B`, with `flash-linear-attention` installed.
- **Quick troubleshooting**: Verify `transformers==5.5.4` if native model-class import fails, and always run `--dry-run` first on a new expert pool to audit checkpoint compatibility, visual policies, and calibration counts before loading weights onto GPUs.

</details>

<a id="premerge-audit"></a>
### 1. Step 1 · Pre-Merge Expert Audit & Solver Router Skill

> 🛡️ **Portable Agent Skill**: [`skills/expert-premerge-audit/SKILL.md`](skills/expert-premerge-audit/SKILL.md) &nbsp;·&nbsp; 📋 **Audit Criteria & Cases**: [`skills/expert-premerge-audit/references/audit_criteria_and_cases.md`](skills/expert-premerge-audit/references/audit_criteria_and_cases.md)

Run this **fail-closed 6-Gate pre-merge audit** before downloading weights or burning multi-GPU merge hours. It screens out wrong-base / quantized / abliterated / gated repos, mis-targeted vision-only LoRAs, zero-delta clones, extreme `‖ΔW‖/‖W_base‖` outliers, and **Base-template thinking/format-drift bugs** (experts that write answers inside `<think>` and stop), then **auto-routes the optimal solver** (`InvSpec`, `TR-CalibFlow`, `PythaFold`, `ModuleFit`, or `WUDI`).

- **Gate 1–2 (Remote, 0 GPU · 0 GB)**: Exact Base lineage, Full BF16 / LoRA key & visual-graft check, license & `gated` check (`audit_remote_hf.py`).
- **Gate 2–3 (Local CPU, ~60s)**: Tokenizer / `chat_template` / EOS diff, relative `‖ΔW‖_F / ‖W_base‖_F`, vision-tower isolation, special-token drift, pairwise ΔW cosine & **auto solver routing** (`audit_local_weights.py`).
- **Gate 4 (GPU, ~1 min/expert)**: Official Base `chat_template` 6-prompt (+ optional `MATH-500`) vLLM smoke test verifying think-tag closure, non-empty post-think answer rate (`≥ 80%`), loop rate, safety refusal & vision sanity (`audit_template_smoke.py`).

<details>
<summary><strong>🛠️ View 6-Gate Audit CLI Commands (3 Standalone Scripts)</strong></summary>

```bash
# Gate 1 & Remote Gate 2: Zero-download HF metadata, license, gated & key/LoRA check
python3 skills/expert-premerge-audit/scripts/audit_remote_hf.py \
  --base Qwen/Qwen3.6-27B \
  --expert qwopus36=Jackrong/Qwopus3.6-27B-v2 \
  --expert tmax_v11=TMaxxx/tmax-27b-v1.1 \
  --out-json /tmp/audit_remote.json

# Gate 2 (Local) & Gate 3: Streaming ΔW/W_base norm, template diff, cosine & auto solver router
python3 skills/expert-premerge-audit/scripts/audit_local_weights.py \
  --base /abs/path/to/Base-Model \
  --expert llm:qwopus36=/abs/path/to/qwopus36 \
  --expert mllm:zwz2=/abs/path/to/zwz2 \
  --trust-cap 0.35 --sample-layers 24 \
  --out-json /tmp/audit_weights.json

# Gate 4: Official Base-template format-drift, loop, safety & vision smoke test
python3 skills/expert-premerge-audit/scripts/audit_template_smoke.py \
  --base /abs/path/to/Base-Model --include-base \
  --expert llm:qwopus36=/abs/path/to/qwopus36 \
  --expert mllm:zwz2=/abs/path/to/zwz2 \
  --backend vllm --tp 2 --max-tokens 1024 \
  --out-json /tmp/audit_smoke.json
```

</details>

<details>
<summary><strong>🤖 Copy-and-Run Audit Agent Prompt</strong></summary>

```markdown
Follow `skills/expert-premerge-audit/SKILL.md` in Uni-merge.
- Shared Base: `[HF repo or /abs/path/to/base]`
- Candidate Experts: `[name1=org/repo1, name2=org/repo2, ...]`
- Target Scale / Hardware: `[e.g., 27B Dense or 35B-A3B MoE, 8xA100]`

Run Gate 1–2 remote screening first (`audit_remote_hf.py`), then run Gate 2–3 weight/norm/template audit (`audit_local_weights.py`) and Gate 4 Base-template smoke test (`audit_template_smoke.py`) on staged weights. Output the consolidated 6-Gate Verdict Table (`PASS / WARN / QUARANTINE / REJECT`) and recommend the exact Uni-merge solver & CLI flags before merging.
```

</details>

<a id="agent-auto-merge"></a>
### 2. Step 2 · Auto-Merge & Calibration Data Mining Skill

> 🧩 **Portable Agent Skill**: [`skills/unimerge-auto-merge/SKILL.md`](skills/unimerge-auto-merge/SKILL.md) &nbsp;·&nbsp; 📊 **Calibration Data Guide**: [`docs/CALIBRATION_DATA.md`](docs/CALIBRATION_DATA.md)

After passing Step 1, hand your vetted expert pool to the **Auto-Merge Agent Skill** (compatible with Antigravity / Claude Code / Codex / OpenClaw). It automates upstream license compliance, **answer-free `train`-only validation/calibration data mining** (9 built-in domains + `general_anchor` + our [6-angle sourcing protocol](docs/CALIBRATION_DATA.md#6-angle-expert-data-sourcing-protocol) + MergeBench-VL import), strict anti-leakage validation, and `--dry-run` preflighting.

- **Built-in & Custom Data**: Auto-build 9 domains + `general_anchor`, import [MergeBench-VL `validation_dataset/`](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/validation_dataset/README.md), or mix your own `ROLE=/abs/path.jsonl`.
- **Strict Anti-Leakage Hygiene**: Enforces `train`-only splits, zero reference answers (`--strict-answer-free`), and `images: []` for text-only LLM specialists.

<details>
<summary><strong>🛠️ View Calibration Mining &amp; Auto-Merge Planning CLI Commands</strong></summary>

```bash
# 1. Auto-build & strictly validate answer-free calibration data (9 domains + general_anchor)
python scripts/prepare_calib.py --domains all --samples 256 --out ./calib_data
python scripts/prepare_calib.py --validate ./calib_data/*.jsonl --min-samples 256 --strict-answer-free

# 2. Discover same-base specialists, audit licenses, and assemble a preflighted merge plan
python scripts/auto_merge.py discover --base Qwen3.5-9B --license-allow apache-2.0,mit --limit 5
python scripts/auto_merge.py plan --base Qwen/Qwen3.5-9B \
  --expert ocr=OpenTensorLab/Qwen3.5-9B-Signature --expert code=Tesslate/OmniCoder-9B \
  --calib-dir ./calib_data --gpus 0,1,2,3 --output ./outputs/merged/model --write-plan plan.md
```

Replan with local paths after downloading (`--prepare-calib` auto-fills missing packs, `--run-dry-run` preflights with zero GPU load, and only `--execute` launches the real merge).

</details>

<details>
<summary><strong>🤖 Copy-and-Run Auto-Merge &amp; Data Mining Agent Prompt</strong></summary>

```markdown
Follow `skills/unimerge-auto-merge/SKILL.md` and `docs/CALIBRATION_DATA.md` in Uni-merge.
- Shared Base: `[HF repo or /abs/path/to/base]`
- Vetted Specialists & Focus (from Step 1 Audit):
  1. `ocr` = `[HF repo or /abs/path]` (Focus: `[high-res document & table OCR]`)
  2. `gui` = `[HF repo or /abs/path]` (Focus: `[desktop & web UI element grounding]`)
  3. `code` = `[HF repo or /abs/path]` (Focus: `[Python/C++ coding]`)
- Data Mode: `[Auto-source public train splits / Use my local ROLE=/abs/path.jsonl + auto-source rest]`
- Solver & GPUs: `[invspec / calibflow (--lambda-gen 1.0) / pythafold]`, `[24 or 256]` samples/expert, GPUs `[0,1,2,3]`, output `[/abs/path/to/output/model]`

Profile each specialist & audit upstream licenses, mine strictly answer-free `train`-only calibration JSONLs matching each expert's focus (plus `general_anchor.jsonl`), show an Expert Data Selection & Anti-Leakage Table, validate with `--strict-answer-free`, and stop after `scripts/merge.py --dry-run` for review.
```

</details>

<details>
<summary><strong>📄 Calibration JSONL Data Format</strong></summary>

Each calibration file is a UTF-8 JSONL file with one JSON object per line. Supported forms include text questions, multimodal questions with local absolute image paths, and chat records:

```jsonl
{"question": "Explain how binary search works.", "images": []}
{"question": "<image>\nWhat does this chart show?", "images": ["/abs/path/to/chart.png"]}
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "<image>\nRead the text in this image."}], "images": ["/abs/path/to/document.png"]}
```

The `query` field is also accepted. Image placeholders (`<image>`) must match the `images` list length (`images: []` for text-only LLM experts). Assistant turns and reference fields (`answer`, `response`) are ignored. Calibration uses deterministic sampling without replacement with default seed `42`.

</details>

### 3. Step 3 · One-Click Merge Recipes (Examples 1–6)

Supply a shared Base checkpoint, at least two distinct expert directories (`K ≥ 2`, unrestricted), and a new output directory using **absolute paths**. Append `--dry-run` first to validate inputs and scope plans with zero GPU load. Examples 1–5 mirror our [Homepage's 5 Frontier Recipes ↗](https://www.inclusion-ai.org/Uni-merge/#qs-recipes), followed by Example 6 for a 10-expert `CADS-Flow` bash loop.

<details>
<summary><strong>⚙️ Core CLI Options Reference (Click to expand)</strong></summary>

| Option | Purpose |
| :--- | :--- |
| `--baseline` | Required method name or alias from the 19-baseline table (`calibflow`, `invspec`, `pythafold`, `modulefit`, `wudi`, `cads-flow`, etc.). |
| `--base` | Required absolute path to the shared Base checkpoint. |
| `--expert NAME=PATH` | Required at least twice (`K ≥ 2`). Associates a unique role with an expert checkpoint (Full BF16 or PEFT LoRA). |
| `--dataset NAME=PATH`, `--data` | Per-expert answer-free calibration JSONL for sample-dependent methods. |
| `--samples-per-expert N` | Per-expert calibration budget (`16–256`, default `256` for `CalibFlow` / `InvSpec` / `CADS-Flow` / `ModuleFit`; default `24` for `PythaFold`). |
| `--parameter-scope` | **Whether vision modules are merged**: `with-vision` (default, vision + language), `without-vision` (locks Base vision; language only), `gemma4`, or a custom scope path. |
| `--visual-policy` | **Who updates vision modules** *(active under `with-vision`)*: `exclude_text_only` (default — prevents text-only LLM experts from degrading vision), `include_all`, or `freeze_base`. |
| `--lambda-gen FLOAT` | General-anchor regularization strength for `CalibFlow` & `InvSpec` (default `0`; recommended `1.0` with `--general-data`). |
| `--general-data PATH` | Zero-target Base general-anchor calibration JSONL (`CalibFlow`, `InvSpec`, `PythaFold`). |
| `--general-samples N` | General-anchor budget (default `256` for `CalibFlow` / `InvSpec`; `72` recommended for `PythaFold`). |
| `--calibflow-trust-cap FLOAT` | Optional relative update trust-region cap for `TR-CalibFlow` (recommended `0.35`; safe superset of plain `CalibFlow`). |
| `--cads-gram-cache PATH` | Optional fast local scratch (`/tmp`) directory to cache & reuse FP32 Gram matrices across `λ` sweeps or between `CalibFlow` and `InvSpec` (clean up after run). |
| `--gpus` | Required comma-separated physical GPU IDs, e.g. `0,1,2,3`. |
| `--output` | Required new absolute directory for the merged checkpoint. |
| `--dry-run` | Print the validated input and scope plan without loading model weights. |

> **Scope vs. visual policy in one sentence**: `--parameter-scope` decides **whether to touch vision layers** (`with-vision` vs `without-vision`); `--visual-policy` decides **which experts may update vision layers** when merging mixed LLM + MLLM pools (`exclude_text_only` isolates text-only experts from vision weights). Run `python scripts/merge.py --help` for full solver flags.

</details>

<a id="example-1-calibflow"></a>
<a id="example-2-calibflow-with-a-general-anchor"></a>
#### Example 1 · CalibFlow / TR-CalibFlow *(Flagship · General Anchor + Smooth IRLS)*

- **Best for**: Multi-domain LLM + MLLM & 27B–31B / Sparse-MoE merges with peak general retention (`TR-CalibFlow` adds `--calibflow-trust-cap 0.35` as an outlier safety belt).
- **Calibration & Scope**: `16–256` prompts/expert + `256` General Anchor (`--lambda-gen 1.0`), `with-vision` + `exclude_text_only`.

<details>
<summary><strong>💻 View CLI Command — CalibFlow / TR-CalibFlow</strong></summary>

```bash
python scripts/merge.py \
  --baseline calibflow \
  --parameter-scope with-vision \
  --visual-policy exclude_text_only \
  --base /abs/path/to/Base-Model \
  --expert ocr=/abs/path/to/expert-ocr \
  --expert math=/abs/path/to/expert-math \
  --dataset ocr=/abs/path/to/ocr-calib.jsonl \
  --dataset math=/abs/path/to/math-calib.jsonl \
  --lambda-gen 1.0 \
  --general-data /abs/path/to/general-anchor.jsonl \
  --general-samples 256 \
  --calibflow-trust-cap 0.35 \
  --gpus 0,1,2,3 \
  --output /abs/path/to/outputs/calibflow/model
```

> Uses frozen Base activation carrier + 2-pass `smooth_tanh` IRLS by default (`--calibflow-trust-cap 0.35` enables TR-CalibFlow; omit it for plain CalibFlow). Pass `--cads-gram-cache /tmp/gram_cache` if you also plan to run `InvSpec` or sweep multiple `--lambda-gen` values on the same expert pool.

</details>

<a id="example-2-invspec"></a>
#### Example 2 · InvSpec *(NEW · Pareto #1 · Single-Cholesky RDR-8 · 23–35× Faster)*

- **Best for**: 9B–31B dense & hybrid VLMs targeting **#1 Pareto score** (Qwen3.5-9B `98.10%` & Gemma-4-12B-IT `98.93%` on 25 benchmarks), **23–35× faster** solve (~8 min with Gram cache), and quadruple invariance (clone/noise drift `0.0002%`).
- **Calibration & Scope**: `16–256` prompts/expert + `256` General Anchor (`--lambda-gen 1.0`), `with-vision` + `exclude_text_only` (reuses `CalibFlow` `/tmp` Gram cache seamlessly).

<details>
<summary><strong>💻 View CLI Command — InvSpec</strong></summary>

```bash
python scripts/merge.py \
  --baseline invspec \
  --parameter-scope with-vision \
  --visual-policy exclude_text_only \
  --base /abs/path/to/Base-Model \
  --expert ocr=/abs/path/to/expert-ocr \
  --expert math=/abs/path/to/expert-math \
  --dataset ocr=/abs/path/to/ocr-calib.jsonl \
  --dataset math=/abs/path/to/math-calib.jsonl \
  --lambda-gen 1.0 \
  --general-data /abs/path/to/general-anchor.jsonl \
  --general-samples 256 \
  --cads-gram-cache /tmp/gram_cache \
  --gpus 0,1,2,3 \
  --output /abs/path/to/outputs/invspec/model
```

> Aliases: `inv-spec`, `calibflow-v2`. Runs single-Cholesky `rdr8_f64` + CoNorm by default. If you already computed Grams with `CalibFlow`, pointing `--cads-gram-cache` to the same `/tmp` cache solves a full 9B–27B merge in minutes (delete `/tmp/gram_cache` once finished).

</details>

<a id="example-3-pythafold"></a>
#### Example 3 · PythaFold *(NEW · 0 GB Gram · Block-Foldable MoE & Dense)*

- **Best for**: **256E+ Sparse-MoE** & storage-tight clusters — eliminates `>360 GB` Gram cache (**0 GB Gram**), unlocks all MoE routers (`+3.27 pp` over frozen-router CalibFlow on 35B MoE), and achieves **#1 cross-regime 4B** (`67.44%`), folding losslessly back to standard BF16 weights.
- **Calibration & Scope**: Ultra-lightweight `24` prompts/expert + `72` General Anchor (**0 GB Gram cache**), `with-vision` + `exclude_text_only`.

<details>
<summary><strong>💻 View CLI Command — PythaFold</strong></summary>

```bash
python scripts/merge.py \
  --baseline pythafold \
  --parameter-scope with-vision \
  --visual-policy exclude_text_only \
  --base /abs/path/to/Base-Model \
  --expert ocr=/abs/path/to/expert-ocr \
  --expert math=/abs/path/to/expert-math \
  --dataset ocr=/abs/path/to/ocr-calib.jsonl \
  --dataset math=/abs/path/to/math-calib.jsonl \
  --samples-per-expert 24 \
  --general-data /abs/path/to/general-anchor.jsonl \
  --general-samples 72 \
  --gpus 0,1,2,3 \
  --output /abs/path/to/outputs/pythafold/model
```

> Aliases: `pytha-fold`, `foldmerge`, `pd-fbt`. Zero Gram matrices are written to disk (`0 GB` storage overhead), and the exported checkpoint is 100% standard Hugging Face BF16 `safetensors` with zero inference overhead.

</details>

<a id="example-4-modulefit"></a>
<a id="example-3-modulefit-baseline"></a>
#### Example 4 · ModuleFit *(In-House · 4-Stage FP64 Hierarchical Fitting)*

- **Best for**: Compact **high-conflict** merges (`0.8B–2B`, `K ≥ 12`, powering our Domain-Mix 16-in-1 2B checkpoint) where 4-stage FP64 activation fitting resolves capacity interference.
- **Calibration & Scope**: `256` answer-free prompts/expert, `with-vision` + `exclude_text_only` (`flash-linear-attention` recommended).

<details>
<summary><strong>💻 View CLI Command — ModuleFit</strong></summary>

```bash
python scripts/merge.py \
  --baseline modulefit \
  --parameter-scope with-vision \
  --visual-policy exclude_text_only \
  --base /abs/path/to/Base-Model \
  --expert ocr=/abs/path/to/expert-ocr \
  --expert math=/abs/path/to/expert-math \
  --dataset ocr=/abs/path/to/ocr-calib.jsonl \
  --dataset math=/abs/path/to/math-calib.jsonl \
  --gpus 0,1,2,3 \
  --output /abs/path/to/outputs/modulefit/model
```

> Higher VRAM and runtime than closed-form spectral solvers — ideal for compact high-conflict `0.8B–2B` pools; for `9B–35B+`, prefer **InvSpec**, **CalibFlow / TR-CalibFlow**, or **PythaFold**.

</details>

<a id="example-5-wudi"></a>
<a id="example-4-wudi-data-free"></a>
#### Example 5 · WUDI *(Data-Free · Zero-Calibration Baseline)*

- **Best for**: Instant zero-data merging when no calibration set is available, or as a fast interference-optimization baseline (one config switches all 13 data-free baselines: `optmerge`, `ties`, `dare`, `ta`, etc.).
- **Calibration & Scope**: **None (0 calibration files)**, `with-vision` (switch to `without-vision` to lock Base vision for text-only pools).

<details>
<summary><strong>💻 View CLI Command — WUDI (Data-Free)</strong></summary>

```bash
python scripts/merge.py \
  --baseline wudi \
  --parameter-scope with-vision \
  --base /abs/path/to/Base-Model \
  --expert ocr=/abs/path/to/expert-ocr \
  --expert math=/abs/path/to/expert-math \
  --gpus 0,1,2,3 \
  --output /abs/path/to/outputs/wudi/model
```

> Merges full vision + language parameters (`with-vision`). For language-only pools, pass `--parameter-scope without-vision`; swap `--baseline optmerge` for OptMerge (also data-free).

</details>

<a id="example-6-cads-flow"></a>
<a id="example-1-cads-flow-10-in-1-general-merge"></a>
#### Example 6 · CADS-Flow *(Lightweight 1-Pass Specialist-Only · 10-Expert Loop)*

- **Best for**: Fast single-pass specialist-only spectral merging when you want to merge `K = 10+` experts in a bash loop without a separate general-anchor file.
- **Calibration & Scope**: `16–256` answer-free prompts/expert (default `256`; `192` for `General-10in1`), `with-vision` + `exclude_text_only`.

<details>
<summary><strong>💻 View CLI Command — CADS-Flow (10-Expert Loop)</strong></summary>

```bash
# Bash: replace these role labels with your expert roles (any K >= 2).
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
  --base /abs/path/to/Base-Model \
  "${args[@]}" \
  --gpus 0,1,2,3,4,5,6,7 \
  --output /abs/path/to/outputs/cads-flow/model
```

</details>

<a id="citation"></a>
## 📝 Citation

If you use CalibFlow, Uni-merge, or the MergeBench-VL expert suite, please cite the corresponding entry below:

```bibtex
@article{hong2026calibflow,
  title   = {{CalibFlow}: Self-Calibrated Spectral Flow for Training-Free Model Merging},
  author  = {Yan Hong and Ziheng Peng and Yujie Zhou and Zhihao Chen and Jun Lan and Huijia Zhu and Weiqiang Wang and Jianfu Zhang},
  journal = {arXiv preprint arXiv:2612.38977},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.38977}
}
```

```bibtex
@misc{unimerge2026,
  title = {{Uni-merge}: Unified Training-Free Model Merging Toolkit for {LLMs} and {MLLMs}},
  year  = {2026},
  url   = {https://github.com/inclusionAI/Uni-merge}
}
```

```bibtex
@misc{mergebenchvl2026,
  title = {{MergeBench-VL}: Standardized Expert Suite for {MLLM} Merging Research},
  year  = {2026},
  url   = {https://huggingface.co/inclusionAI/MergeBench-VL}
}
```

```bibtex
@article{peng2026modulefit,
  title   = {{ModuleFit}: Preserving Module Composition in Model Merge},
  author  = {Ziheng Peng and Yan Hong and Jun Lan and Huijia Zhu and Weiqiang Wang and Xiting Wang},
  journal = {arXiv preprint arXiv:2612.44671},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.44671}
}
```

## 🙏 Acknowledgements

Uni-merge builds on the model merging literature and the open-source PyTorch, Hugging Face Transformers, Safetensors, Qwen, and Gemma ecosystems. We warmly thank the authors of the merging methods and community specialist checkpoints integrated here — including **[WePM: Hierarchical Conflict Reconciliation for Unified MLLMs](https://arxiv.org/abs/2611.27365)** (WePocketModel, WeChat AI, Tencent), which serves as a multimodal specialist in our 2B and 4B General-10in1 and DomainMix-16in1 suites. Original method references and implementation provenance are recorded in the backend `UPSTREAM.json` files.

<a id="contact"></a>
## 📬 Contact

For questions, research collaboration, or new model/benchmark requests, please open a [GitHub Issue](https://github.com/inclusionAI/Uni-merge/issues) or contact **Jun Lan** ([yelan.lj@antgroup.com](mailto:yelan.lj@antgroup.com)) and **Yan Hong** ([yanhong.sjtu@gmail.com](mailto:yanhong.sjtu@gmail.com)).

## 📄 License

The Uni-merge toolkit is released under the [Apache License 2.0](LICENSE). See [LEGAL.md](LEGAL.md) for the accompanying legal notice.
