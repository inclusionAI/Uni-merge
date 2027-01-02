<div align="center">

<a href="https://www.inclusion-ai.org/Uni-merge/">
  <img src="https://raw.githubusercontent.com/inclusionAI/Uni-merge/refs/assets/live/unimerge-banner-zh.svg" alt="Uni-merge: 站在巨人肩膀上，零重训持续进化" width="100%">
</a>

<br>

<h1>
  <img src="docs/assets/unimerge-logo.png" alt="Uni-merge Logo" width="44" align="absmiddle">&nbsp;&nbsp;Uni-merge
</h1>

<p>
  <strong>站在开源巨人的肩膀上 — 面向 LLM 与 MLLM 的统一免训练模型融合工具包与开源模型</strong>
</p>

<p>
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>🌐 简体中文</strong>
</p>

<p>
  <a href="https://www.inclusion-ai.org/Uni-merge/"><img src="https://img.shields.io/badge/Project%20Page-Live%20Hub-1E4D9B?style=flat-square&logo=googlechrome&logoColor=white" alt="项目主页"></a>
  <a href="https://huggingface.co/collections/inclusionAI/uni-merge"><img src="https://img.shields.io/badge/HuggingFace-Models%20%26%20Bench-fbbf24?style=flat-square&logo=huggingface&logoColor=111827" alt="HuggingFace 模型合集"></a>
  <a href="#research-benchmark"><img src="https://img.shields.io/badge/Papers-arXiv-b91c1c?style=flat-square&logo=arxiv&logoColor=white" alt="论文列表"></a>
  <a href="#contact"><img src="https://img.shields.io/badge/Contact-Team-0d9488?style=flat-square&logo=gmail&logoColor=white" alt="联系作者"></a>
</p>

<p>
  <a href="#news"><strong>🔥 动态</strong></a> ·
  <a href="#models"><strong>📦 开源模型</strong></a> ·
  <a href="#methods"><strong>🧰 工具箱</strong></a> ·
  <a href="#research-benchmark"><strong>📚 论文与基准</strong></a> ·
  <a href="#quick-start"><strong>⚡ 快速开始</strong></a> ·
  <a href="#contact"><strong>📬 联系作者</strong></a>
</p>

</div>

---

**站在开源巨人的肩膀上**，**Uni-merge** 是一套开源免训练模型融合工具箱，将社区最强的通用与垂直领域 **LLM 与 MLLM** 专家无缝融合为更强的单一可部署模型——**零重训、零推理开销、持续进化**。

<a id="news"></a>
## 🔥 发布动态

**📦 融合模型**
<!-- releases:news-models:start -->
- `[2027-01-02]` **Qwen3.5-0.8B 超大规模 24 合一 & 32 合一**（BF16 + 全三档 `imatrix GGUF`，InvSpec + L23 ModuleFit）：All-36 **`+8.89` / `+8.75`**（较 16 合一再涨 `+2.65` / `+2.51`）· GSM8K **`+65.4`** · MATH-500 **`+41.8`** · GPQA **`+26.8`** · olmOCR **`45.4 / 46.1`** — [24/32 合一 ↓](#domain-mix-24-32in1)
- `[2027-01-01]` **Qwen3.8-27B 通用十合一**（5 LLM + 5 MLLM，BF16 + 全三档 `imatrix GGUF`）：**23/24 项涨分**，All-24 **`+4.81`** · GPQA **`+24.2`** · AIME-26 **`+16.7`** · LiveCode **`+14.2`** — [Qwen3.8-27B ↓](#qwen38-27b-10in1)
- `[2026-12-30]` **Embodied-9in1（Qwen3.5-9B）** 具身与空间感知旗舰（8 全参 + 1 LoRA，BF16 + `GGUF`）：**18/18 全涨**，All-18 **`+6.03`** · 具身 6 榜 **`+11.35`** · RefSpatial **`+19.1`** · MMSI **`+17.2`** — [具身 9 合 1 ↓](#embodied-9in1)
- `[2026-12-28]` **全尺寸官方 `imatrix GGUF`** 上线：覆盖全部已发布模型（`Q8_0` / `Q6_K` / `Q4_K_M` + 无损视觉投影 `mmproj`）— [HF 模型合集 ↗](https://huggingface.co/collections/inclusionAI/uni-merge)
- `[2026-12-27]` **Qwen4-35B-A3B MoE 十合一**（3 全参 + 7 LoRA）：All-19 **`+2.51`** · SecEval **`+17.4`** · C-Eval **`+16.3`** — [Qwen4 MoE ↓](#qwen4-moe-10in1)
- `[2026-12-23]` **Domain-Mix 十六合一（0.8B–9B）** 通用 + 垂类旗舰：9B MATH-500 **`+29.8`** · EmbSpatial **`+11.2`** — [Domain-Mix 16 ↓](#domain-mix-16in1)
- `[2026-12-22]` **General-10in1（0.8B–9B）** 深度推理旗舰：9B MATH-500 **`+36.2`** · LiveCode **`+21.7`** — [General-10in1 ↓](#general-10in1)
<!-- releases:news-models:end -->

**🔬 自研算法**
- `[2026-12-30]` **`InvSpec` 与 `PythaFold`** 并入主线：四重不变单 Cholesky RDR-8 频谱求解器 + 零 Gram 块级可折叠非线性传输 — [工具箱 ↓](#methods)
- `[2026-12-29]` **`ModuleFit`** 论文发布：FP64 四级分层激活拟合，攻克 **2B & 0.8B** 高冲突小模型融合 — [arXiv:2612.44671 ↗](https://arxiv.org/abs/2612.44671)
- `[2026-12-24]` **`CalibFlow`**（含 **`CADS-Flow`** 与 **`TR-CalibFlow-MoE`**）论文发布：通用锚点（`λ_gen`）、两轮平滑 IRLS 与 3D 稀疏 MoE 切片融合 — [arXiv:2612.38977 ↗](https://arxiv.org/abs/2612.38977)

**🧰 工具箱**
- `[2026-12-31]` **`融合前专家排雷与算法自动路由 Skill`**（`SKILL.md` + 3 个 CLI）：6 道 Fail-Closed 闸门（LoRA 靶点审计、ΔW 范数、Base 官方模板防格式漂移体检与自动算法路由）— [排雷技能 ↗](skills/expert-premerge-audit/SKILL.md)
- `[2026-12-30]` 扩展至 **`19 种融合算法`**（13 种社区经典 + 6 种自研），原生适配 **`Gemma-4` 混合 RoPE** 与 **`6 大 MoE 家族`** — [MoE 适配 ↓](#moe-support)
- `[2026-12-27]` 全参 + 3D MoE LoRA 零拷贝混合加载，搭配 **`60×+ SparseDelta`** 无损低显存流式加载 — [快速开始 ↓](#quick-start)
- `[2026-12-23]` **`Auto-Merge Agent`**（`SKILL.md`）与 **9 大领域**严格无答案校准构建器，自动完成协议审计 — [Agent 技能 ↗](skills/unimerge-auto-merge/SKILL.md)

**🧪 融合基准**
- `[2026-12-29]` **MergeBench-VL 验证集更新**：按模型分组提供 `1k / 3k / 256` 校准与验证集，共享 **`34,269 张图像`** — [验证数据 ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/validation_dataset/README.md)
- `[2026-12-23]` **MergeBench-VL（双家族 12 专家 · 6 大多模态领域）**：Qwen3.5-9B `69.22 → 81.48`（**`+12.26`**），Gemma-4-12B-IT `55.10 → 68.81`（**`+13.71`**），**25 项可复现基线** — [HF 仓库 ↗](https://huggingface.co/inclusionAI/MergeBench-VL)

<a id="models"></a>
## 📦 已发布模型

<!-- releases:models-tip:start -->
> [!TIP]
> **如何挑选 13 款已发布模型？** 追求大模型旗舰通用+推理选 **[Qwen3.8-27B 十合一](#qwen38-27b-10in1)**；专注端侧超大规模多专家（24/32 合一）选 **[Domain-Mix 24/32-in-1 (0.8B)](#domain-mix-24-32in1)**；专注机器人与 3D 具身空间感知选 **[Embodied-9in1](#embodied-9in1)**；需要稀疏 MoE 架构选 **[Qwen4-MoE 10-in-1](#qwen4-moe-10in1)**；轻量级 0.8B–9B 端侧覆盖通用 + 垂类选 **[Domain-Mix 16-in-1](#domain-mix-16in1)**，纯净通用推理选 **[General-10in1](#general-10in1)**。
> 下表与[项目主页](https://www.inclusion-ai.org/Uni-merge/#models)保持一致：按类别展示相对官方基座的**平均涨点（`+Δ`）**与代表 Benchmark 跃迁；完整按类别逐项涨分明细（`类别 | Benchmark | Base | UniMerge | Δ`）详见各 [HuggingFace 模型卡](https://huggingface.co/collections/inclusionAI/uni-merge) 与项目主页交互浏览器。
<!-- releases:models-tip:end -->

<!-- releases:models-featured:start -->
<a id="domain-mix-24-32in1"></a>
### 🚀 UniMerge Qwen3.5-0.8B 超大规模 24 合一 & 32 合一系列（端侧多专家旗舰 · Apache-2.0）

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">模型</th>
      <th rowspan="2" align="center">平均涨点<br><sub>（vs Base）</sub></th>
      <th align="center">通用 Benchmark</th>
      <th colspan="3" align="center">专家 Benchmark</th>
    </tr>
    <tr>
      <th align="center">Common-8 通用</th>
      <th align="center">数学与 16K 深度推理</th>
      <th align="center">智能体、GUI 与决策</th>
      <th align="center">多语种文档与 OCR</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-32in1"><strong>UniMerge 0.8B（32 合一）</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-32in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-0.8B · 32 专家（14 LLM + 18 MLLM）· InvSpec + L23 ModuleFit<br>较 16 合一 <strong>+2.51</strong> · 官方三档 <code>imatrix GGUF</code>（Q8_0 / Q6_K / Q4_K_M + mmproj-BF16）</sub></td>
      <td align="center"><strong>+8.8</strong><br><sub>24/36 项涨分（All-36 46.76）</sub></td>
      <td align="center"><strong>+14.9</strong><br><sub>ARC-C +27.7, MMMU +17.0, MMBench +15.0, BBH +9.3</sub></td>
      <td align="center"><strong>+37.7</strong><br><sub>GSM8K +62.6, MATH-500 +41.8, GPQA +26.8, LiveCode +6.3</sub></td>
      <td align="center"><strong>+8.9</strong><br><sub>Jev +14.4, When2Call +13.0, ScreenSpot-v2 +6.2, OR-Bench +13.4</sub></td>
      <td align="center"><strong>+6.7</strong><br><sub>ThaiOCR +10.8, JDocQA +5.7, olmOCR +3.7</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-24in1"><strong>UniMerge 0.8B（24 合一）</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-24in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-0.8B · 24 专家（10 LLM + 14 MLLM）· InvSpec + L23 ModuleFit<br>较 16 合一 <strong>+2.65</strong> · Common-8 <strong>55.80</strong>（全场第 1）· 官方三档 <code>imatrix GGUF</code></sub></td>
      <td align="center"><strong>+8.9</strong><br><sub>26/36 项涨分（All-36 46.90）</sub></td>
      <td align="center"><strong>+13.0</strong><br><sub>ARC-C +27.8, MMMU +16.1, MMBench +16.0, BBH +10.1, IFEval +3.1</sub></td>
      <td align="center"><strong>+36.8</strong><br><sub>GSM8K +65.4, MMLU +51.4, MATH-500 +41.8, GPQA +18.7</sub></td>
      <td align="center"><strong>+9.6</strong><br><sub>OR-Bench +16.9, When2Call +16.5, Jev +14.2, ScreenSpot-Pro +4.8, BFCL +3.1</sub></td>
      <td align="center"><strong>+5.5</strong><br><sub>ThaiOCR +9.9, JDocQA +3.6, olmOCR +3.1</sub></td>
    </tr>
  </tbody>
</table>

<a id="qwen38-27b-10in1"></a>
### 🏆 UniMerge Qwen3.8-27B 10-in-1 系列（27B 稠密旗舰 · 5 LLM + 5 MLLM · Apache-2.0）

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">模型</th>
      <th rowspan="2" align="center">平均涨点<br><sub>（vs Base）</sub></th>
      <th align="center">通用 Benchmark</th>
      <th colspan="3" align="center">专家 Benchmark</th>
    </tr>
    <tr>
      <th align="center">General-7（7/7 全涨）</th>
      <th align="center">推理与代码</th>
      <th align="center">智能体与工具</th>
      <th align="center">多模态空间与 OCR</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.8-27B-General-10in1"><strong>UniMerge Qwen3.8-27B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.8-27B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.8-27B · 5 LLM + 5 MLLM · TR-CalibFlow<br>通用保持率 <strong>105.15%</strong> · 官方三档 <code>imatrix GGUF</code>（Q8_0 / Q6_K / Q4_K_M + mmproj-BF16）</sub></td>
      <td align="center"><strong>+5.0</strong><br><sub>23/24 项涨分（All-24 +4.8）</sub></td>
      <td align="center"><strong>+4.0</strong><br><sub>Hallusion +7.5, MMStar +6.0, MMMU +4.2, MMLU-Pro +3.8</sub></td>
      <td align="center"><strong>+18.4</strong><br><sub>GPQA 48.0→72.2, AIME-26 +16.7, LiveCode +14.2</sub></td>
      <td align="center"><strong>+2.8</strong><br><sub>Terminal-Bench +9.5, BFCL-MT +3.5, MATH-500 +2.4</sub></td>
      <td align="center"><strong>+2.2</strong><br><sub>EmbSpatial 72.7→79.3, olmOCR +4.1, DocVQA +0.9</sub></td>
    </tr>
  </tbody>
</table>

<a id="embodied-9in1"></a>
### 🤖 UniMerge Embodied-9in1 系列（具身与空间感知旗舰 · 8 全参 + 1 LoRA · Apache-2.0）

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">模型</th>
      <th rowspan="2" align="center">平均涨点<br><sub>（vs Base）</sub></th>
      <th align="center">通用 Benchmark</th>
      <th colspan="3" align="center">专家 Benchmark</th>
    </tr>
    <tr>
      <th align="center">General-7（7/7 全涨）</th>
      <th align="center">具身 6 榜（空间与 3D）</th>
      <th align="center">细粒度视觉 5 榜（GUI 与高分）</th>
      <th align="center">抗捷径视觉净增益 MM-Gain</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1"><strong>UniMerge 具身 9B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-9B · 4 具身核心 + 5 视觉感知 · CalibFlow（λ<sub>gen</sub>=1.0）<br>通用保持率 <strong>102.87%</strong> · 官方 <code>imatrix GGUF</code>（Q8_0 / Q4_K_M + mmproj-F16）</sub></td>
      <td align="center"><strong>+6.0</strong><br><sub>18/18 全涨（All-18 +6.03）</sub></td>
      <td align="center"><strong>+2.1</strong><br><sub>MMMU +3.0, IFEval +2.6, MMStar +2.5</sub></td>
      <td align="center"><strong>+11.4</strong><br><sub>RefSpatial 47.3→66.4, MMSI +17.2, RoboSpatial +12.2, EmbSpatial +10.8</sub></td>
      <td align="center"><strong>+5.1</strong><br><sub>ScreenSpot-Pro 41.4→49.7, HR-4K +6.5, ZoomBench +4.4</sub></td>
      <td align="center"><strong>+5.3 ~ +16.0</strong><br><sub>MMSI +16.0, CV-Bench +5.7, BLINK +5.3</sub></td>
    </tr>
  </tbody>
</table>

<a id="qwen4-moe-10in1"></a>
### ⚡ UniMerge Qwen4-MoE 10-in-1 系列（稀疏 MoE 混合旗舰 · 3 全参 + 7 LoRA · Apache-2.0）

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">模型</th>
      <th rowspan="2" align="center">平均涨点<br><sub>（vs Base）</sub></th>
      <th align="center">通用 Benchmark</th>
      <th colspan="3" align="center">专家 Benchmark</th>
    </tr>
    <tr>
      <th align="center">General-9（6 项涨分）</th>
      <th align="center">LLM 专家</th>
      <th align="center">MLLM 专家</th>
      <th align="center">深度思考推理</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen4-35B-A3B-General-10in1"><strong>UniMerge Qwen4-35B-A3B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen4-35B-A3B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen4-35B-A3B · 3 全参 + 7 LoRA · Base-Anchored CalibFlow<br>通用保持率 <strong>103.59%</strong> · 严格吸收率 <strong>99.09%</strong>（10/10 实测；涨分项 <strong>101.95%</strong>）</sub></td>
      <td align="center"><strong>+4.7</strong><br><sub>14 项涨分（All-19 +2.5）</sub></td>
      <td align="center"><strong>+4.0</strong><br><sub>C-Eval 59.8→76.1, IFEval +5.4, MMMU +1.0</sub></td>
      <td align="center"><strong>+6.9</strong><br><sub>SecEval 60.6→78.0, CTI-MCQ +11.4, HE+ +3.1, BFCL +2.0</sub></td>
      <td align="center"><strong>+1.6</strong><br><sub>TVGBench-Halo 34.6→36.2</sub></td>
      <td align="center"><strong>+3.1</strong><br><sub>MATH-500 79.6→83.0, LiveCode +2.9</sub></td>
    </tr>
  </tbody>
</table>
<!-- releases:models-featured:end -->

<a id="domain-mix-16in1"></a>
### 🚀 UniMerge Domain-Mix 16-in-1 系列（旗舰 · 通用 + 垂类）

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">模型</th>
      <th rowspan="2" align="center">平均涨点<br><sub>（vs Base）</sub></th>
      <th align="center">通用 Benchmark</th>
      <th colspan="5" align="center">专家 Benchmark</th>
    </tr>
    <tr>
      <th align="center">Common-8</th>
      <th align="center">LLM 通用专家</th>
      <th align="center">LLM 垂类专家</th>
      <th align="center">MLLM 通用专家</th>
      <th align="center">MLLM 垂类专家</th>
      <th align="center">16K 深度思考</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-DomainMix-16in1"><strong>UniMerge 9B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-DomainMix-16in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-9B</sub></td>
      <td align="center"><strong>+7.5</strong><br><sub>19 项涨分</sub></td>
      <td align="center"><strong>+1.6</strong><br><sub>MMStar +3.0</sub></td>
      <td align="center"><strong>+21.5</strong><br><sub>GSM8K 69.8→95.4</sub></td>
      <td align="center"><strong>+4.9</strong><br><sub>AfriMMLU +8.2</sub></td>
      <td align="center"><strong>+5.2</strong><br><sub>ScreenSpot +5.1, HR-4K +6.0</sub></td>
      <td align="center"><strong>+4.8</strong><br><sub>EmbSpatial 70.4→81.6</sub></td>
      <td align="center"><strong>+20.6</strong><br><sub>MATH-500 51.2→81.0</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-4B-DomainMix-16in1"><strong>UniMerge 4B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-4B-DomainMix-16in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-4B</sub></td>
      <td align="center"><strong>+8.0</strong><br><sub>22 项涨分</sub></td>
      <td align="center"><strong>+6.9</strong><br><sub>MMMU 40.4→56.3</sub></td>
      <td align="center"><strong>+18.1</strong><br><sub>MMLU 57.0→83.0</sub></td>
      <td align="center"><strong>+3.5</strong><br><sub>AfriMMLU +5.2, BLUEX +5.0</sub></td>
      <td align="center"><strong>+3.0</strong><br><sub>ZoomBench +4.4, OCR +3.4</sub></td>
      <td align="center"><strong>+6.5</strong><br><sub>EmbSpatial +11.0, EcomQA +6.9</sub></td>
      <td align="center"><strong>+15.7</strong><br><sub>MATH-500 50.4→79.0</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-2B-DomainMix-16in1"><strong>UniMerge 2B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-2B-DomainMix-16in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-2B</sub></td>
      <td align="center"><strong>+11.1</strong><br><sub>21 项涨分</sub></td>
      <td align="center"><strong>+3.2</strong><br><sub>MMMU 36.0→43.4</sub></td>
      <td align="center"><strong>+46.1</strong><br><sub>GSM8K 20.7→81.0</sub></td>
      <td align="center"><strong>+3.7</strong><br><sub>MedMCQA +3.7</sub></td>
      <td align="center"><strong>+4.7</strong><br><sub>ThaiOCR +14.1</sub></td>
      <td align="center"><strong>+5.2</strong><br><sub>VQA-RAD +6.6, PathVQA +6.5</sub></td>
      <td align="center"><strong>+24.8</strong><br><sub>MATH-500 12.0→57.8</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1"><strong>UniMerge 0.8B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-0.8B</sub></td>
      <td align="center"><strong>+12.1</strong><br><sub>20 项涨分</sub></td>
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
### ✨ UniMerge General-10in1 系列（推荐 · 纯净通用）

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">模型</th>
      <th rowspan="2" align="center">平均涨点<br><sub>（vs Base）</sub></th>
      <th align="center">通用 Benchmark</th>
      <th colspan="3" align="center">专家 Benchmark</th>
    </tr>
    <tr>
      <th align="center">Common-8</th>
      <th align="center">LLM 通用专家</th>
      <th align="center">MLLM 通用专家</th>
      <th align="center">16K 深度思考</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-General-10in1"><strong>UniMerge 9B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-9B</sub></td>
      <td align="center"><strong>+8.4</strong><br><sub>18 项涨分</sub></td>
      <td align="center"><strong>+1.3</strong><br><sub>MMStar 67.5→70.8</sub></td>
      <td align="center"><strong>+22.8</strong><br><sub>GSM8K 69.8→96.1, MMLU +19.3</sub></td>
      <td align="center"><strong>+4.2</strong><br><sub>HR-4K +6.9, ScreenSpot +3.9</sub></td>
      <td align="center"><strong>+23.7</strong><br><sub>MATH-500 51.2→87.4, LiveCode +21.7</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-4B-General-10in1"><strong>UniMerge 4B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-4B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-4B</sub></td>
      <td align="center"><strong>+10.4</strong><br><sub>16 项涨分</sub></td>
      <td align="center"><strong>+8.5</strong><br><sub>MMMU 40.4→60.7, BBH +18.5</sub></td>
      <td align="center"><strong>+19.0</strong><br><sub>MMLU 57.0→80.4, GSM8K +18.9</sub></td>
      <td align="center"><strong>+3.6</strong><br><sub>ZoomBench +6.4, OCR +4.4</sub></td>
      <td align="center"><strong>+17.9</strong><br><sub>MATH-500 50.4→80.4</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-2B-General-10in1"><strong>UniMerge 2B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-2B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-2B</sub></td>
      <td align="center"><strong>+18.7</strong><br><sub>14 项涨分</sub></td>
      <td align="center"><strong>+4.5</strong><br><sub>MMMU 36.0→48.6</sub></td>
      <td align="center"><strong>+47.7</strong><br><sub>GSM8K 20.7→79.8, MMLU +36.4</sub></td>
      <td align="center"><strong>+12.5</strong><br><sub>ThaiOCR +21.4, TurkishOCR +14.0</sub></td>
      <td align="center"><strong>+34.0</strong><br><sub>MATH-500 12.0→65.8, GPQA +34.3</sub></td>
    </tr>
    <tr>
      <td align="left"><a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-General-10in1"><strong>UniMerge 0.8B</strong></a> · <a href="https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-General-10in1/tree/main/gguf">GGUF</a><br><sub>Qwen3.5-0.8B</sub></td>
      <td align="center"><strong>+16.1</strong><br><sub>14 项涨分</sub></td>
      <td align="center"><strong>+16.0</strong><br><sub>ARC-C 43.4→72.3, MMBench +18.8</sub></td>
      <td align="center"><strong>+39.9</strong><br><sub>GSM8K 0.0→46.1, MMLU +33.6</sub></td>
      <td align="center"><strong>+7.9</strong><br><sub>Jev-Decisions 35.0→60.0, HR-4K +3.6</sub></td>
      <td align="center"><strong>+11.1</strong><br><sub>GPQA 0.0→20.2, MATH-500 +12.0</sub></td>
    </tr>
  </tbody>
</table>

> 完整分类别逐项涨分明细（`类别 | Benchmark | Base | UniMerge | 较基座涨点`）、参与专家名单与融合算法（Domain-Mix：`9B` CalibFlow / `4B` CADS-Flow / `2B & 0.8B` ModuleFit；General-10in1：`9B/4B/2B` CADS-Flow / `0.8B` CalibFlow `λ_gen=1.0`）详见 [项目主页](https://www.inclusion-ai.org/Uni-merge/#models) 与各 [HuggingFace 模型卡](https://huggingface.co/collections/inclusionAI/uni-merge)。注：在统一默认思考模式协议下，`Qwen3.5-0.8B` 基座易陷入思考死循环未闭合 `</think>`，融合后恢复正常思考闭合。

<a id="capabilities"></a>
<a id="merge-toolkit"></a>
<a id="methods"></a>
## 🧰 Merge Toolkit

- **19 种融合方法** — 通过统一命令行调用 PMB、SMB 和 EMPP 三个后端的 InvSpec（RDR-8）、PythaFold（0-GB Gram）、CalibFlow（覆盖稠密与稀疏 MoE）、CADS-Flow、ModuleFit 等 19 种方法。
- **稠密与稀疏 MoE 的 LLM / MLLM 联合融合** — 同时支持稠密模型（`Qwen3.5`、`Gemma-4` 等）与 **6 大 Qwen 稀疏 MoE 家族**，自动隔离纯文本专家对视觉层的影响（详见 [MoE 架构适配](#moe-support)）。
- **零拷贝混合输入** — 无缝混用全参 BF16 权重、PEFT / 3D MoE LoRA 适配器与无损流式 SparseDelta，无需将展开后的中间权重落盘。
- **Auto-Merge Agent** — 自动查找专家、核查许可证、准备无答案校准数据（CADS-Flow / CalibFlow / InvSpec 每位专家 16–256 条，0-Gram PythaFold 默认 24 条）并生成融合计划。

### 支持的 19 种融合方法

校准样本数为单个专家的推荐区间/默认预算，可通过 `--samples-per-expert` 灵活调整（参与融合的专家数量不设上限，任意 `K ≥ 2` 个兼容专家均可合并）；`—` 表示无需校准数据的 Data-Free 方法。CalibFlow、InvSpec 与 PythaFold 的通用锚点样本数与各专家样本数相互独立。

| 后端 | 算法名（`--baseline`） | 别名 | 单专家样本数 | 说明 |
| :--- | :--- | :--- | ---: | :--- |
| PMB | `mean` | — | — | 等权重参数平均。 |
| PMB | `ta` | `task-arithmetic` | — | 基于专家相对基座增量的 Task Arithmetic。 |
| PMB | `ta-svc` | `svc` | — | Task Arithmetic 结合奇异值校准（SVC）。 |
| PMB | `mean-svc` | — | — | 参数平均结合奇异值校准（SVC）。 |
| PMB | `ta-csp` | `csp` | — | Task Arithmetic 结合冲突子空间投影（CSP）。 |
| PMB | `mean-csp` | — | — | 参数平均结合冲突子空间投影（CSP）。 |
| PMB | `optmerge` | — | — | 基于紧致 SVD 的矩阵级任务向量优化。 |
| PMB | `poe-ebm` | `poe` | — | 基于能量的专家乘积融合（PoE-EBM）。 |
| PMB | `wudi` | — | — | 免校准数据的矩阵级任务干扰消除方法。 |
| SMB | `regmean` | — | 256 | 基于激活 Gram 矩阵的闭式线性回归融合。 |
| SMB | `esm` | — | 32 | 基于激活位移的本质子空间融合（ESM）。 |
| SMB | `regmean-plusplus` | `regmean++` | 256 | 使用已融合前缀的逐块顺序回归（RegMean++）。 |
| SMB | **`modulefit`** | `module-fit` | 256 | 两类均衡（`image : non-image`）+ 专家期望能量归一化的线性层、注意力、FFN 与整块分层拟合（支持 `--use-response`）。 [论文](#research-benchmark) |
| SMB | **`cads-flow`** | `cads`, `cads-step1` | 16–256（默认 256） | 单轮冲突感知双子空间谱流（仅需专家校准数据）。 [论文](#research-benchmark) |
| SMB | **`cads-flow-irls`** | `cads-irls` | 16–256（默认 256） | 带功能残差重加权的两轮谱流变体。 |
| SMB | **`calibflow`** | `cads-flow-v2` | 16–256（默认 256） | 通用锚点正则化（`λ_gen`）+ 冻结基座载体 + 两轮平滑 `smooth_tanh` IRLS。 [论文](#research-benchmark) |
| SMB | **`invspec`** | `inv-spec`, `calibflow-v2`, `calibflow-inv` | 16–256（默认 256） | 四重不变单 Cholesky `RDR-8` 有理谱流 + FP64 二次杠杆投影 + 0-FLOP `CoNorm`（较 `eigh` 提速 `23–35×`，克隆/噪声零漂移）。 |
| SMB | **`pythafold`** | `pytha-fold`, `foldmerge`, `fold-merge`, `pd-fbt` | 16–48（默认 24） | **0-GB Gram** 抗污染子空间可折叠毕达哥拉斯逐块非线性传输（`L_PD+` + 自动 `κ_PD`），原生解锁 MoE Top-K 路由器 × 3D 专家联合共适应，零推理开销折回原生 BF16。 |
| EMPP | `expert-merging-plus` | `empp`, `em++`, `expert-merging++` | 10 | 两阶段教师-学生隐状态与输出对齐融合。 |

**CalibFlow** 在 CADS-Flow 两轮谱流的基础上引入零目标通用锚点 Gram 正则项。**InvSpec** 进一步引入 Marchenko–Pastur 噪声门控、克隆去重、死区对数尺度均衡、FP64 二次杠杆投影、单 Cholesky `RDR-8` 求解（较 `eigh` 提速 `23–35×`）与 0-FLOP 锚定 `CoNorm` 1D 归一化层合并。**PythaFold** 彻底消除百 GB 级 FP32 Gram 缓存（`0 GB` Gram），在洁净专家子空间内执行逐块可折叠非线性函数传输，并原生解锁 MoE Top-K 路由器与 3D 专家的联合优化，完成后代数无损折回原生 BF16 权重。

#### 前沿求解器选型：`InvSpec`、`PythaFold`、`CalibFlow / TR-CalibFlow` 与 `ModuleFit`

| 规模与场景 | 推荐算法 | 核心参数 | 选型依据 |
| :--- | :--- | :--- | :--- |
| **9B–12B+ 稠密 / 混合多模态** | **`InvSpec`** | `--baseline invspec --lambda-gen 1.0 --general-data ...` | 25 榜 Qwen3.5-9B（`98.10%`）与 Gemma-4-12B-IT（`98.93%`）帕累托第 1，提速 `23–35×`，对抗污染中位权重漂移仅 `0.0002%`。 |
| **256E+ 稀疏 MoE / 零 Gram 存储预算** | **`PythaFold`** | `--baseline pythafold --parameter-scope qwen4-moe --general-data ... --general-samples 72` | **`0 GB` Gram**（省 `>360 GB`），原生解锁 `40/40` 层 Top-8 路由（35B MoE 8 榜均值超冻结路由 `CalibFlow` `+3.27`），跨范式 4B 13 榜总第 1（`67.44%`）。 |
| **0.8B–2B 稠密高密度池（`K ≥ 12`）** | **`ModuleFit`** | `--baseline modulefit [--use-response]` | 两类均衡 + 专家期望能量归一化的线性 → 注意力 → FFN → 整块分层拟合，彻底避免小模型高密度坍塌（`K=16`）。 |
| **27B–31B 异构社区稠密池** | **`TR-CalibFlow`** | `--baseline calibflow --calibflow-init-mode zero --calibflow-trust-cap 0.35 --lambda-gen 1.0` | 驯服社区异构专家间高达 `185×` 的更新能量跨度，兼顾高吸收与通用稳定性。 |
| **35B–125B+ 稀疏 MoE（Gram 锚定线）** | **`TR-CalibFlow-MoE`** | `--baseline calibflow --calibflow-init-mode zero --calibflow-trust-cap 0.025 --lambda-gen 1.0 --calibflow-moe-lambda-ratio 1.0` | 叠加 3D 未路由切片保护（`α_{k,e}=0`）与 MoE 层同步安全锚点，配合手工信赖域截断稳锁基线。 |

> **6 道融合前专家排雷与算法路由门禁**（完整 CLI 与 10 条选池铁律见 [`skills/expert-premerge-audit/SKILL.md`](skills/expert-premerge-audit/SKILL.md) 与 [`skills/unimerge-auto-merge/SKILL.md`](skills/unimerge-auto-merge/SKILL.md)）：**① 远端血统/协议/Gated/量化/去安全初筛**（`audit_remote_hf.py`）→ **② 全参/LoRA 键位 Diff、视觉无损嫁接与模板比对** → **③ 纯 CPU 流式 `‖ΔW‖/‖W_base‖` 范数、思考/停止 Token 漂移、余弦去重与方案自动路由**（`audit_local_weights.py`）→ **④ Base 官方模板 6 题防格式漂移与安全冒烟体检**（`audit_template_smoke.py`，一票隔离思考后空输出/复读死循环/视觉损坏专家）→ **⑤ 池配平与无答案校准集防泄露校验** → **⑥ `--dry-run` 签发上线**。

<a id="moe-support"></a>
### 🧩 稀疏 MoE 架构适配

Uni-merge 将自研 **CalibFlow** 算法与权重管线原生扩展至 **6 大 Qwen 稀疏 MoE 家族**（207 项单元测试全部通过）：

| MoE 架构（`model_type`） | 开箱预设目录（`--parameter-scope`） | 代表基座模型 |
| :--- | :--- | :--- |
| `qwen4_moe` | [`configs/qwen4-moe/`](configs/qwen4-moe/) | `Qwen/Qwen4-35B-A3B`（256 专家 Top-8 稀疏 MoE + PLE + Vision） |
| `qwen4_exp` | [`configs/qwen4-exp/`](configs/qwen4-exp/) | `Qwen/Qwen3.8-Flash-Next`（125B+ 稀疏 MoE + PLE + Vision） |
| `qwen3_5_moe` | [`configs/qwen35-moe/`](configs/qwen35-moe/) | `Qwen3.5-MoE` 线性注意力 + MoE 混合架构 |
| `qwen3_vl_moe` · `qwen3_moe` · `qwen2_moe` | [`configs/qwen-moe/`](configs/qwen-moe/) | `Qwen3-VL-MoE`、`Qwen3-30B-A3B`、`Qwen2-57B-A14B` |

- **自研 MoE 融合方案（`CalibFlow` / `TR-CalibFlow`）**：针对 3D 融合路由专家张量（`gate_up_proj`、`down_proj`）执行逐专家切片激活校准（未命中切片自动回退 `alpha=0` 避免收缩），配合 Base-Anchored Zero-Init（`--calibflow-init-mode zero`）+ 相对范数信任域（`--calibflow-trust-cap`）驯服异常大范数专家，支持 Active-Only 按层参与（杜绝外科级适配器被 `1/K` 稀释），并默认保护 MoE 路由器（`mlp.gate`）、PLE / N-gram 表、`mtp.*` 与未改动视觉层。
- **零拷贝全参 + PEFT LoRA 混合加载**（[`core/checkpoint_audit/lora.py`](core/checkpoint_audit/lora.py)）：实时数学物化标准 2D LoRA、无前缀纯语言 LoRA、`modules_to_save` 与 3D MoE `ParamWrapper` LoRA，可直接与全参 BF16 权重同池融合。
- **百 B 级无损流式 SparseDelta**（[`scripts/extract_sparse_delta.py`](scripts/extract_sparse_delta.py) · [`core/checkpoint_audit/sparse_delta.py`](core/checkpoint_audit/sparse_delta.py)）：支持对 100B+ MoE 专家无损提取并流式加载稀疏增量（磁盘压缩 `60×+`），无需复制完整全参权重。

<details><summary><strong>🗂️ 代码库目录结构</strong></summary>

```text
Uni-merge/
|-- backends/
|   |-- pmb/                  # 参数空间融合基线与 WUDI
|   |-- smb/                  # 样本依赖融合基线与 RegMean
|   |   |-- smb/              # CADS-Flow、CalibFlow、InvSpec、PythaFold、ModuleFit 等核心求解器
|   |   |-- regmean/          # 分层 RegMean
|   |   `-- tests/
|   `-- empp/                 # Expert Merging++ 与测试
|-- configs/
|   |-- launcher.json         # 默认随机种子与校准预算配置
|   |-- with-vision/          # 19 套全模态参数范围预设
|   |-- without-vision/       # 19 套纯语言参数范围预设
|   |-- gemma4/               # 19 套 Gemma-4-12B-IT（gemma4_unified / gemma4）参数范围预设
|   |-- qwen4-moe/            # Qwen4-35B-A3B 稀疏 MoE 参数范围与专家清单
|   |-- qwen4-exp/            # Qwen3.8-Flash-Next (125B+) 稀疏 MoE 参数范围预设
|   |-- qwen35-moe/           # Qwen3.5-MoE 参数范围预设
|   `-- qwen-moe/             # 通用 Qwen3-MoE / Qwen3-VL-MoE / Qwen2-MoE 预设
|-- core/
|   |-- baseline.py           # 请求规划与后端调度
|   |-- parameter_scope.py    # 声明式参数张量选择器（含 3D MoE 与 Router 保护）
|   |-- resource_probe.py     # GPU/显存与内存预估（适配稠密与 MoE PLE 表）
|   `-- checkpoint_audit/     # Safetensors、虚拟 PEFT LoRA、SparseDelta 与分词器审计
|-- docs/
|   |-- CALIBRATION_DATA.md   # 9 大领域公开校准集与私域数据准备指南
|   `-- index.html            # 中英双语项目主页与开源专家雷达
|-- scripts/
|   |-- prepare_calib.py      # 9 大领域无答案校准集自动构建与校验工具
|   |-- extract_sparse_delta.py # 百 B 级 MoE 无损流式稀疏 Delta 提取脚本
|   |-- auto_merge.py         # 专家发现、协议审计、融合规划与执行器
|   |-- merge.py              # 统一融合命令行入口
|   |-- check_dependencies.py # 仓库结构与运行时依赖自检
|   `-- run_tests.py          # 统一单测入口（207 项测试，含 MoE/LoRA/SparseDelta）
|-- skills/unimerge-auto-merge/SKILL.md  # 通用便携 Agent 技能
|-- tests/                    # 接口、求解器与生态集成测试
|-- README.md                 # 英文说明文档
|-- README_ZH.md              # 中文说明文档
|-- LEGAL.md
`-- LICENSE
```

</details>

<details><summary><strong>🎛️ 自定义参数范围与输出产物说明</strong></summary>

**自定义参数范围**

`configs/with-vision/` 与 `configs/without-vision/` 下包含 38 份按算法独立配置的预设文件。你可以复制任意预设修改，并将自定义 JSON 文件或目录的绝对路径传给 `--parameter-scope`。

以下为一个纯语言 CalibFlow 范围配置示例：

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

`include_regex` 与 `exclude_regex` 控制参与融合的张量集合；`solver_ndim` 指定进入求解器的矩阵维数；`expert_mean_keys` 指定采用等权平均的权重表；`non_solver_policy` 定义其余选中张量的处理方式；`excluded_policy` 保留被排除的基座参数。部分算法还支持 `modulefit_blocks`、`modulefit_stages`、`compact_svd` 等配置项。

可在不加载模型权重的前提下导出张量处理清单进行预览：

```bash
python core/parameter_scope.py \
  --base /abs/path/to/Base-Model \
  --baseline calibflow \
  --parameter-scope without-vision \
  --output /abs/path/to/scope-manifest.json
```

**产出文件说明**

融合成功后会生成标准 Hugging Face 兼容权重目录，包含 `safetensors` 权重文件（必要时附带分片索引 `model.safetensors.index.json`）以及基座的模型、分词器与处理器配置文件，可直接用于下游推理与评测框架加载。

启动器会在 `<output-parent>/records/merge-<baseline>-*/`（或环境变量 `MERGE_RECORDS_ROOT` 指定路径）下留存审计与运行记录，包含请求参数、解析配置、运行日志、校准采样记录、交付回执 `DELIVERY.json` 与完成标记 `COMPLETE.json`。逐块 SMB 求解器还会额外导出 `merge_manifest.json`，记录逐张量融合动作、校准角色参与情况、数值诊断与文件校验和（CalibFlow 同时记录通用锚点、重加权诊断与 Gram 缓存命中信息）。

</details>

<a id="research-benchmark"></a>
## 📚 自研论文与融合基准

### 📄 自研算法论文

- **`[2026-12]` ModuleFit** — *ModuleFit: Preserving Module Composition in Model Merge*（[arXiv:2612.44671](https://arxiv.org/abs/2612.44671) · [PDF](https://arxiv.org/pdf/2612.44671) · `--baseline modulefit`）：对线性层、注意力、FFN 与整块进行分层激活拟合，采用 FP64 求解，并配套开源 MergeBench-VL。
- **`[2026-12]` CalibFlow** *（含 CADS-Flow）* — *CalibFlow: Self-Calibrated Spectral Flow for Training-Free Model Merging*（[arXiv:2612.38977](https://arxiv.org/abs/2612.38977) · [PDF](https://arxiv.org/pdf/2612.38977) · `--baseline calibflow` / `cads-flow`）：结合通用锚点谱流（`λ_gen`）与两轮平滑 tanh IRLS，冻结基座载体，统一支持 LLM 与 MLLM 融合。

*团队后续所有自研模型融合论文都将持续收录于此，相关算法将原生集成至 Uni-merge。*

<a id="mergebench-vl"></a>
### 🧪 MergeBench-VL：面向多模态融合研究的双家族标准专家库与配套验证集

MergeBench-VL 开源了基于 **Qwen3.5-9B** 与 **Gemma-4-12B-IT** 两大基座微调的 **12 个多模态领域专家**（每家族 6 个领域），同步提供**各专家对应的验证/校准数据集**（`validation_dataset/`）以及 **18 项领域评测 + 7 项通用评测**的可复现基线，帮助研究者在完全统一的专家权重与校准数据下公平比较不同融合方法。

| 基座模型 | 6 个领域专家 | 18 项领域评测均分（`基座 → 专家`） | 状态与链接 |
| :--- | :--- | ---: | :--- |
| **Qwen3.5-9B** | Grounding · Chart · VQA · OCR · GUI · Embodied | `69.22 → 81.48`（`+12.26`） | **已发布** · [6 个专家 ↗](https://huggingface.co/inclusionAI/MergeBench-VL/tree/main/experts/Qwen3.5-9B) · [配套验证集 ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/validation_dataset/README.md) · [逐项评测 CSV ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/results/README.md) |
| **Gemma-4-12B-IT** | Grounding · Chart · VQA · OCR · GUI · Embodied | `55.10 → 68.81`（`+13.71`） | **已发布** · [6 个专家 ↗](https://huggingface.co/inclusionAI/MergeBench-VL/tree/main/experts/Gemma-4-12B-IT) · [配套验证集 ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/validation_dataset/README.md) · [逐项评测 CSV ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/results/README.md) |

- **双家族各专家验证/校准数据集**（[`validation_dataset/` ↗](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/validation_dataset/README.md)）：按模型家族独立组织（`validation_dataset/{Qwen3.5-9B,Gemma-4-12B-IT}/`），覆盖 6 大领域、共享 **34,269 张图像**（`image.zip`，约 7.23 GB）——每家族均包含 **`1k/`**（每领域 1,024 条 / 每家族 6,144 条，基座错、专家对样本）、**`3k/`**（每领域 3,000 条 / 每家族 18,000 条，训练池随机校准样本）与 **`expert_responses_256/`**（每领域 256 条 / 每家族 1,536 条，贪心解码专家回复）。
- 请先[导入校准文件](docs/CALIBRATION_DATA.md#import-mergebench-vl)（`python scripts/prepare_calib.py --import-mergebench ...`），将相对图像路径转为绝对路径并移除参考答案。
- **原生支持 Gemma-4-12B-IT（`gemma4_unified` 与 `gemma4`）**：传入 `--parameter-scope gemma4`（详见 [`configs/gemma4/`](configs/gemma4/)）即可直接在 MergeBench-VL 的 Gemma-4 专家上运行全部 19 种基线（覆盖 PMB 与 SMB，含 `invspec`、`pythafold`、`calibflow`、`cads-flow` 与 `modulefit`），自动兼容 tied `lm_head.weight`、混合滑动/全注意力前向回放及音频分支冻结。

从 [HF Hub: inclusionAI/MergeBench-VL](https://huggingface.co/inclusionAI/MergeBench-VL)（Apache-2.0）下载 12 个专家权重与配套验证/校准集，即可直接接入 [Uni-merge 的 19 种融合基线](#methods)，开展公平、可复现的跨架构对比实验。

<a id="quick-start"></a>
## ⚡ 快速开始

> **端到端推荐工作流** *（与[项目主页 ↗](https://www.inclusion-ai.org/Uni-merge/#quickstart) 1:1 对齐）*：
>
> **`0. 环境配置`** → **`1. 专家筛选与路由 Skill`** *（6 道融合前审计与算法路由）* → **`2. 校准数据挖掘与规划 Skill`** *（协议审计 + 无答案验证/校准集构建）* → **`3. 一键合并`** *（`CalibFlow` · `InvSpec` · `PythaFold` · `ModuleFit` · `WUDI` · `CADS-Flow`）*

<a id="installation"></a>
### 0. 环境与安装

- **系统与 Python**：Linux（Ubuntu 20.04/22.04+），**Python 3.10–3.12**（推荐 `3.12`）。
- **PyTorch 与 CUDA**：**PyTorch `>= 2.4`** + **CUDA 12.1 / 12.4**（先按宿主机驱动安装对应 CUDA 版 `torch`，后续安装 `requirements.txt` 时保留已有 `torch`）。
- **核心运行时**：**`transformers==5.5.4`**（见 `requirements.txt`，由 `check_dependencies.py` 强校验）。
- **可选加速与部署**：`flash-linear-attention`（`fla`，跑 `ModuleFit` 推荐）、`vllm>=0.18.0`（Gate 4 冒烟体检与推理服务）；`scripts/prepare_calib.py` 仅需 Python 标准库 + `Pillow`。

<details>
<summary><strong>📦 环境安装与自检命令（点击展开）</strong></summary>

```bash
# 1. 创建干净的 Python 3.12 环境（若复用已有 CUDA PyTorch 环境可跳过）
conda create -n unimerge python=3.12 -y
conda activate unimerge

# 2. 按宿主机 CUDA 版本安装 PyTorch（以 CUDA 12.4 为例）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 3. 克隆 Uni-merge 并安装工具箱依赖（保留已有 CUDA 版 torch）
git clone https://github.com/inclusionAI/Uni-merge.git
cd Uni-merge
pip install -r requirements.txt

# （可选）安装线性注意力加速库（ModuleFit 推荐）与 vLLM 体检/推理服务
# pip install flash-linear-attention
# pip install "vllm>=0.18.0"

# 4. 执行包完整性校验、严格运行时自检与单元测试
python core/baseline.py verify-package
python scripts/check_dependencies.py --strict-runtime
python scripts/run_tests.py
```

`check_dependencies.py` 会校验全部 38 套基线/范围规划、Python 语法与运行时依赖（`--strict-runtime` 强制校验 `transformers==5.5.4` 及运行时模型类可用性；在无 GPU 的本机仅做结构校验时可省略该参数）。可通过 `--report /abs/path/report.json` 指定报告路径，`run_tests.py --require-full` 可执行全量验证。

</details>

<details>
<summary><strong>💻 硬件、显存、存储与常见问题</strong></summary>

- **`WUDI` / `OptMerge`** *（免数据）*：单卡 24 GB 可覆盖 `2B / 4B / 9B`；磁盘预留约 `(K + 2) × 单模型大小`（存放 `K` 个专家、基座与导出权重）。
- **`CADS-Flow` / `CalibFlow` / `InvSpec`** *（谱流求解）*：`2B / 4B` 单卡 24 GB 可跑，`9B+` 推荐单卡 40–80 GB 或多卡并行（`--gpus 0,1,2,3`）；若扫多组 `λ` 或在 `CalibFlow` 与 `InvSpec` 间共享 Gram，建议将 `--cads-gram-cache` 置于本地高速盘（`/tmp`）并在结束后及时清理。
- **`PythaFold`** *（零 Gram 非线性）*：**0 GB** Gram 缓存开销，单卡 40–80 GB 即可逐块流式跑通 `9B / 27B / 35B-A3B`，也支持多卡并行前缀采样，并无损折回标准 BF16 权重。
- **`ModuleFit`** *（分层拟合）*：激活与 FP64 求解显存开销较高，`9B` 推荐多卡 80 GB 级 GPU，并建议安装 `flash-linear-attention` 加速前向。
- **常见避坑提示**：若模型类导入失败，请确认 `transformers==5.5.4`；首次接入新专家池时务必先追加 `--dry-run` 预检权重兼容性、视觉策略与校准集条数再正式上卡。

</details>

<a id="premerge-audit"></a>
### 1. 第一步 · 专家筛选与算法路由 Skill（Pre-Merge Audit）

> 🛡️ **通用 Agent Skill**：[`skills/expert-premerge-audit/SKILL.md`](skills/expert-premerge-audit/SKILL.md) &nbsp;·&nbsp; 📋 **审计标准与实战案例**：[`skills/expert-premerge-audit/references/audit_criteria_and_cases.md`](skills/expert-premerge-audit/references/audit_criteria_and_cases.md)

在下载大权重或上多卡融合前，先运行这套**6 道融合前阻断式体检**：提前拦下错基座 / 量化壳 / 破甲消融 / `gated` 权限坑、挂错视觉层的 LoRA、零增量克隆模型、异常超大 `‖ΔW‖/‖W_base‖` 专家以及**用基座模板思考后直接停写的格式漂移污染专家**，并按架构与范数自动路由最优算法（`InvSpec`、`TR-CalibFlow`、`PythaFold`、`ModuleFit` 或 `WUDI`）。

- **Gate 1–2（零下载远端，0 GPU · 0 GB）**：核验精准同基座血统、Full BF16 / LoRA 键名与视觉嫁接兼容性、协议与 `gated` 权限（`audit_remote_hf.py`）。
- **Gate 2–3（本地 CPU，~60 秒）**：核对分词器 / `chat_template` / EOS 差异、流式计算 `‖ΔW‖_F / ‖W_base‖_F`、视觉塔隔离、特殊 token 漂移、两两余弦冲突度与**自动算法路由**（`audit_local_weights.py`）。
- **Gate 4（GPU 实测，~1 分钟/专家）**：严格加载基座官方 `chat_template` 执行 6 题（+ 可选 `MATH-500`）vLLM 冒烟体检，定量检测思考闭合率、思考后正文非空率（`≥ 80%`）、复读死循环、安全拒答与多模态读图能力（`audit_template_smoke.py`）。

<details>
<summary><strong>🛠️ 查看 6-Gate 专家体检 CLI 命令（3 个独立脚本）</strong></summary>

```bash
# Gate 1 & 远端 Gate 2：零下载检查 HF 血统、协议、gated 权限与权重/LoRA 键名
python3 skills/expert-premerge-audit/scripts/audit_remote_hf.py \
  --base Qwen/Qwen3.6-27B \
  --expert qwopus36=Jackrong/Qwopus3.6-27B-v2 \
  --expert tmax_v11=TMaxxx/tmax-27b-v1.1 \
  --out-json /tmp/audit_remote.json

# Gate 2（本地）& Gate 3：流式 ΔW/W_base 范数、模板差异、两两余弦与自动算法路由
python3 skills/expert-premerge-audit/scripts/audit_local_weights.py \
  --base /abs/path/to/Base-Model \
  --expert llm:qwopus36=/abs/path/to/qwopus36 \
  --expert mllm:zwz2=/abs/path/to/zwz2 \
  --trust-cap 0.35 --sample-layers 24 \
  --out-json /tmp/audit_weights.json

# Gate 4：基座官方模板格式漂移、复读死循环、安全拒答与视觉读图冒烟体检
python3 skills/expert-premerge-audit/scripts/audit_template_smoke.py \
  --base /abs/path/to/Base-Model --include-base \
  --expert llm:qwopus36=/abs/path/to/qwopus36 \
  --expert mllm:zwz2=/abs/path/to/zwz2 \
  --backend vllm --tp 2 --max-tokens 1024 \
  --out-json /tmp/audit_smoke.json
```

</details>

<details>
<summary><strong>🤖 复制即用的专家体检 Agent Prompt</strong></summary>

```markdown
请严格遵循 Uni-merge 仓库中的 `skills/expert-premerge-audit/SKILL.md`：
- 共同基座 (Base)：`【HF 仓名或 /abs/path/to/base】`
- 候选专家列表：`【name1=org/repo1, name2=org/repo2, ...】`
- 目标规模与硬件：`【例如 27B Dense 或 35B-A3B MoE，8xA100】`

请先跑 Gate 1–2 远端零下载排雷（`audit_remote_hf.py`），再对就绪权重运行 Gate 2–3 范数/模板体检（`audit_local_weights.py`）和 Gate 4 基座官方模板冒烟测试（`audit_template_smoke.py`），输出完整的 6-Gate 体检判定表（`PASS / WARN / QUARANTINE / REJECT`）及推荐融合算法与精确命令后再开始融合。
```

</details>

<a id="agent-auto-merge"></a>
### 2. 第二步 · 校准数据挖掘与自动规划 Skill（Auto-Merge Agent）

> 🧩 **通用 Agent Skill**：[`skills/unimerge-auto-merge/SKILL.md`](skills/unimerge-auto-merge/SKILL.md) &nbsp;·&nbsp; 📊 **校准数据指南**：[`docs/CALIBRATION_DATA.md`](docs/CALIBRATION_DATA.md)

完成第一步专家排雷后，将通过体检的专家池交给 **Auto-Merge Agent Skill**（支持 Antigravity / Claude Code / Codex / OpenClaw）：端到端完成上游协议复核、**严格无答案的 `train`-only 验证/校准数据挖掘**（内置 9 大领域 + `general_anchor` + [6 维选数协议](docs/CALIBRATION_DATA.md#6-angle-expert-data-sourcing-protocol) + MergeBench-VL 验证集导入）、防评测泄漏校验以及 `--dry-run` 零显存预检。

- **多源校准数据**：一键构建内置 9 领域 + `general_anchor`，直接导入 [MergeBench-VL `validation_dataset/`](https://huggingface.co/inclusionAI/MergeBench-VL/blob/main/validation_dataset/README.md)，或混用自备 `ROLE=/abs/path.jsonl`。
- **严格防泄漏规范**：强制 `train`-only 切分、严格剥离参考答案（`--strict-answer-free`），并保证纯文本 LLM 专家校准集严格 `images: []`。

<details>
<summary><strong>🛠️ 查看校准数据挖掘与自动规划 CLI 命令</strong></summary>

```bash
# 1. 一键构建并严格校验无答案校准集（9 大领域 + general_anchor）
python scripts/prepare_calib.py --domains all --samples 256 --out ./calib_data
python scripts/prepare_calib.py --validate ./calib_data/*.jsonl --min-samples 256 --strict-answer-free

# 2. 发现同源专家、审计协议并生成预检融合方案
python scripts/auto_merge.py discover --base Qwen3.5-9B --license-allow apache-2.0,mit --limit 5
python scripts/auto_merge.py plan --base Qwen/Qwen3.5-9B \
  --expert ocr=OpenTensorLab/Qwen3.5-9B-Signature --expert code=Tesslate/OmniCoder-9B \
  --calib-dir ./calib_data --gpus 0,1,2,3 --output ./outputs/merged/model --write-plan plan.md
```

权重下载到本地后使用本地路径重新 `plan`（`--prepare-calib` 自动补全缺失校准集，`--run-dry-run` 零显存预检，仅 `--execute` 启动真实融合）。

</details>

<details>
<summary><strong>🤖 复制即用的数据挖掘与规划 Agent Prompt</strong></summary>

```markdown
请严格遵循 Uni-merge 仓库中的 `skills/unimerge-auto-merge/SKILL.md` 与 `docs/CALIBRATION_DATA.md`：
- 共同基座 (Base)：`【HF 仓名或 /abs/path/to/base】`
- 通过第一步体检的专家与能力重点：
  1. `ocr` = `【HF 仓名或本地路径】`（重点：`【中英文高分文档/表格 OCR 解析】`）
  2. `gui` = `【HF 仓名或本地路径】`（重点：`【桌面与网页 GUI 元素点击定位】`）
  3. `code` = `【HF 仓名或本地路径】`（重点：`【Python/C++ 算法与代码编程】`）
- 数据方式：`【Agent 自动找公开 train 集 / 使用我提供的本地 ROLE=/abs/path.jsonl 其余自动补齐】`
- 推荐算法与硬件：`【invspec / calibflow（λ_gen=1.0）/ pythafold】`，单专家 `【24 或 256】` 条，GPU `【0,1,2,3】`，输出 `【/abs/path/to/output/model】`

请完成专家画像与上游协议复核，按各专家重点构建严格无答案、防评测泄漏的 `train`-only 校准集（同步准备 `general_anchor.jsonl`），输出《专家数据选型与防泄漏说明表》，运行 `prepare_calib.py --validate --strict-answer-free` 与 `merge.py --dry-run` 预检后暂停待我确认。
```

</details>

<details>
<summary><strong>📄 校准数据 JSONL 格式说明</strong></summary>

每个校准文件为 UTF-8 编码的 JSONL 文件，每行一条 JSON 记录，支持纯文本问答、带本地绝对图像路径的多模态问答，以及对话格式：

```jsonl
{"question": "Explain how binary search works.", "images": []}
{"question": "<image>\nWhat does this chart show?", "images": ["/abs/path/to/chart.png"]}
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "<image>\nRead the text in this image."}], "images": ["/abs/path/to/document.png"]}
```

问答记录也兼容 `query` 字段。提示词中的 `<image>` 占位符数量必须与 `images` 列表严格一致（纯文本 LLM 专家应为 `images: []`）。解析器自动忽略助手回复及 `answer`、`response` 等参考字段，默认以随机种子 `42` 执行确定性无放回采样。

</details>

### 3. 第三步 · 一键合并方案示例（示例 1–6）

准备一个共享基座目录、至少两个同源专家目录（`K ≥ 2` 不设上限）以及全新的输出目录（均使用**绝对路径**）。建议先加 `--dry-run` 零显存校验输入与范围规划。示例 1–5 与[项目主页 5 种前沿融合算法流 ↗](https://www.inclusion-ai.org/Uni-merge/#qs-recipes) 顺序一一对应，示例 6 保留 10 专家循环的轻量 `CADS-Flow` 用法。

<details>
<summary><strong>⚙️ 核心命令行参数速查表（点击展开）</strong></summary>

| 参数 | 说明 |
| :--- | :--- |
| `--baseline` | 必填，从 19 种基线表中选择融合算法名或别名（`calibflow`、`invspec`、`pythafold`、`modulefit`、`wudi`、`cads-flow` 等）。 |
| `--base` | 必填，共享基座模型的本地绝对路径。 |
| `--expert NAME=PATH` | 必填（至少传入两次，`K ≥ 2`），为每个专家指定唯一角色名与权重目录（支持 Full BF16 与 PEFT LoRA）。 |
| `--dataset NAME=PATH`、`--data` | 样本依赖类算法所需，按角色名绑定对应无答案校准 JSONL 文件。 |
| `--samples-per-expert N` | 单专家校准样本数（`CalibFlow` / `InvSpec` / `CADS-Flow` / `ModuleFit` 默认 `256`；`PythaFold` 默认 `24`）。 |
| `--parameter-scope` | **管“要不要动视觉层”**：`with-vision`（默认，视觉塔 + 语言主干一起融）、`without-vision`（锁死基座视觉塔，仅融语言主干）、`gemma4` 或自定义范围路径。 |
| `--visual-policy` | **管“动视觉层时谁能参与”** *（仅 `with-vision` 下生效）*：`exclude_text_only`（默认推荐——排除纯文本 LLM 专家，防止污染视觉塔）、`include_all` 或 `freeze_base`。 |
| `--lambda-gen FLOAT` | `CalibFlow` 与 `InvSpec` 的通用锚点正则强度（默认 `0`；搭配 `--general-data` 时推荐 `1.0`）。 |
| `--general-data PATH` | 零目标基座通用锚点校准 JSONL 路径（`CalibFlow`、`InvSpec`、`PythaFold`）。 |
| `--general-samples N` | 通用锚点样本数（`CalibFlow` / `InvSpec` 默认 `256`；`PythaFold` 推荐 `72`）。 |
| `--calibflow-trust-cap FLOAT` | 可选 `TR-CalibFlow` 相对更新幅度信赖域上限（推荐 `0.35`，普通 `CalibFlow` 的安全超集）。 |
| `--cads-gram-cache PATH` | 可选本地高速盘（`/tmp`）Gram 缓存目录，用于扫多组 `λ` 或在 `CalibFlow` 与 `InvSpec` 间共享 FP32 Gram 矩阵（结束后请清理）。 |
| `--gpus` | 必填，以逗号分隔的物理 GPU 编号，例如 `0,1,2,3`。 |
| `--output` | 必填，融合后模型的全新输出绝对目录路径。 |
| `--dry-run` | 仅打印校验通过的请求与参数范围规划，不加载模型权重。 |

> **一句话区分两个视觉参数**：`--parameter-scope` 决定**要不要融合视觉层**（`with-vision` vs `without-vision`）；`--visual-policy` 决定在混合 LLM + MLLM 专家时**要不要把纯文本专家排除在视觉融合之外**（`exclude_text_only`）。完整高级参数见 `python scripts/merge.py --help`。

</details>

<a id="example-1-calibflow"></a>
<a id="example-2-calibflow-with-a-general-anchor"></a>
#### 示例 1 · CalibFlow / TR-CalibFlow *（旗舰主推 · 通用锚点 + 平滑 IRLS）*

- **适用场景**：多域 LLM + MLLM 与 27B–31B / 稀疏 MoE 异构融合首选，兼顾高专长吸收与高通用保持（叠加 `--calibflow-trust-cap 0.35` 即开启 TR-CalibFlow 安全带）。
- **校准与范围**：`16–256` 条/专家 + `256` 条通用锚点（`--lambda-gen 1.0`），`with-vision` + `exclude_text_only`。

<details>
<summary><strong>💻 查看 CLI 命令 — CalibFlow / TR-CalibFlow</strong></summary>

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

> 默认启用冻结基座载体与两轮 `smooth_tanh` IRLS（`--calibflow-trust-cap 0.35` 开启 TR-CalibFlow，省略则为原版 CalibFlow）。若同一专家池需继续跑 `InvSpec` 或扫描多个 `--lambda-gen`，可传 `--cads-gram-cache /tmp/gram_cache` 复用 Gram 矩阵。

</details>

<a id="example-2-invspec"></a>
#### 示例 2 · InvSpec *（新增 · 帕累托第 1 · 单 Cholesky RDR-8 · 提速 23–35×）*

- **适用场景**：9B–31B 稠密与混合多模态追求**最优帕累托分数**（25 榜 Qwen3.5-9B `98.10%`、Gemma-4-12B-IT `98.93%` 双第 1）、**提速 23–35×**（复用缓存约 8 分钟出结果）及四重不变性（抗克隆/噪声漂移 `0.0002%`）。
- **校准与范围**：`16–256` 条/专家 + `256` 条通用锚点（`--lambda-gen 1.0`），`with-vision` + `exclude_text_only`（与 `CalibFlow` 无缝共用 `/tmp` Gram 缓存）。

<details>
<summary><strong>💻 查看 CLI 命令 — InvSpec</strong></summary>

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

> 别名：`inv-spec`、`calibflow-v2`。默认运行单 Cholesky `rdr8_f64` + CoNorm。若此前已由 `CalibFlow` 生成本地 `/tmp/gram_cache`，直接指向同一路径即可几分钟内完成 9B–27B 求解（完成后请及时清理缓存）。

</details>

<a id="example-3-pythafold"></a>
#### 示例 3 · PythaFold *（新增 · 0 GB 零缓存 · 块级折叠 MoE 与稠密）*

- **适用场景**：**256E+ 稀疏 MoE** 与存储受限集群首选——彻底省去 `>360 GB` Gram 缓存（**0 GB 零缓存**），解锁全部 MoE 路由层（35B MoE 超冻结路由 CalibFlow `+3.27 pp`），并在 4B 跨范式评测取得总第 1（`67.44%`），融合后无损折叠回标准 BF16 权重。
- **校准与范围**：超轻量 `24` 条/专家 + `72` 条通用锚点（**0 GB Gram 缓存**），`with-vision` + `exclude_text_only`。

<details>
<summary><strong>💻 查看 CLI 命令 — PythaFold</strong></summary>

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

> 别名：`pytha-fold`、`foldmerge`、`pd-fbt`。全程零 Gram 磁盘写入（`0 GB` 缓存开销），导出标准 Hugging Face BF16 `safetensors`，推理零额外开销。

</details>

<a id="example-4-modulefit"></a>
<a id="example-3-modulefit-baseline"></a>
#### 示例 4 · ModuleFit *（自研方案 · 四级 FP64 分层激活拟合）*

- **适用场景**：`0.8B–2B`（`K ≥ 12`）**高冲突小模型**首选（已用于开源 Domain-Mix 16-in-1 2B 权重），通过四级 FP64 分层激活拟合消解低维容量干扰。
- **校准与范围**：`256` 条无答案样本/专家，`with-vision` + `exclude_text_only`（推荐安装 `flash-linear-attention`）。

<details>
<summary><strong>💻 查看 CLI 命令 — ModuleFit</strong></summary>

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

> 显存与耗时高于闭式谱流，专为高冲突紧凑模型设计；`9B–35B+` 日常融合建议优先使用 **InvSpec**、**CalibFlow / TR-CalibFlow** 或 **PythaFold**。

</details>

<a id="example-5-wudi"></a>
<a id="example-4-wudi-data-free"></a>
#### 示例 5 · WUDI *（免数据 · 零校准全参基线）*

- **适用场景**：无校准集时的零样本即时融合或快速干扰优化基线（一套配置即可自由切换 `optmerge`、`ties`、`dare`、`ta` 等 13 种社区免数据算法）。
- **校准与范围**：**无需校准数据（0 文件）**，`with-vision`（纯语言专家可切 `without-vision` 锁死视觉塔）。

<details>
<summary><strong>💻 查看 CLI 命令 — WUDI（免数据）</strong></summary>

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

> 默认 `with-vision` 视觉 + 语言全参融合；若仅融纯语言专家请切换 `--parameter-scope without-vision`，将 `--baseline` 换为 `optmerge` 即可运行同样免数据的 OptMerge。

</details>

<a id="example-6-cads-flow"></a>
<a id="example-1-cads-flow-10-in-1-general-merge"></a>
#### 示例 6 · CADS-Flow *（轻量单轮 · 10 专家循环模板）*

- **适用场景**：不需要单独通用锚点文件、希望用单轮谱流快速批量融合 `K = 10+` 专家的轻量脚本模板。
- **校准与范围**：`16–256` 条无答案样本/专家（默认 `256`；复现 `General-10in1` 用 `192` 条），`with-vision` + `exclude_text_only`。

<details>
<summary><strong>💻 查看 CLI 命令 — CADS-Flow（10 专家循环）</strong></summary>

```bash
# Bash: 将 roles 替换为你的专家角色名（支持任意 K >= 2）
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
## 📝 引用

如使用 CalibFlow 算法、Uni-merge 工具箱或 MergeBench-VL 专家库，请按需引用下列条目：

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

## 🙏 致谢

Uni-merge 建立在模型融合领域的前沿研究及开源 PyTorch、Hugging Face Transformers、Safetensors、Qwen 与 Gemma 生态之上。衷心感谢所有被集成算法与开源专家模型的原作者——特别感谢腾讯微信 AI 团队的 **[WePM: Hierarchical Conflict Reconciliation for Unified MLLMs](https://arxiv.org/abs/2611.27365)**（WePocketModel，参与构成我们 2B 与 4B 的 General-10in1 及 DomainMix-16in1 融合系列）。各基线的原始论文与上游出处均记录在对应后端的 `UPSTREAM.json` 文件中。

<a id="contact"></a>
## 📬 联系作者

如有使用问题、学术合作或新模型/基准接入需求，欢迎提交 [GitHub Issue](https://github.com/inclusionAI/Uni-merge/issues) 或联系作者 **Jun Lan**（[yelan.lj@antgroup.com](mailto:yelan.lj@antgroup.com)）、**Yan Hong**（[yanhong.sjtu@gmail.com](mailto:yanhong.sjtu@gmail.com)）。

## 📄 开源协议

Uni-merge 工具包基于 [Apache License 2.0](LICENSE) 协议开源。配套法律声明请参阅 [LEGAL.md](LEGAL.md)。
