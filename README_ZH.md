<div align="center">

<a href="https://www.inclusion-ai.org/Uni-merge/">
  <img src="docs/assets/unimerge-banner.png" alt="Uni-merge: 融合最强开源 LLM 与 MLLM，零重训持续进化" width="100%">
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
  <a href="https://www.inclusion-ai.org/Uni-merge/"><img src="https://img.shields.io/badge/Project%20Page-Live%20Hub-0d9488?style=flat-square&logo=googlechrome&logoColor=white" alt="项目主页"></a>
  <a href="#methods"><img src="https://img.shields.io/badge/Merge%20Toolkit-17%20Baselines-4f46e5?style=flat-square&logo=pytorch&logoColor=white" alt="Merge Toolkit · 17 Baselines"></a>
  <a href="https://arxiv.org/abs/2612.38977"><img src="https://img.shields.io/badge/Paper-arXiv%3A2612.38977-b91c1c?style=flat-square&logo=arxiv&logoColor=white" alt="CalibFlow 技术报告 · arXiv:2612.38977"></a>
  <a href="https://huggingface.co/inclusionAI/MergeBench-VL"><img src="https://img.shields.io/badge/Benchmark-MergeBench--VL-0f766e?style=flat-square&logo=huggingface&logoColor=white" alt="融合基准 · MergeBench-VL"></a>
  <a href="https://huggingface.co/collections/inclusionAI/uni-merge"><img src="https://img.shields.io/badge/HuggingFace-9%20Models%20(%2BGGUF)-fbbf24?style=flat-square&logo=huggingface&logoColor=111827" alt="HuggingFace 模型合集"></a>
  <a href="#agent-auto-merge"><img src="https://img.shields.io/badge/Agent-Auto--Merge%20Skill-0ea5e9?style=flat-square" alt="Agent 一键融合技能"></a>
  <a href="mailto:yanhong.sjtu@gmail.com"><img src="https://img.shields.io/badge/Contact-yanhong.sjtu%40gmail.com-0d9488?style=flat-square&logo=gmail&logoColor=white" alt="联系作者 · Yan Hong"></a>
</p>

<p>
  <a href="#news"><strong>🔥 动态</strong></a> ·
  <a href="#models"><strong>📦 开源模型</strong></a> ·
  <a href="#methods"><strong>🧰 Merge Toolkit</strong></a> ·
  <a href="#research-benchmark"><strong>📚 论文与基准</strong></a> ·
  <a href="#quick-start"><strong>⚡ 快速开始</strong></a>
</p>

</div>

---

**站在开源巨人的肩膀上**，**Uni-merge** 是一套开源免训练模型融合工具箱，将社区最强的通用与垂直领域 **LLM 与 MLLM** 专家无缝融合为更强的单一可部署模型——**零重训、零推理开销、持续进化**。

<a id="news"></a>
## 🔥 发布动态

> 持续跟踪最新**开源融合模型**、**自研融合算法**、**融合基准**与**工具箱更新**——与[项目主页](https://www.inclusion-ai.org/Uni-merge/#releases)同步。

### `2026-12`
- **📦 Models（融合模型）** — 发布 **[Uni-Merge-Qwen4-35B-A3B-General-10in1](#qwen4-moe-10in1)**（首个 **256 专家稀疏 MoE 全参 + LoRA 混合融合**十合一 VLM，100% Apache-2.0：`All-19` `75.13→77.64` **+2.51**、`SecEval` **+17.40**、`C-Eval` **+16.27**、`CTI-MCQ` **+11.40**、`IFEval` **+5.36**、`MATH-500` **+3.40**、`HumanEval+` **+3.05**、`LiveCodeBench` **+2.86**、`BFCL-MT` **+2.63**、`BFCL-v3` **+2.02**、`TVGBench-Halo` **+1.59**），并在**全部 9 个已发布模型**（**Qwen4-35B-A3B** 与 **Qwen3.5-0.8B/2B/4B/9B**）同仓 `gguf/` 子目录内置官方 **`imatrix` + 敏感层保护 GGUF**（`Q8_0` + `Q4_K_M` + 无损 `mmproj-F16`）；同期发布 **[Domain-Mix 16-in-1](#domain-mix-16in1)**（`0.8B/2B/4B/9B`，9B `MATH-500` `51.2→81.0` **+29.8**、`GSM8K` `69.8→95.4` **+25.6**、`EmbSpatial` `70.4→81.6` **+11.2**；**0.8B** `MMLU` `3.9→52.8` **+49.0**）与 **[General-10in1](#general-10in1)**（`0.8B/2B/4B/9B`，9B `MATH-500` `51.2→87.4` **+36.2**、`LiveCodeBench` `26.9→48.6` **+21.7**；2B `GSM8K` `20.7→79.8` **+59.1**）。([🤗 HF 合集](https://huggingface.co/collections/inclusionAI/uni-merge))
- **🔬 Methods（自研算法）** — 开源自研旗舰 **[CalibFlow](#methods)**（通用锚点 `λ_gen` + 两轮平滑 IRLS，现已原生适配 **Sparse-MoE 架构**：支持 Base-Anchored Zero-Init、相对范数信任域、3D 融合专家切片校准与 Router/PLE/视觉层保护，详见 [MoE 架构适配](#moe-support)）、轻量单轮 **[CADS-Flow](#methods)**（仅需专家校准数据的双子空间谱流）与 **[ModuleFit](#methods)**（分层模块激活拟合，赋能 Domain-Mix 2B 与 0.8B）。（[CalibFlow 技术报告 · arXiv:2612.38977](https://arxiv.org/abs/2612.38977) · [PDF](https://arxiv.org/pdf/2612.38977) · ModuleFit 论文即将公开）
- **🧰 Toolkit & Agent（工具箱）** — 升级 **Uni-merge 工具箱**（**17 种基线**，新增 **6 大 Qwen 稀疏 MoE 家族**适配、零拷贝全参 + LoRA 混合融合与无损 SparseDelta 流式加载，详见 [MoE 架构适配](#moe-support)）与 **[Auto-Merge Agent](#agent-auto-merge)**（[`SKILL.md`](skills/unimerge-auto-merge/SKILL.md) + 9 大领域无答案校准集自动构建）。
- **🧪 融合基准** — 开源 **[MergeBench-VL](https://huggingface.co/inclusionAI/MergeBench-VL)**（Apache-2.0）：面向多模态模型融合研究的标准化 **12 专家双家族基准**（**`Qwen3.5-9B`** 与 **`Gemma-4-12B-IT`** 均已上线 · 覆盖 `Grounding / Chart / VQA / OCR / GUI / Embodied` 6 大领域），配套**双家族各专家专属验证/校准数据集**（`validation_dataset/{Qwen3.5-9B,Gemma-4-12B-IT}/`：含 `1k/` 基座错专家对、`3k/` 随机校准池、`expert_responses_256/` 与 34,269 张共享图像）及 **25 项可复现评测基线**（18 领域 + 7 通用）。

<a id="models"></a>
## 📦 已发布模型

> [!TIP]
> **两个系列如何选择？** 如需覆盖最广的通用 + 垂直场景（10 通用 + 6 医疗/电商/具身空间/多语言专家），选 **[Domain-Mix 16-in-1](#domain-mix-16in1)**；如需极致通用与深度推理，选 **[General-10in1](#general-10in1)**。
> 下表与[项目主页](https://www.inclusion-ai.org/Uni-merge/#models)保持一致：按类别展示相对官方基座的**平均涨点（`+Δ`）**与代表 Benchmark 跃迁；完整按类别逐项涨分明细（`类别 | Benchmark | Base | UniMerge | Δ`）详见各 [HuggingFace 模型卡](https://huggingface.co/collections/inclusionAI/uni-merge) 与项目主页交互浏览器。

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

- **17 种融合方法** — 通过统一命令行调用 PMB、SMB 和 EMPP 三个后端的 CalibFlow（覆盖稠密与稀疏 MoE）、CADS-Flow、ModuleFit 等 17 种方法。
- **稠密与稀疏 MoE 的 LLM / MLLM 联合融合** — 同时支持稠密模型（`Qwen3.5`、`Gemma-4` 等）与 **6 大 Qwen 稀疏 MoE 家族**，自动隔离纯文本专家对视觉层的影响（详见 [MoE 架构适配](#moe-support)）。
- **零拷贝混合输入** — 无缝混用全参 BF16 权重、PEFT / 3D MoE LoRA 适配器与无损流式 SparseDelta，无需将展开后的中间权重落盘。
- **Auto-Merge Agent** — 自动查找专家、核查许可证、准备无答案校准数据（CADS-Flow 和 CalibFlow 每位专家 16–256 条）并生成融合计划。

### 支持的 17 种融合方法

校准样本数为单个专家的推荐区间/默认预算，可通过 `--samples-per-expert` 灵活调整（参与融合的专家数量不设上限，任意 `K ≥ 2` 个兼容专家均可合并）；`—` 表示无需校准数据的 Data-Free 方法。CalibFlow 的通用锚点样本数与各专家样本数相互独立。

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
| SMB | **`modulefit`** | `module-fit` | 256 | 线性层、注意力、FFN 与整块分层拟合（FP64 求解）。 [论文](#research-benchmark) |
| SMB | **`cads-flow`** | `cads`, `cads-step1` | 16–256（默认 256） | 单轮冲突感知双子空间谱流（仅需专家校准数据）。 [论文](#research-benchmark) |
| SMB | **`cads-flow-irls`** | `cads-irls` | 16–256（默认 256） | 带功能残差重加权的两轮谱流变体。 |
| SMB | **`calibflow`** | `cads-flow-v2` | 16–256（默认 256） | 通用锚点正则化（`λ_gen`）+ 冻结基座载体 + 两轮平滑 `smooth_tanh` IRLS。 [论文](#research-benchmark) |
| EMPP | `expert-merging-plus` | `empp`, `em++`, `expert-merging++` | 10 | 两阶段教师-学生隐状态与输出对齐融合。 |

**CalibFlow** 在 CADS-Flow 两轮谱流的基础上引入零目标通用锚点 Gram 正则项：首轮求解估计各专家的功能残差，随后通过有界平滑 `smooth_tanh` 权重执行二轮求解。冻结基座激活载体还支持在超参扫描时安全复用经过校验的 Gram 统计。`lambda_gen` 默认为 `0`，设为正值时需传入独立的通用锚点校准文件。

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
|   |   |-- smb/              # CADS-Flow、CalibFlow、ModuleFit 等核心求解器
|   |   |-- regmean/          # 分层 RegMean
|   |   `-- tests/
|   `-- empp/                 # Expert Merging++ 与测试
|-- configs/
|   |-- launcher.json         # 默认随机种子与校准预算配置
|   |-- with-vision/          # 17 套全模态参数范围预设
|   |-- without-vision/       # 17 套纯语言参数范围预设
|   |-- gemma4/               # 17 套 Gemma-4-12B-IT（gemma4_unified / gemma4）参数范围预设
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

`configs/with-vision/` 与 `configs/without-vision/` 下包含 34 份按算法独立配置的预设文件。你可以复制任意预设修改，并将自定义 JSON 文件或目录的绝对路径传给 `--parameter-scope`。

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

<!-- TODO: ModuleFit arXiv link pending -->

| 论文 / 方法 | 核心贡献 | 工具箱参数（`--baseline`） | 论文 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **CalibFlow** *（含 CADS-Flow）*<br><sub>*CalibFlow: Self-Calibrated Spectral Flow for Training-Free Model Merging*</sub> | 结合通用锚点谱流（`λ_gen`）与两轮平滑 tanh IRLS，冻结基座载体，统一支持 LLM 与 MLLM 融合 | `calibflow`、`cads-flow` | [arXiv:2612.38977](https://arxiv.org/abs/2612.38977) · [PDF](https://arxiv.org/pdf/2612.38977) | **已发布（2026-12）** |
| **ModuleFit** | 对线性层、注意力、FFN 与整块进行分层激活拟合，采用 FP64 求解 | `modulefit` | *论文（即将公开）* | 撰写中 |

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
- **原生支持 Gemma-4-12B-IT（`gemma4_unified` 与 `gemma4`）**：传入 `--parameter-scope gemma4`（详见 [`configs/gemma4/`](configs/gemma4/)）即可直接在 MergeBench-VL 的 Gemma-4 专家上运行全部 17 种基线（覆盖 PMB 与 SMB，含 `calibflow`、`cads-flow` 与 `modulefit`），自动兼容 tied `lm_head.weight`、混合滑动/全注意力前向回放及音频分支冻结。

从 [HF Hub: inclusionAI/MergeBench-VL](https://huggingface.co/inclusionAI/MergeBench-VL)（Apache-2.0）下载 12 个专家权重与配套验证/校准集，即可直接接入 [Uni-merge 的 17 种融合基线](#methods)，开展公平、可复现的跨架构对比实验。

<a id="quick-start"></a>
## ⚡ 快速开始

<a id="installation"></a>
### 1. 环境与安装

#### 适配环境矩阵

| 组件 | 要求 / 推荐配置 | 说明 |
| :--- | :--- | :--- |
| **系统与 Python** | Linux（Ubuntu 20.04/22.04+），**Python 3.10–3.12**（推荐 `3.12`） | 标准 CUDA Linux 环境 |
| **PyTorch 与 CUDA** | **PyTorch `>= 2.4`** + **CUDA 12.1 / 12.4** | 先按本机驱动安装对应 CUDA 版 `torch`，后续安装依赖时保留已有 `torch` |
| **核心运行时** | **`transformers==5.5.4`**（见 `requirements.txt`） | 原生 SMB 运行时必需（由 `check_dependencies.py` 强校验） |
| **可选加速与部署** | `flash-linear-attention`（`fla`）、`vllm>=0.18.0` | `fla` 加速线性注意力层（跑 `ModuleFit` 推荐）；`vllm` 用于合并后模型部署推理。`scripts/prepare_calib.py` 仅需 Python 标准库 + `Pillow`（无需额外安装 `datasets`）。 |

#### 从零准备环境与自检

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

# （可选）安装线性注意力加速库（ModuleFit 推荐）与 vLLM 推理服务
# pip install flash-linear-attention
# pip install "vllm>=0.18.0"

# 4. 执行包完整性校验、严格运行时自检与单元测试
python core/baseline.py verify-package
python scripts/check_dependencies.py --strict-runtime
python scripts/run_tests.py
```

`check_dependencies.py` 会校验全部 34 套基线/范围规划、Python 语法与运行时依赖（`--strict-runtime` 强制校验 `transformers==5.5.4` 及运行时模型类可用性；在无 GPU 的本机仅做结构校验时可省略该参数）。可通过 `--report /abs/path/report.json` 指定报告路径，`run_tests.py --require-full` 可执行全量验证。

<details><summary><strong>💻 硬件、显存、存储与常见问题</strong></summary>

| 算法家族 | 典型 GPU 显存参考（`2B / 4B / 9B`） | 磁盘与临时缓存建议 |
| :--- | :--- | :--- |
| **`WUDI` / `OptMerge`** *（免数据）* | 单卡 24 GB 可覆盖 `2B / 4B / 9B` | 预留约 `(K + 2) × 单模型大小`（存放 `K` 个专家、基座与导出权重） |
| **`CADS-Flow` / `CalibFlow`** *（推荐）* | `2B / 4B` 单卡 24 GB 可跑；`9B` 推荐单卡 40–80 GB 或多卡并行（`--gpus 0,1,2,3`），10–16 专家仅需数分钟 | 同上；若扫多组 `λ_gen` 开启 `--cads-gram-cache`，建议放在本地高速盘（如 `/tmp`）并在结束后清理 |
| **`ModuleFit`** *（分层拟合）* | 激活与求解显存开销较高，`9B` 推荐多卡 80 GB 级 GPU | 建议安装 `flash-linear-attention` 加速前向 |

> **常见避坑提示**：
> - 若运行时提示模型类导入失败，请检查 `python -c "import transformers; print(transformers.__version__)"` 是否严格为 **`5.5.4`**。
> - 首次接入新专家池时务必先追加 `--dry-run` 预检权重兼容性、视觉策略与校准集条数，确认无误后再正式上卡执行。

</details>

<a id="agent-auto-merge"></a>
### 2. Auto-Merge Agent（暂无校准数据？一键准备与规划）

> 🧩 **通用 Agent Skill**：[`skills/unimerge-auto-merge/SKILL.md`](skills/unimerge-auto-merge/SKILL.md) &nbsp;·&nbsp; 📊 **校准数据指南**：[`docs/CALIBRATION_DATA.md`](docs/CALIBRATION_DATA.md)

- **目标**：把多专家融合中最繁琐的“筛选同源专家、核查上游开源协议、收集无答案校准数据、拼装融合命令”全部交给 Agent 端到端自动完成。
- **效果**：只需提供目标基座与专家能力重点，任意编程助手（Antigravity / Claude Code / Codex / OpenClaw）即可自动输出**协议合规审计报告**、经严格校验的 **`train`-only 无答案校准集**（通用于 `CalibFlow`、`CADS-Flow`、`ModuleFit`、`RegMean++` 等），以及经过 `--dry-run` 预检、可直接执行的融合命令。

**1. 一键构建或校验无答案校准集。** 可拉取内置 9 大领域 + `general_anchor`，也可绑定自备 JSONL（`--dataset ROLE=/abs/path.jsonl`），或由 Agent 按[6 维选数协议](docs/CALIBRATION_DATA.md#6-angle-expert-data-sourcing-protocol)自动找齐：

```bash
python scripts/prepare_calib.py --domains all --samples 256 --out ./calib_data
python scripts/prepare_calib.py --validate ./calib_data/*.jsonl --min-samples 256 --strict-answer-free
```

**2. 发现同源专家并自动审计协议。** 下载权重前先自动审查推荐算法、角色映射与上游许可风险：

```bash
python scripts/auto_merge.py discover --base Qwen3.5-9B --license-allow apache-2.0,mit --limit 5
python scripts/auto_merge.py plan --base Qwen/Qwen3.5-9B \
  --expert ocr=OpenTensorLab/Qwen3.5-9B-Signature --expert code=Tesslate/OmniCoder-9B \
  --calib-dir ./calib_data --gpus 0,1,2,3 --output ./outputs/merged/model --write-plan plan.md
```

权重下载到本地后使用本地路径重新 `plan`（`--prepare-calib` 自动补全缺失校准集，`--run-dry-run` 零显存预检，仅 `--execute` 启动真实融合）。

**3. 填空即跑的 Agent Prompt。** 将 [`skills/unimerge-auto-merge/SKILL.md`](skills/unimerge-auto-merge/SKILL.md) 交给 Agent，填好 `【】` 字段即可运行：

```markdown
请严格遵循 Uni-merge 仓库中的 `skills/unimerge-auto-merge/SKILL.md` 与 `docs/CALIBRATION_DATA.md`：
- 共同基座 (Base)：`【HF 仓名或 /abs/path/to/base】`
- 目标专家与能力重点：
  1. `ocr` = `【HF 仓名或本地路径】`（重点：`【中英文高分文档/表格 OCR 解析】`）
  2. `gui` = `【HF 仓名或本地路径】`（重点：`【桌面与网页 GUI 元素点击定位】`）
  3. `code` = `【HF 仓名或本地路径】`（重点：`【Python/C++ 算法与代码编程】`）
- 数据方式：`【Agent 自动找公开 train 集 / 使用我提供的本地 ROLE=/abs/path.jsonl 其余自动补齐】`
- 算法与硬件：`【calibflow（推荐，λ_gen=1.0）/ cads-flow】`，单专家 `【16-256，默认 256】` 条，GPU `【0,1,2,3】`，输出 `【/abs/path/to/output/model】`

请完成专家画像与上游协议审计，按各专家重点构建严格无答案、防评测泄漏的 `train`-only 校准集（CalibFlow 同步准备 `general_anchor.jsonl`），输出《专家数据选型与防泄漏说明表》，运行 `prepare_calib.py --validate --strict-answer-free` 与 `merge.py --dry-run` 预检后暂停待我确认。
```

### 3. 直接运行 4 个融合示例

准备一个共享基座目录、至少两个同源专家目录（专家数量 `K ≥ 2` 不设上限）以及一个全新的输出目录（均使用**绝对路径**）。建议先加 `--dry-run` 零显存校验输入与范围规划。

#### 核心命令行参数

| 参数 | 说明 |
| :--- | :--- |
| `--baseline` | 必填，从上方 17 种基线表中选择融合算法名或别名。 |
| `--base` | 必填，共享基座模型的本地绝对路径。 |
| `--expert NAME=PATH` | 必填（至少传入两次，`K ≥ 2`），为每个专家指定唯一角色名与权重目录。 |
| `--dataset NAME=PATH`、`--data` | 样本依赖类算法所需，按角色名绑定对应校准 JSONL 文件。 |
| `--samples-per-expert N` | 覆盖单专家校准样本数（CADS/CalibFlow 支持 `16–256`，默认 `256`）。 |
| `--parameter-scope` | **管“要不要动视觉层”**：`with-vision`（默认，视觉塔 + 语言主干一起融）、`without-vision`（锁死基座视觉塔，仅融语言主干）或自定义范围路径。 |
| `--visual-policy` | **管“动视觉层时谁能参与”** *（仅在 `with-vision` 下生效）*：`exclude_text_only`（默认推荐——自动排除纯文本 LLM 专家，防止污染视觉塔）、`include_all`（全员参与视觉融合）或 `freeze_base`（保留基座视觉塔）。 |
| `--lambda-gen FLOAT` | CalibFlow 通用锚点正则强度（默认 `0`；搭配 `--general-data` 时推荐设为 `1.0`）。 |
| `--general-data PATH` | CalibFlow 通用锚点校准 JSONL 路径（当 `--lambda-gen > 0` 时必填）。 |
| `--general-samples N` | CalibFlow 通用锚点样本数（默认 `256`）。 |
| `--gpus` | 必填，以逗号分隔的物理 GPU 编号，例如 `0,1,2,3`。 |
| `--output` | 必填，融合后模型的全新输出绝对目录路径。 |
| `--dry-run` | 仅打印校验通过的请求与参数范围规划，不加载模型权重。 |

> **一句话区分两个视觉参数**：`--parameter-scope` 决定**要不要融合视觉层**（`with-vision` vs `without-vision`）；`--visual-policy` 决定在混合 LLM + MLLM 专家时**要不要把纯文本专家排除在视觉融合之外**（`exclude_text_only`）。更多高级求解参数请查看 `python scripts/merge.py --help`。

<a id="example-1-cads-flow-10-in-1-general-merge"></a>
#### 示例 1：CADS-Flow *（推荐 · 自研轻量单轮方案）*

- **所需模型**：1 个共享基座 + 任意 K ≥ 2 个同基座专家（LLM / MLLM，下方以 10 专家循环为例）。
- **所需数据**：各专家无答案校准 JSONL，每位专家 16–256 条（默认 256；复现 `General-10in1` 用 192 条）。
- **数据获取方式**：自备 JSONL，调用 [Auto-Merge Agent](#agent-auto-merge)（[SKILL.md](skills/unimerge-auto-merge/SKILL.md)）自动获取并校验，或运行 `python scripts/prepare_calib.py --domains ocr,gui,code,reasoning --samples 256 --out ./calib`。
- **融合范围**：全参融合（视觉 + 语言，`with-vision`；混融时视觉层仅用多模态专家 `exclude_text_only`）。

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

<a id="example-2-calibflow-with-a-general-anchor"></a>
#### 示例 2：CalibFlow *（推荐旗舰 · 自研完整方案）*

- **所需模型**：1 个共享基座 + 任意 K ≥ 2 个同基座专家（LLM / MLLM）。
- **所需数据**：① 专家无答案 JSONL（16–256 条/专家，默认 256）+ ② 通用锚点 `--general-data`（16–256 条，默认 256，文本 + 多模态混合）。
- **数据获取方式**：自备 JSONL，调用 [Auto-Merge Agent](#agent-auto-merge)（[SKILL.md](skills/unimerge-auto-merge/SKILL.md)）自动获取并校验，或运行 `python scripts/prepare_calib.py --domains ocr,reasoning,general_anchor --samples 256 --out ./calib`。
- **融合范围**：全参融合（视觉 + 语言，`with-vision`；混融时视觉层仅用多模态专家 `exclude_text_only`）。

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
  --gpus 0,1,2,3 \
  --output /abs/path/to/outputs/calibflow/model
```

> 默认启用冻结基座载体与两轮 `smooth_tanh` IRLS；若同一专家池需扫描多个 `--lambda-gen`，可传 `--cads-gram-cache /tmp/gram_cache` 复用 Gram 矩阵。

<a id="example-3-modulefit-baseline"></a>
#### 示例 3：ModuleFit *（自研方案 · 分层激活拟合）*

- **所需模型**：1 个共享基座 + 任意 K ≥ 2 个同基座专家（LLM / MLLM）。
- **所需数据**：各专家无答案校准 JSONL，每位专家 256 条。
- **数据获取方式**：自备 JSONL，调用 [Auto-Merge Agent](#agent-auto-merge)（[SKILL.md](skills/unimerge-auto-merge/SKILL.md)）自动获取并校验，或运行 `python scripts/prepare_calib.py --domains ocr,reasoning --samples 256 --out ./calib`。
- **融合范围**：全参融合（视觉 + 语言，`with-vision`；混融时视觉层仅用多模态专家 `exclude_text_only`）。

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

> 自研分层激活拟合方案（已用于开源 Domain-Mix 16-in-1 2B 权重；显存与耗时高于闭式谱流，日常快速多专家融合建议优先使用示例 1 **CADS-Flow** 或示例 2 **CalibFlow**）。

<a id="example-4-wudi-data-free"></a>
#### 示例 4：WUDI *（免数据 · 视觉 + 语言全参融合）*

- **所需模型**：1 个共享基座 + 任意 K ≥ 2 个同基座专家（LLM / MLLM）。
- **所需数据**：无需校准数据（Data-Free，0 个校准文件）。
- **数据获取方式**：无需准备数据（可选调用 [Auto-Merge Agent](#agent-auto-merge)（[SKILL.md](skills/unimerge-auto-merge/SKILL.md)）发现同基座专家与审计协议）。
- **融合范围**：全参融合（视觉 + 语言，`with-vision`；纯语言专家可切 `without-vision` 锁死视觉层）。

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

> 默认采用 `with-vision` 全参融合（视觉 + 语言，与公开评测口径一致）。若仅融纯语言专家并锁死基座视觉层，切换 `--parameter-scope without-vision`；将 `--baseline` 替换为 `optmerge` 即可运行同样免数据的 OptMerge。

<details><summary><strong>📄 校准数据 JSONL 格式说明</strong></summary>

每个校准文件为 UTF-8 编码的 JSONL 文件，每行一条 JSON 记录，支持纯文本问答、带本地绝对图像路径的多模态问答，以及对话格式：

```jsonl
{"question": "Explain how binary search works.", "images": []}
{"question": "<image>\nWhat does this chart show?", "images": ["/abs/path/to/chart.png"]}
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "<image>\nRead the text in this image."}], "images": ["/abs/path/to/document.png"]}
```

问答记录也兼容 `query` 字段。若提示词中包含 `<image>` 占位符，其数量必须与 `images` 列表长度严格一致。解析器仅消费可选 `system` 指令、首轮用户输入和图像，自动忽略助手回复及 `answer`、`response` 等参考字段。请为每个专家（及 CalibFlow 通用锚点）提供不少于目标预算的有效去重样本，校准过程默认以随机种子 `42` 执行确定性无放回采样。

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

**ModuleFit** 论文在 arXiv 公开后，我们将立即补充其官方 BibTeX 条目。

<!-- TODO: Add official ModuleFit BibTeX upon publication. -->

## 🙏 致谢

Uni-merge 建立在模型融合领域的前沿研究及开源 PyTorch、Hugging Face Transformers、Safetensors、Qwen 与 Gemma 生态之上。衷心感谢所有被集成算法与开源专家模型的原作者——特别感谢腾讯微信 AI 团队的 **[WePM: Hierarchical Conflict Reconciliation for Unified MLLMs](https://arxiv.org/abs/2611.27365)**（WePocketModel，参与构成我们 2B 与 4B 的 General-10in1 及 DomainMix-16in1 融合系列）。各基线的原始论文与上游出处均记录在对应后端的 `UPSTREAM.json` 文件中。

<a id="contact"></a>
## 📬 联系作者

如有使用问题、学术合作或新模型/基准接入需求，欢迎提交 [GitHub Issue](https://github.com/inclusionAI/Uni-merge/issues) 或联系作者 **Yan Hong**：[yanhong.sjtu@gmail.com](mailto:yanhong.sjtu@gmail.com)。

## 📄 开源协议

Uni-merge 工具包基于 [Apache License 2.0](LICENSE) 协议开源。配套法律声明请参阅 [LEGAL.md](LEGAL.md)。
