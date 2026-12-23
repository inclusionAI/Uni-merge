<div align="center">

<a href="https://www.inclusion-ai.org/Uni-merge/">
  <img src="docs/assets/unimerge-banner.png" alt="Uni-merge: 融合最强开源 LLM 与 MLLM，零重训持续进化" width="100%">
</a>

<br>

<h1>Uni-merge</h1>

<p>
  <strong>面向 LLM 与 MLLM 的统一免训练模型融合工具包与开源权重集合</strong>
</p>

<p>
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>🌐 简体中文</strong>
</p>

<p>
  <a href="https://www.inclusion-ai.org/Uni-merge/"><img src="https://img.shields.io/badge/Project%20Page-Live%20Hub-0d9488?style=flat-square&logo=googlechrome&logoColor=white" alt="项目主页"></a>
  <a href="https://huggingface.co/collections/inclusionAI/uni-merge"><img src="https://img.shields.io/badge/HuggingFace-6%20Checkpoints-fbbf24?style=flat-square&logo=huggingface&logoColor=111827" alt="HuggingFace 模型合集"></a>
  <a href="#methods"><img src="https://img.shields.io/badge/Baselines-17%20Methods-4f46e5?style=flat-square&logo=pytorch&logoColor=white" alt="17 种融合基线"></a>
  <a href="#agent-auto-merge"><img src="https://img.shields.io/badge/Agent-Auto--Merge%20Skill-0ea5e9?style=flat-square" alt="Agent 一键融合技能"></a>
</p>

<p>
  <a href="#news"><strong>🔥 发布动态</strong></a> ·
  <a href="#models"><strong>📦 已发布模型</strong></a> ·
  <a href="#methods"><strong>🧠 17 种融合基线</strong></a> ·
  <a href="#installation"><strong>🔧 安装与自检</strong></a> ·
  <a href="#agent-auto-merge"><strong>🤖 Agent 一键融合</strong></a> ·
  <a href="#quick-start"><strong>⚡ 快速开始</strong></a> ·
  <a href="https://www.inclusion-ai.org/Uni-merge/"><strong>🌐 项目主页 ↗</strong></a>
</p>

</div>

---

Uni-merge 是一套面向多模态大语言模型（MLLM）与大语言模型（LLM）的统一免训练模型融合工具包。它无需额外监督训练，即可将源自同一基座（Base）的多个领域专家权重融合为单个可直接部署的统一模型。原生运行时支持稠密 `Qwen3_5ForConditionalGeneration` 权重，包括兼容多模态架构下的纯语言专家模型。

<a id="news"></a>
## 🔥 发布动态

> 持续跟踪 `inclusionAI/Uni-merge` 的最新**开源融合模型**、**自研融合算法**与**工具箱生态更新**——与[项目主页](https://www.inclusion-ai.org/Uni-merge/#releases)同步更新。

| 日期 | 类别 | 发布亮点 | 入口 |
| :--- | :---: | :--- | :--- |
| **`2026-12`** | ![Agent & Data](https://img.shields.io/badge/Agent%20%26%20Data-0ea5e9?style=flat-square) | 🤖 **v1.1 一键融合生态** — 9 大领域无答案校准集生成、自动协议审计规划器与 Auto-Merge Agent Skill。 | [🤖 Agent](#agent-auto-merge) · [📊 数据](docs/CALIBRATION_DATA.md) · [🧩 Skill](skills/unimerge-auto-merge/SKILL.md) |
| **`2026-12`** | ![Models](https://img.shields.io/badge/Models-0d9488?style=flat-square&logo=huggingface&logoColor=white) | 🚀 **Domain-Mix 16-in-1（`2B/4B/9B`）** — 10 通用 + 6 垂类专家；9B 吸收率 **99.33%**，全系保持率 **101%–111%**。 | [权重](#domain-mix-16in1) · [🤗 HF](https://huggingface.co/collections/inclusionAI/uni-merge) |
| **`2026-12`** | ![Models](https://img.shields.io/badge/Models-0284c7?style=flat-square&logo=huggingface&logoColor=white) | ✨ **General-10in1（`2B/4B/9B`）** — 5 LLM + 5 MLLM 通用专家；9B 吸收率 **102.71%**，16K 推理 **69.73%**。 | [权重](#general-10in1) · [🤗 HF](https://huggingface.co/collections/inclusionAI/uni-merge) |
| **`2026-12`** | ![Method](https://img.shields.io/badge/Method-7c3aed?style=flat-square) | 🔬 **CalibFlow** — 自研旗舰免训练谱流，融合通用锚点（`λ_gen`）与两轮平滑 IRLS。 | [矩阵](#methods) · [⚡ CLI](#example-2-calibflow-with-a-general-anchor) |
| **`2026-12`** | ![Method](https://img.shields.io/badge/Method-4f46e5?style=flat-square) | 🧭 **CADS-Flow** — 自研轻量双子空间谱流，仅需 `16–256` 条专家校准样本即可融合。 | [矩阵](#methods) · [⚡ CLI](#example-1-cads-flow-10-in-1-general-merge) |
| **`2026-12`** | ![Toolkit](https://img.shields.io/badge/Toolkit-334155?style=flat-square&logo=github&logoColor=white) | 🧰 **Uni-merge 工具箱** — 开源 LLM + MLLM 免训练融合框架，集成 **17 种基线**与严格权重审计。 | [🌐 主页](https://www.inclusion-ai.org/Uni-merge/) · [🔧 安装](#installation) |

<a id="capabilities"></a>
## ✨ 核心能力

Uni-merge 提供以下核心能力：

- **17 种融合基线**：以自研 **CADS-Flow**（专家校准轻量版）与 **CalibFlow**（通用锚点完整版）为核心，同时集成 ModuleFit、WUDI、RegMean++、OptMerge、Expert Merging++ 等主流基线。
- **声明式参数范围**：内置 `with-vision` 与 `without-vision` 预设，支持按算法独立声明张量融合策略。
- **跨模态视觉隔离**：通过 `--visual-policy` 精确控制哪些专家参与视觉编码器与投影层融合，避免纯文本专家稀释视觉能力。
- **无答案校准机制**：仅使用系统指令、首轮用户提示词与图像计算激活统计，确定性采样，杜绝参考答案过拟合与评测集泄漏。
- **严格工程审计**：自动校验 `safetensors` 张量清单、分词器契约、同源架构兼容性及导出文件校验和。
- **多 GPU 并行**：按后端特点支持专家级、算子级或分层级多卡并行加速。

<a id="models"></a>
## 📦 已发布开源模型

> [!TIP]
> **两个系列如何选择？** 如需覆盖最广的通用 + 垂直场景（10 通用 + 6 医疗/电商/具身空间/多语言专家），请选择 **[Domain-Mix 16-in-1](#domain-mix-16in1)**；如需极致通用能力与深度推理（9B 16K 思考推理 `69.73%`、4B 通用保持率 `113.73%`），请选择 **[General-10in1](#general-10in1)**。

<a id="domain-mix-16in1"></a>
### 🚀 UniMerge Domain-Mix 16-in-1 系列（旗舰 · 通用 + 垂类）

**Domain-Mix 16-in-1** 是我们的免训练通用+垂类旗舰系列，融合 10 个通用专家与 6 个垂直专家（涵盖医疗、电商、具身空间与多语言任务）。`9B` 整体专家吸收率达 **99.33%**（四象限均在 `98.76%–100.19%`），全规模 Common-8 通用保持率均高于 **101%**。

| 模型 | 基座 | 融合算法 | Common-8 通用保持率 | LLM 通用 | LLM 垂类 | MLLM 通用 | MLLM 垂类 | 整体吸收率 | 16K 推理三榜均分 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [UniMerge 9B DomainMix-16in1](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-9B-DomainMix-16in1) | Qwen3.5-9B | CalibFlow (λ_gen=1.0, 2-Pass) | 101.15% | 99.73% | 100.19% | 98.76% | 98.92% | 99.33% | 59.63% |
| [UniMerge 4B DomainMix-16in1](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-4B-DomainMix-16in1) | Qwen3.5-4B | CADS-Flow | 110.62% | 94.11% | 106.71% | 94.77% | 105.66% | 98.35% | 54.30% |
| [UniMerge 2B DomainMix-16in1](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-2B-DomainMix-16in1) | Qwen3.5-2B | ModuleFit | 105.48% | 91.52% | 90.37% | 78.18% | 98.90% | 91.47% | 30.91% |

注：Chinese-EcomQA 归入 MLLM 垂类评测统计。

协议说明：`9B` 与 `2B` 采用 Apache-2.0 发布；其中 `9B` 包含采用 CC-BY-4.0 协议的 `McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1`。`4B` 模型因包含上游 `llamaindex/OCRia-1`（采用 Modified OpenRAIL-M 协议，限制上年度营收或累计融资超过 200 万美元的机构用于非研究商业用途，并禁止用于竞品服务，相关使用限制由衍生权重继承）而标注为 `license: other`，同时包含采用 CC-BY-4.0 协议的 `McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1`（完整上游条款与署名请见各模型卡）。

<a id="general-10in1"></a>
### ✨ UniMerge General-10in1 系列（推荐 · 纯净通用）

**General-10in1** 通过 `CADS-Flow` 融合经精选的 10 个通用专家（5 LLM + 5 MLLM），`9B` 整体专家吸收率达 **102.71%**、16K 推理均分达 **69.73%**，`4B` Common-8 通用保持率达 **113.73%**。

| 模型 | 基座 | Common-8 通用保持率 | LLM 专家吸收率 | MLLM 专家吸收率 | 整体吸收率 | 16K 推理三榜均分 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| [UniMerge 9B](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-9B-General-10in1) | Qwen3.5-9B | 101.62% | 108.81% | 98.64% | 102.71% | 69.73% |
| [UniMerge 4B](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-4B-General-10in1) | Qwen3.5-4B | 113.73% | 94.92% | 96.03% | 95.47% | 57.06% |
| [UniMerge 2B](https://huggingface.co/inclusionAI/UniMerge-Qwen3.5-2B-General-10in1) | Qwen3.5-2B | 104.91% | 94.76% | 90.64% | 93.39% | 40.04% |

协议说明：`9B` 与 `2B` 采用 Apache-2.0 发布；`4B` 因包含上游 `llamaindex/OCRia-1`（Modified OpenRAIL-M，详见模型卡）而标注为 `license: other`。

通用保持率与专家吸收率均为相对比值指标，高于 100% 表示超越对应参考基准。16K 推理列报告模型在 16K 思考预算下三项推理基准的绝对平均分。

<a id="methods"></a>
## 🧠 支持的 17 种融合基线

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
| SMB | `modulefit` | `module-fit` | 256 | 线性层、注意力、FFN 与整块分层拟合（FP64 求解）。 |
| SMB | **`cads-flow`** | `cads`, `cads-step1` | 16–256（默认 256） | 单轮冲突感知双子空间谱流（仅需专家校准数据）。 |
| SMB | **`cads-flow-irls`** | `cads-irls` | 16–256（默认 256） | 带功能残差重加权的两轮谱流变体。 |
| SMB | **`calibflow`** | `cads-flow-v2` | 16–256（默认 256） | 通用锚点正则化（`λ_gen`）+ 冻结基座载体 + 两轮平滑 `smooth_tanh` IRLS。 |
| EMPP | `expert-merging-plus` | `empp`, `em++`, `expert-merging++` | 10 | 两阶段教师-学生隐状态与输出对齐融合。 |

**CalibFlow** 在 CADS-Flow 两轮谱流的基础上引入零目标通用锚点 Gram 正则项：首轮求解估计各专家的功能残差，随后通过有界平滑 `smooth_tanh` 权重执行二轮求解。冻结基座激活载体还支持在超参扫描时安全复用经过校验的 Gram 统计。`lambda_gen` 默认为 `0`，设为正值时需传入独立的通用锚点校准文件。

## 🗂️ 仓库目录结构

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
|   `-- without-vision/       # 17 套纯语言参数范围预设
|-- core/
|   |-- baseline.py           # 请求规划与后端调度
|   |-- parameter_scope.py    # 声明式参数张量选择器
|   `-- checkpoint_audit/     # Safetensors 与分词器严格审计
|-- docs/
|   |-- CALIBRATION_DATA.md   # 9 大领域公开校准集与私域数据准备指南
|   `-- index.html            # 中英双语项目主页与开源专家雷达
|-- scripts/
|   |-- prepare_calib.py      # 9 大领域无答案校准集自动构建与校验工具
|   |-- auto_merge.py         # 专家发现、协议审计、融合规划与执行器
|   |-- merge.py              # 统一融合命令行入口
|   |-- check_dependencies.py # 仓库结构与运行时依赖自检
|   `-- run_tests.py          # 统一单测入口
|-- skills/unimerge-auto-merge/SKILL.md  # 通用便携 Agent 技能
|-- tests/                    # 接口、求解器与生态集成测试
|-- README.md                 # 英文说明文档
|-- README_ZH.md              # 中文说明文档
|-- LEGAL.md
`-- LICENSE
```

<a id="installation"></a>
## 🔧 环境适配与安装自检

### 适配环境矩阵

| 组件 | 要求 / 推荐配置 | 说明 |
| :--- | :--- | :--- |
| **系统与 Python** | Linux（Ubuntu 20.04/22.04+），**Python 3.10–3.12**（推荐 `3.12`） | 标准 CUDA Linux 环境 |
| **PyTorch 与 CUDA** | **PyTorch `>= 2.4`** + **CUDA 12.1 / 12.4** | 先按本机驱动安装对应 CUDA 版 `torch`，后续安装依赖时保留已有 `torch` |
| **核心运行时** | **`transformers==5.5.4`**（见 `requirements.txt`） | 原生 `Qwen3_5ForConditionalGeneration` 必需（由 `check_dependencies.py` 强校验） |
| **支持架构** | **Qwen3.5 Dense（`2B / 4B / 9B`）** | 原生支持同基座 LLM 与 MLLM 混合融合 |
| **可选加速与部署** | `flash-linear-attention`（`fla`）、`vllm>=0.18.0` | `fla` 用于加速 Qwen3.5 Gated DeltaNet（跑 `ModuleFit` 强烈推荐）；`vllm` 用于合并后模型部署推理。`scripts/prepare_calib.py` 仅需 Python 标准库 + `Pillow`（无需额外安装 `datasets`）。 |

### 从零准备环境与自检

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

# （可选）安装 Qwen3.5 线性注意力加速库（ModuleFit 推荐）与 vLLM 推理服务
# pip install flash-linear-attention
# pip install "vllm>=0.18.0"

# 4. 执行包完整性校验、严格运行时自检与单元测试
python core/baseline.py verify-package
python scripts/check_dependencies.py --strict-runtime
python scripts/run_tests.py
```

`check_dependencies.py` 会校验全部 34 套基线/范围规划、Python 语法与运行时依赖（`--strict-runtime` 强制校验 `transformers==5.5.4` 与 `Qwen3_5ForConditionalGeneration`；在无 GPU 的本机仅做结构校验时可省略该参数）。可通过 `--report /abs/path/report.json` 指定报告路径，`run_tests.py --require-full` 可执行全量验证。

### 硬件显存与磁盘空间参考

| 算法家族 | 典型 GPU 显存参考（`2B / 4B / 9B`） | 磁盘与临时缓存建议 |
| :--- | :--- | :--- |
| **`WUDI` / `OptMerge`** *（免数据）* | 单卡 24 GB 可覆盖 `2B / 4B / 9B` | 预留约 `(K + 2) × 单模型大小`（存放 `K` 个专家、基座与导出权重） |
| **`CADS-Flow` / `CalibFlow`** *（推荐）* | `2B / 4B` 单卡 24 GB 可跑；`9B` 推荐单卡 40–80 GB 或多卡并行（`--gpus 0,1,2,3`），10–16 专家仅需数分钟 | 同上；若扫多组 `λ_gen` 开启 `--cads-gram-cache`，建议放在本地高速盘（如 `/tmp`）并在结束后清理 |
| **`ModuleFit`** *（分层拟合）* | 激活与求解显存开销较高，`9B` 推荐多卡 80 GB 级 GPU | 强烈建议安装 `flash-linear-attention` 加速 Qwen3.5 前向 |

> **常见避坑提示**：
> - 若报错无法导入 `Qwen3_5ForConditionalGeneration`，请检查 `python -c "import transformers; print(transformers.__version__)"` 是否严格为 **`5.5.4`**。
> - 首次接入新专家池时务必先追加 `--dry-run` 预检权重兼容性、视觉策略与校准集条数，确认无误后再正式上卡执行。

<a id="agent-auto-merge"></a>
## 🤖 一键 Agent 与 9 大领域校准流程（v1.1）

**开源权重 + 融合工具箱 + 专家校准数据（Agent 自动找数 / 自备数据）+ 一键融合 Agent**。你可以直接使用[已发布权重](#models)，也可以快速串联同源专家打造定制全能模型。校准流程通用于所有激活校准类算法（`CalibFlow`、`CADS-Flow`、`ModuleFit`、`RegMean++` 等）；免数据算法（`WUDI`、`OptMerge`）可直接跳过数据准备。

**1. 准备或自动获取无答案校准集。** 可直接一键拉取内置 9 大领域 + 混合通用锚点，也可通过 `--dataset ROLE=/abs/path.jsonl` 传入自备私域数据，或让 Agent 按[6 维专家选数协议](docs/CALIBRATION_DATA.md)为细分专家自动检索构建 `train`-only 公开数据集：

```bash
python scripts/prepare_calib.py --domains all --samples 256 --out ./calib_data
python scripts/prepare_calib.py --validate ./calib_data/*.jsonl --min-samples 256 --strict-answer-free
```

**2. 发现同源专家并自动审计上游协议。** 在真正下载权重或启动融合前，先自动审查推荐算法、角色映射、上游开源协议风险与下载命令：

```bash
python scripts/auto_merge.py discover --base Qwen3.5-9B --license-allow apache-2.0,mit --limit 5
python scripts/auto_merge.py plan --base Qwen/Qwen3.5-9B \
  --expert ocr=OpenTensorLab/Qwen3.5-9B-Signature --expert code=Tesslate/OmniCoder-9B \
  --calib-dir ./calib_data --gpus 0,1,2,3 --output ./outputs/merged/model --write-plan plan.md
```

权重下载到本地后，使用本地绝对路径再次执行 `plan`；附加 `--prepare-calib` 可自动补全缺失校准集，附加 `--run-dry-run` 可执行零显存预检，仅在显式传入 `--execute` 时才会启动实际融合。公开发布衍生权重前请务必核实上游再分发条款。

**3. 填空即跑的 Agent Prompt（支持 Antigravity / Claude Code / Codex / OpenClaw）。** 只需填入 `【】` 内的基座、专家定位重点（如文档 OCR、桌面 GUI 定位、代码）与数据方式，直接发给 Agent 即可自动按「模型卡溯源 → 细分重点对齐 → 模板/分辨率保真 → `train`-only 防泄漏 → 样本配比与通用锚点 → 协议与严格校验」6 个角度找齐数据并跑通预检：

```markdown
请严格遵循 Uni-merge 仓库中的 `skills/unimerge-auto-merge/SKILL.md` 与 `docs/CALIBRATION_DATA.md`：
- 共同基座 (Base)：`【Qwen/Qwen3.5-9B 或 /abs/path/to/base】`
- 目标专家与能力重点：
  1. `ocr` = `【HF 仓名或本地路径】`（重点：`【中英文高分文档/表格 OCR 解析】`）
  2. `gui` = `【HF 仓名或本地路径】`（重点：`【桌面与网页 GUI 元素点击定位】`）
  3. `code` = `【HF 仓名或本地路径】`（重点：`【Python/C++ 算法与代码编程】`）
- 数据方式：`【Agent 自动找公开 train 集 / 使用我提供的本地 ROLE=/abs/path.jsonl 其余自动补齐】`
- 算法与硬件：`【calibflow（推荐，λ_gen=1.0）/ cads-flow】`，单专家 `【16-256，默认 256】` 条，GPU `【0,1,2,3】`，输出 `【/abs/path/to/output/model】`

请完成专家画像与上游协议审计，按各专家重点构建严格无答案、防评测泄漏的 `train`-only 校准集（CalibFlow 同步准备 `general_anchor.jsonl`），输出《专家数据选型与防泄漏说明表》，运行 `prepare_calib.py --validate --strict-answer-free` 与 `merge.py --dry-run` 预检后暂停待我确认。
```

<a id="quick-start"></a>
## ⚡ 快速开始

请准备一个共享基座目录、至少两个互不相同的同源专家目录以及一个新的输出目录（均需使用**绝对路径**）。样本依赖类算法需为每个专家提供一份校准 JSONL 文件。建议首次运行附加 `--dry-run`，在不加载模型权重的情况下先检查范围配置与样本数量。

### 核心命令行参数

| 参数 | 说明 |
| :--- | :--- |
| `--baseline` | 必填，从上表选择融合算法名或别名。 |
| `--base` | 必填，共享基座模型的本地绝对路径。 |
| `--expert NAME=PATH` | 必填（至少传入两次），为每个专家指定唯一角色名与权重目录。 |
| `--dataset NAME=PATH`、`--data` | 样本依赖类算法所需，按角色名绑定对应校准 JSONL 文件。 |
| `--samples-per-expert N` | 覆盖默认的单专家校准样本数。 |
| `--parameter-scope` | 参数范围：`with-vision`（默认）、`without-vision` 或自定义范围目录/JSON 文件路径。 |
| `--visual-policy` | 视觉塔策略：`exclude_text_only`、`include_all`（别名 `weight_only`）或 `freeze_base`（别名 `freeze_vision`），适用于 RegMean++、ModuleFit 及 CADS/CalibFlow 系列。 |
| `--lambda-gen FLOAT` | CalibFlow 通用锚点正则强度（默认 `0`；搭配 `--general-data` 时推荐设为 `1.0`）。 |
| `--general-data PATH` | CalibFlow 通用锚点校准 JSONL 路径（当 `--lambda-gen > 0` 时必填）。 |
| `--general-samples N` | CalibFlow 通用锚点样本数（默认 `256`）。 |
| `--gpus` | 必填，以逗号分隔的物理 GPU 编号，例如 `0,1,2,3`。 |
| `--output` | 必填，融合后模型的全新输出绝对目录路径。 |
| `--dry-run` | 仅打印校验通过的请求与参数范围规划，不加载模型权重。 |

> 其余求解器超参数（提示词归一化 Gram 采集、两轮 `smooth_tanh` IRLS 调度、冻结基座载体、`role_hash` 确定性采样及可选 Gram 缓存等）均已内置调优默认值。执行 `python scripts/merge.py --help` 可查看全部进阶与研究消融参数。

在 `exclude_text_only` 策略下，仅包含有效图像校准样本的专家会参与视觉模块融合；若所有专家均无图像样本，视觉模块将直接沿用基座权重；若仅有一个多模态专家参与，ModuleFit 与 RegMean++ 会直接复用该专家的视觉权重。所有专家均参与语言主干融合。`include_all` 将所有专家纳入视觉权重池，而 `freeze_base` 则保持基座视觉塔不变。

<a id="example-1-cads-flow-10-in-1-general-merge"></a>
### 示例 1：CADS-Flow *（推荐 · 自研轻量单轮方案，10 合一通用融合）*

> **所需数据**：仅需各专家的**无答案验证 / 校准数据**（**`16–256` 条/专家**，默认 `256`——少量 `16` 条即可快速跑通或适配小数据垂类，多专家大池推荐 `192–256` 条）。您可以**人工提供**自有领域 JSONL 文件，或直接调用内置 **[Auto-Merge Agent](#agent-auto-merge)** / `scripts/prepare_calib.py` 按领域自动检索、收集并校验公开无答案样本。

参与融合的专家数量**不设上限（任意 `K ≥ 2` 个同基座专家均可）**，按需增减 `--expert` / `--dataset` 即可（下方以 10 专家 `General-10in1` 风格为例）。如需复现已发布的 `General-10in1` 权重，请提供对应的共享基座、10 个专家目录、各专家校准集与对应角色名（角色名决定默认采样种子），并传入 `--samples-per-expert 192`。

```bash
# Bash：将下方十个角色标签替换为实际专家角色名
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
### 示例 2：CalibFlow *（推荐旗舰 · 自研完整方案，专家数据 + 通用锚点）*

> **所需数据**：需要各专家的**无答案验证 / 校准数据**（**`16–256` 条/专家**，默认 `256`）**+ 通用域锚点数据**（`--general-data`，`16–256` 条，默认 `256`）；专家数量不限（`K ≥ 2`）。两者均支持**人工提供**，或通过内置 **[Auto-Merge Agent](#agent-auto-merge)** / `scripts/prepare_calib.py` 自动检索、收集并校验专家数据包与 `general_anchor.jsonl`。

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

**CalibFlow** 默认启用冻结基座激活载体与两轮 `smooth_tanh` IRLS，让通用校准集在不引入额外专家权重的情况下约束曲率、保护通用能力，是通用 + 多垂类大专家池（如 `Domain-Mix 16-in-1`）的首选旗舰方案。若需在同一组专家上扫描多个 `--lambda-gen` 取值，可额外传入 `--cads-gram-cache /abs/path/to/local-scratch` 复用已校验的 Gram 统计（单次融合无需开启）。

<a id="example-3-modulefit-baseline"></a>
### 示例 3：ModuleFit *（分层拟合对比基线）*

> **所需数据**：需要各专家的**无答案验证 / 校准数据**（默认 **256 条/专家**）。支持**人工提供**自有领域 JSONL 文件，或通过内置 **[Auto-Merge Agent](#agent-auto-merge)** / `scripts/prepare_calib.py` 自动检索与校验。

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

ModuleFit 作为分层线性、注意力、FFN 与 Block 级拟合的强对比基线提供。由于其显存占用与计算耗时显著高于闭式谱流方案，日常多专家融合建议优先选用自研的 **CADS-Flow**（示例 1）或 **CalibFlow**（示例 2）。

<a id="example-4-wudi-data-free"></a>
### 示例 4：WUDI *（免校准数据基线与纯语言范围）*

> **所需数据**：**无需任何验证 / 校准数据（Data-Free）**，直接基于专家权重差分完成融合。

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

将 `--baseline` 替换为 `optmerge` 并更换输出路径即可运行 OptMerge，二者均无需校准数据。`without-vision` 范围会完整保留基座视觉编码器与投影层，仅在语言模型参数上应用融合算法。

### 校准数据格式说明

每个校准文件为 UTF-8 编码的 JSONL 文件，每行一条 JSON 记录，支持纯文本问答、带本地绝对图像路径的多模态问答，以及对话格式：

```jsonl
{"question": "Explain how binary search works.", "images": []}
{"question": "<image>\nWhat does this chart show?", "images": ["/abs/path/to/chart.png"]}
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "<image>\nRead the text in this image."}], "images": ["/abs/path/to/document.png"]}
```

问答记录也兼容 `query` 字段。若提示词中包含 `<image>` 占位符，其数量必须与 `images` 列表长度严格一致。解析器仅消费可选 `system` 指令、首轮用户输入和图像，自动忽略助手回复及 `answer`、`response` 等参考字段。请为每个专家（及 CalibFlow 通用锚点）提供不少于目标预算的有效去重样本，校准过程默认以随机种子 `42` 执行确定性无放回采样。

### 自定义参数范围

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
  --base /abs/path/to/Qwen3.5-9B-Base \
  --baseline calibflow \
  --parameter-scope without-vision \
  --output /abs/path/to/scope-manifest.json
```

## 📑 产出文件说明

融合成功后会生成标准 Hugging Face 兼容权重目录，包含 `safetensors` 权重文件（必要时附带分片索引 `model.safetensors.index.json`）以及基座的模型、分词器与处理器配置文件，可直接用于下游推理与评测框架加载。

启动器会在 `<output-parent>/records/merge-<baseline>-*/`（或环境变量 `MERGE_RECORDS_ROOT` 指定路径）下留存审计与运行记录，包含请求参数、解析配置、运行日志、校准采样记录、交付回执 `DELIVERY.json` 与完成标记 `COMPLETE.json`。逐块 SMB 求解器还会额外导出 `merge_manifest.json`，记录逐张量融合动作、校准角色参与情况、数值诊断与文件校验和（CalibFlow 同时记录通用锚点、重加权诊断与 Gram 缓存命中信息）。

## 🙏 致谢

Uni-merge 建立在模型融合领域的前沿研究及开源 PyTorch、Hugging Face Transformers、Safetensors 与 Qwen 生态之上。衷心感谢所有被集成算法与开源专家模型的原作者。各基线的原始论文与上游出处均记录在对应后端的 `UPSTREAM.json` 文件中。

## 📄 开源协议

Uni-merge 工具包基于 [Apache License 2.0](LICENSE) 协议开源。配套法律声明请参阅 [LEGAL.md](LEGAL.md)。
