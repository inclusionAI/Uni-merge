# ESM / RegMean++ — 双专家 Qwen3.5 全 VLM 适配

目的：提供普通样本激活驱动的静态参数合并 baseline。阶段：外部 baseline；服务研究主旨：
与 rubric 引导的定位及合并比较，区分普通数据激活与 rubric 的增益。工程检查不是 E1/E2 证据。

## 来源与复现边界

固定仓库与 commit 见 `UPSTREAM.json`，参考代码和许可证位于 `reference/`。
数学算子独立实现，测试直接执行固定参考文件中的数学函数进行对照。
**这是 Qwen3.5 双专家、同范围适配，不是原论文分数复现，也不是官方原生 Qwen 支持。**

- ESM：[CVPR 2026 论文](https://arxiv.org/abs/2602.20208)、[官方仓库](https://github.com/kiddo127/ESM)。
  固定静态 ESM-ViT 路径；官方后续 Llama 路径改为仅正交化 U，不能混写成同一算法。本版不含 ESM++ 路由。
- RegMean++：[论文](https://arxiv.org/abs/2508.03121)、[官方仓库](https://github.com/nthehai01/RegMean-plusplus)。
  对应 TMLR 2026 / arXiv 2025，按 Transformer **block** 顺序，不是线性层逐个更新。

## 数据协议

ESM 默认 32 条/专家，共 64 条；RegMean++ 默认 256 条/专家，共 512 条。
两种默认配置先用同一 seed、同一完整流 reservoir 抽样、图片字节去重，得到各领域 256 条候选池；
ESM 使用其前 32 条，所以预算可比。来源是用户指定的感知 MCQ 和对抗 OCR **训练输入**。
只保留图片、问题、来源行号、哈希；不读取 assistant 答案，不生成教师回答，不用 rubric。
OCR 统一为直接转写指令，感知保留原 MCQ。所有模型使用 base 的 tokenizer/processor/template，
单样本、无 padding、无 KV cache、全部有效 prompt/image token；不按答案或模型表现挑样本。
max_pixels=1048576，max_input_tokens=2048；超限停止，不静默截断或换样本。
这是已有专家训练分布上的校准，不是独立泛化集；最终业务测试不能用于挑 alpha/scale。
本版超参数是预先固定的迁移初值，**没有重现原论文的 validation 调参预算**。

## ESM 算子

对每个专家及支持的 Linear：Δ=W_expert−W_base。原专家前缀和当前 block 产生 X；
利用 ΔO=XΔᵀ 的未中心化二阶矩取主方向 P，A=PᵀΔ。
固定参考代码实际上未减均值，故这里明确采用 uncentered ESD，不偷偷改为 centered PCA。
保留 k=min(floor(d_out/2), min(d_out,d_in), token_count)，矩形支撑秩上限是双专家 Qwen 适配。
高矩阵用 Δ=QR 和 R(XᵀX)Rᵀ 精确计算同一非零支撑子空间，避免 d_out² 特征矩阵；不是随机近似。
按参考实现应用任务范数平方缩放、特征值 0.15 次幂归一化、列范数平方缩放，
对拼接 P/A 做带平均奇异值幅度的 polar，重建乘 2；不是仅 PCA 后平均。
最后在“模态/模块类型/形状”相同组内做层间范数平方缩放；不会把视觉和语言不同宽度混在一组。
esm_scale=1.0 未调优。全零残差/无观察位移不创造任意方向；零任务不贡献因子。
以上支撑秩/分组/零值处理与官方 ViT 环境的差异均保留在配置和块诊断中。

## RegMean++ 算子和正确顺序

1. 选定范围初始化为专家均值；范围外保留 base。
2. 已合并前缀给出各领域当前 block 输入。
3. 把当前整个 block 换成对应原专家 block，分别采集其内部 Linear 输入 X_i；不更新当前 block 内的其他 Linear。
4. G_i=X_iᵀX_i/token_count；H_i=αG_i+(1−α)diag(G_i)，固定 α=0.3。
5. 解 (ΣH_i)W_mergedᵀ=ΣH_iW_iᵀ。使用 solve 而非显式逆；不偷偷加 ridge、不自动改 alpha。v0.1.1 保留 FP32 首选求解并增加下述同方程 FP64 数值回退。
6. 其他范围内权重均值、范围外 base；把算得权重舍入到 BF16 后推进下一 block。

所有任务均以自身 token 平均矩统计，任务权重相同。全任务都未观测到的输入坐标保持专家均值，
这是目标无约束坐标的显式数值补全；其余奇异/非有限解停止，不伪装为成功。
这不是拿原专家完整前缀的 Gram 做普通 RegMean，也不是拟合两个完整模型的交叉协方差。

### v0.1.1 数值诊断和固定输入迁移

统计与 A=ΣH_i、B=ΣH_iW_iᵀ 的组装仍为 FP32，与旧版一致。先运行原设备 FP32 solve 和相对残差检查。
失败时将这组已经组装好的 A/B 转为 CPU FP64；令 D=diag(A)^(1/2)，求解
`(D^-1 A D^-1)Y=D^-1 B`，再还原 `Wᵀ=D^-1 Y`。这是同一方程的变量替换，不是谱裁剪或新正则化目标。
FP64 解及其 FP32 舍入解均在 CPU FP64 上复核 `||AWᵀ−B||/max(||B||,1e-30) ≤ 5e-4`；
不满足则停止。原设备复核值仍记录，用于判断求解误差与残差计算误差。doctor 对维数≤2048的成功矩阵也做该对照；
更大成功矩阵只走原设备守卫，失败矩阵不受该维数限制。未给 BF16 导出增加新的残差保证。

逐矩阵日志记录 block/key、token 数、设备、解的相对差异、对角范围、对称误差和求解分支；
维数≤2048时记录条件数及均衡后条件数。更大矩阵跳过额外条件数 SVD，明确标注对角比不等于条件数。
若真实 Gram/目标非有限、两种精度仍未满足容差或发生 OOM，依然停止；不静默换数据、alpha、容差或设备内存策略。

本次迁移仅接受固定 v0.1.0 代码身份、alpha=0.3、256+256条已编码输入、尚未完成 doctor/合并的运行。
校验原 run/config/输入/图像/训练源及源权重哈希，在新运行逐字节复制配置与编码输入；不调用抽样或编码函数。
旧运行保持只读，新运行绑定新代码身份及数值策略，重新 doctor。迁移测试验证旧文件不变、512条输入逐文件一致；
本地数值测试含故障注入，不将其称为真实 PPU 根因复现。

## 全 VLM 范围与基座依赖

顺序：vision blocks → visual merger → language blocks（含 full/linear attention）。
两法都对范围内真实 `nn.Linear.weight` 使用算法。视觉 patch Conv、pos embedding、norm/bias、
语言线性注意力的非 Linear 张量等使用已声明的均值规则。
语言 embedding/lm_head/norm/bias 保持 base；MTP 15 张量从 base 原 dtype 复制、不参与推理。
因此**范围一致不等于每个张量都使用同一个矩阵算子**，`run.json` 逐张量列出 operator/mean_delta/copy_base。
ESM 算法依赖 base 求残差；RegMean++ 回归本身不需 base，当前部署依赖 base 提供 IO、范围外权重和 MTP。
用户已确认共同父基座，但精确训练父权重哈希仍待补；结构兼容不是同源证明。

## 工程/资源/恢复

一个进程使用一张明确指定的空闲卡；CPU-first 加载单个 BF16 工作模型，再移到设备，避开 PPU allocator warmup。
源参数按需读取；FP32 统计/SVD/首选 solve，RegMean++ 必要时同方程 CPU FP64 solve；无反向传播。需要至少 78 GiB 空闲显存、充足主机内存；
按 512×2048×5120 的当前层 CPU 缓存估计约 10 GiB，加模型和重放/统计临时内存，建议主机空闲至少 160 GiB。
磁盘预检 ESM 约 4×模型大小+8 GiB，RegMean++ 约 3×+8 GiB；文件系统 free 不替代用户 quota。
不写全层原始激活、教师 logits 或回答缓存；只存编码输入、不可变 block 权重/诊断、完整导出和哈希。
块边界恢复：校验来源/输入/代码/runtime/receipt；重建 RAM 前缀，继续未完成块。
RegMean++ 沿网络顺序执行，不能将依赖前缀的块独立乱序并行。统一入口传递全部 --gpus，按专家/矩阵并行同一层的统计和求解；每张卡持有完整模型并独立检查 78 GiB 空闲显存。单个矩阵保留原样本累加顺序；卡多于专家时拆矩阵 hooks、重复前向。RegMean++ 在推进之前把已合并块同步至所有模型副本。prepare/doctor/export/smoke 仍有串行阶段。
不假设旧 CUDA 1–15 仍空闲，不停止/修改 EM++，不删除旧目录，不升级 torch。

## 完成标准

prepare → doctor（三种模态各一块、每任务一输入）→ 所有 block → 导出/源哈希复查 → verify → 两领域真实图片前向。
`merged-model/_SUCCESS.json` 只表示工程导出；`DELIVERY.json` 表示可交用户业务评测。
不会声称已超过专家、已验证 rubric insight 或已完成 E2。未收到线上回执前仅是本地适配代码。

## CalibFlow

CalibFlow (`calibflow`, alias `cads-flow-v2`) extends CADS-Flow-IRLS with
an optional zero-target general-domain calibration Gram. The frozen Base is
the default activation carrier, and an explicit compatible carrier can be
selected with `--cads-anchor-model`. A positive `--lambda-gen` requires
`--general-data`. General inputs are sampled separately (256 by default),
and their curvature is added to the spectral flow Hessian without adding a
specialist update. The dimension-scaled horizon accounts for the effective
number of contributing experts and the general anchor strength.

The default two-pass solver uses a pilot residual estimate followed by
median/MAD-centered smooth-tanh reweighting (`gamma_max = log(1.26)`,
`tau = 2`, `min_scale = 0.25`). Hard clipping and no reweighting are
available as controls. With a frozen carrier, `--cads-gram-cache` can reuse
immutable, checksum-verified block statistics based on carrier weights,
encoded inputs, collection settings, and operator inventory. It stores no
raw hidden states. Cache statistics and general-anchor diagnostics are
recorded in the export manifest.

ModuleFit's category-balanced linear solver uses CPU FP64 for CUDA inputs
of width 10,000 or greater and retries a CUDA allocation failure on CPU
using the same FP64 equations. The result retains the original CPU BF16
export contract, and the caller installs it on the destination parameter.
