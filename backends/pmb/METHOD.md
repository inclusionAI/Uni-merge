# SVC → CSP → PoE-EBM：Qwen 全 VLM 静态基线适配

目的：区分 rubric 定位指导合并的收益与谱校准、base 保护、鲁棒聚合的收益。
阶段：baseline；代码、内核对齐及 smoke 都不证明 E1 insight 或 E2 业务优势。
定义 B 为基座，Δ_i=E_i−B。输出 B+λD，计算 FP32，浮点输出 BF16。

## 统一范围与 I/O

延续已实现 E0/EM++ 的 `e0_full_vlm_matched` 范围：语言分支不选名含
`lm_head|norm|embed_tokens|bias` 的参数；visual encoder 和 visual merger 全部浮点参数入选。
MTP 原 dtype 复制 base；其他未入选参数复制 base（浮点统一 BF16，故不声称与 FP32 源逐字节相等）。
未入选但变化的参数逐张量记录。2D 走各矩阵算子，其他入选维度用均值残差，统一乘 λ。
不把卷积核自动展平、不做隐藏转置。此范围是本项目的公平控制，不是所有原论文的参数范围。
复用 base tokenizer/processor/template/generation 配置；不宣称三个模型原生 I/O 等价。
兼容检查继承已审计的 Qwen3.5 注册规则；训练任务记录与父权重哈希仍待补。

## SVC：TA+SVC-Qwen-adapted

D=c Σ_i Δ_i。先 SVD D=U diag(σ) Vᵀ，再计算 a_i=uᵀΔ_i、a_m=uᵀD，
s_i=〈a_m,a_i〉/max(‖a_i‖²,1e−12)，γ=K/Σ_i max(α,s_i)，D'=U diag(γσ)Vᵀ。
对应固定上游的 output-space、target=-1 分支，按奇异方向分片计算而不截断秩。
α=.5（两个专家的论文默认 1/K），c=1，λ=1；不是上游 CLI TA 隐含 c=.3 的完整命令复刻。
不自动重试加入噪声的 SVD；失败停止。零载体输出零。记录 γ 与谱变化。
首组控制 `ta` 与 `svc` 用同一 c、λ、scope。没有把旧 OptMerge 的低精度/已缩放导出误当成原始 D。

## CSP：TA+CSP-Qwen-adapted

B=U diag(σ)Vᵀ，D=cΣ_iΔ_i，D'=(I−U_rU_rᵀ)D(I−V_rV_rᵀ)。
对应官方 `outout` 分支，非 `D−P_U D P_V`。固定 r=1、c=1、λ=1 是首轮预登记工程配方，
不是在这对专家上验证过的最优值；原视觉入口的载体平均和缩放另有设置。
全零 B 没有唯一核心空间，显式采用恒等扩展；该退化边界不冒充官方输出。
记录基座保护能量比例、左右正交泄漏；`ta` 为匹配载体控制。选参必须新 run 且用隔离 D_search。

## PoE-EBM：Cauchy-mode-Qwen-rowblock-adapted

对每个行块 A_i=Δ_i[rows,:] 构造 G_i=A_i A_iᵀ，H=Σ_i α_i G_i+εI，b=Σ_i α_i G_i A_i。
初始 α_i=1，X=H⁻¹b。随后 α_i=1/(‖A_iᵀ(X−A_i)‖²_F+τ‖A_i‖²_F)，重复 Cholesky 解。
用完全等价的 Gram 二次型计算投影范数以避免 input_dim² 存储。浮点微小负二次型裁到 0。
每块最多 50 步、ε=.001、τ=1e−5、λ=1；收敛阈值 1e−5，保持官方达到阈值时返回前一迭代的约定。

**适配而非完整原设置复现：**官方 FFT 入口按输入宽度做方块、对部分层平均；Qwen 非方阵若机械套用
会遗漏余数行，甚至产生空块。这里用最多 256 行且保留全部列的块，最后不足整块也全部处理。
每块独立专家权重意味着改变了分组先验；不把它称为官方 Qwen 实验或直接 SOTA 排名。
零残差专家对块无信息，显式剔除（官方该情况会 0/0）；全部零返回零，记录数量。
非正定/非有限停止，不自动提高 ε、不悄悄降级平均。PoE 不是简单逐元素 Cauchy 中位数。

## 数据、证据和资源

这些固定配置的算子不读取训练/验证样本，不执行超参搜索；原论文可能用验证集选参。
`doctor` 只做真实权重的每族最大矩阵与一个非矩阵计算；不做业务推理。
`smoke` 用合成图像/文本回读已导出模型，仅检验加载与生成，不参与权重计算或调参。
导出每张量一个 safetensors 分片，合计一个模型的数据量；索引与成功标记最后生成。
逐张量哈希回执支持同代码/同配置恢复；不依赖已删除的 E0 产物。
多卡按矩阵分配，不增加方法随机性；并行数量可更改，运行版本与数学配置不可改。
业务评测须统一 B/P/O、full-VLM OptMerge、EM++ 和本包三项，并同时报告专长与通用保持。
默认配方不是方法最优性能上界；不许用已看过的测试分数调参后再当独立测试。


## OptMerge default updated 2026-11-05
The default now matches baseline-grounding1e6-20261031/bei2/optmerge_wudi2_parallel.py (merge job 352817031): raw-SVD targets, mean initialization, SGD lr=1e-4 momentum=0.9, 300 steps, rank=floor(min(shape)/N), BF16 task vectors and optimization, FP32 SVD/norms/loss-square, final_scale=1.0. This supersedes any Adam/SUM/0.1 description above. Other methods and historical job snapshots are unchanged.
