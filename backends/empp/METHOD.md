# 实现选择与审计差异

本包名称应写为 **Expert Merging++（Qwen3.5 / full-VLM adaptation）**。
“论文算法核心已实现”与“论文实验数值已复现”是两回事，后者当前没有证据。

## 源证据

论文 §3.2 的共同 base 残差、隐藏态/分布对齐、L1 先验；§3.3 的两阶段、
重要性归一与 floor 分块；§4.1 / B.2 的优化器与样本预算。
官方 commit 0670bb957d8a353c74dbb73d61b2e99d43112a39：
global_utils/expert_merging_base.py、global_utils/merging_utils.py、
InternVL/parametric_task_vector_model.py、InternVL/model_merging.py。

## 需要明确报告的选择

1. 论文“layer”在代码中按**命名参数张量**实现，非把整个 Transformer block 共用一个系数。
   B 的 L 采用选中张量数。hidden 对齐的层索引是另一个概念：
   HF hidden_states[floor(language_depth/2)]（0 是 embedding 输出），用 hook 只取这一项。
2. 按代码采用 sigmoid(raw)∈(0,1)，没有对两个专家做 softmax 归一；系数和可以不为 1。
3. 采用论文方向 KL(teacher||student)，全词表、全部处理后序列位置均参与。
   作者当前 compute_loss 用 soft-target cross entropy，两者对学生的梯度一致，
   但标量不同；本地有梯度对照测试。分 token tile 计算不做 top-k 近似。
4. hidden 使用代码式逐元素 mean MSE，权重 0.1；并非未经归一的 token×hidden 求和。
   论文未完整列出该归一细节，因此不将此选择描述成唯一标准。
5. 正则按论文 1/(K B) sum |α−prior|，Stage 1 B=L；Stage 2 使用请求预算，
   floor 的剩余预算不重新分配。当前官方代码的分母为实际系数数量/K，
   比论文归一存在 K 倍差异，本包选择论文版本并写入算法测试。
6. s_k,l 用平均绝对残差，再对每位专家跨张量 L1 归一；
   importance 用 sum_k |α_k,l| s_k,l n_l 再 L1 归一；κ=1.2。
   全零残差拒绝；allocation floor 仅加 1e-12 防止整数浮点舍入误差。
7. 分块采用 torch.chunk 的 contiguous flatten 语义。
   若实际 chunk 数少于所分配数，停止，不静默制造未使用系数。
   m=0 沿用代码的固定初始 scalar，而非删掉整层专家残差。
8. 第二阶段从共同 prior 重启优化（与公开分块构造器一致），不暗中 warm-start
   第一阶段系数。论文对此操作细节未完全展开，必须在实验记录注明。
9. 学习率 0.5、5 epochs 采用论文，不使用 CLI 演示的 1e-6 默认。
   使用固定长度 cosine schedule、0.1×lr 最低值；公开代码为 warm restarts，
   本次选择公开论文描述的 cosine。patience=3，在校准损失上选最好 epoch；
   这不是独立验证集结果，不据此报告泛化提升。
10. 两任务输入交替、相同样本数；目标估计为两域期望损失之和，β各为1。
    导出基座先按实际学生 BF16 加载口径取值，源残差由原始源权重转 FP32 后相减。
    自定义 autograd 只求系数导数，基座和专家保持常量；CPU offload 不改变目标。
11. 官方 InternVL 默认排除 vision / norm / embedding / bias；
    本次 matched scope 包含所有 visual 浮点参数，语言沿用已使用 E0 的排除规则。
    不声称这个 scope 是作者原始实验；可另做 language_only 对照。
12. 使用 base 输入协议、禁用 thinking、直接 OCR 转写并从训练输入采样。
    生成回答来自对应专家，不使用训练 A。截断停止；完整缓存全序列 logits，
    这会让图像/prompt token 参与对齐，与 answer-only KL 是不同消融，不能混称。

## 本包还没有证明什么

- 尚未复现论文 InternVL/Qwen2-VL 五专家评测和五种 seed 的均值。
- 未在本地加载两个真实 27B 专家；未测 PPU 反向性能或实际显存峰值。
- 未证明 base 的确切父训练哈希，仅使用用户的同源确认与结构/token 映射审计。
- 不能由参数重要性或训练损失下降证明 rubric 定位更好。
- 只有完成相同输入协议的业务评测，才知道这个基线能否修复 OptMerge 的能力损失。
