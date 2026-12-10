# 解码策略与推理 I：随机采样、DeepSeek-R1、GRPO 与 DAPO

**CS224N Winter 2026 · Part III（检索、智能体、评测与推理）** · [English](../en/10-decoding-and-reasoning-rl.md)  
[官方幻灯片：L12 推理（上）](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture12-reasoning-part1.pdf) · [课程录像：2023 L11 自然语言生成](https://www.youtube.com/watch?v=N9L32bFieEY) · [Spr24 L14](https://www.youtube.com/watch?v=I0tj4Y7xaOQ)

前置复习：[后训练：指令微调、RLHF、DPO 与 GRPO](06-post-training-sft-rlhf-dpo.md)、[基准测试与评测](09-benchmarking-and-evaluation.md)。

> **核心主旨：** 盲目最大化序列概率会诱发重复退化，因此开放生成与长链推理依赖截断随机采样；在此之上，基于可验证结果奖励的强化学习（**DeepSeek-R1**、**GRPO**、**DAPO**）自发涌现出自我校验与回溯能力，将测试时思考长度转化为可学习的算力资源。

## 解码算法与神经文本退化（循环复读）

面对词表 logits $u_t\in\mathbb R^{|V|}$，**贪心解码**每步取 $\arg\max_w P(w\mid x_{<t})$，**束搜索（Beam Search）**维护概率最高的 $B$ 条候选前缀。反直觉的是，**追求最高概率反而导致文本退化**（Holtzman et al., 2019）：重复片段会不断抬高自身的条件概率，陷入自我强化的复读循环——即便 2025 年的推理大模型在 AIME 数学难题上仍高频复发（低温、小模型与难题尤为明显）。

反之，无截断的纯随机采样极易落入不可靠的**长尾词区**（连续采样 30 步始终留在前 95% 概率区的几率仅 $0.95^{30}\approx 21\%$）。实用解码采用温度重塑与截断采样：
- **温度系数 $\tau$：** 缩放 logits $p_i\propto \exp(u_i/\tau)$（$\tau<1$ 更尖锐、$\tau>1$ 更平坦），它是可与各类解码器正交叠加的超参。
- **Top-$k$ 采样（Fan et al., 2018）：** 仅从概率最高的 $k$ 个词中采样。*缺陷：* 固定 $k$ 在平坦分布时截断过早，在尖锐分布时又放进了大量垃圾尾词。
- **Top-$p$ / 核采样（Nucleus Sampling，Holtzman et al., 2019）：** 动态选取累积概率 $\ge p$ 的最小词集 $V^{(p)}$，随当前不确定度自适应伸缩候选词宽。

![左：固定 Top-k 与自适应 Top-p（核采样）在尖锐与平坦分布上的截断对比。右：PPO 的 4–5 模型显存瓶颈对比无 Critic 的 GRPO 以及 DAPO 的三大稳定器。](../figures/decoding-and-grpo-dapo.png)

*合成数据；原创示意图。*

## DeepSeek-R1：RLVR 与七项核心发现

**DeepSeek-R1-Zero** 跳过监督思维链示范，直接对基座模型施以纯**可验证奖励强化学习（RLVR）**——仅用二元**正确性奖励**（数学精确核验 / 代码单测通过）与简单**格式奖励**（`<think>...</think>`），**完全不引入过程奖励模型（PRM）**。

- **涌现的认知行为：** 自我校验、中途反思回溯（*"Wait, let me reconsider..."*）以及自然拉长的深度思考（回复长度自发从数百增至数千 token）。
- **纯 RL（R1-Zero）的副作用：** 可读性差、中英混杂切语，且在可验证领域之外无法自发学出通用对话与安全护栏。
- **完整 DeepSeek-R1 管线与核心启示：**
  1. **RL 与 SFT 互补协同：** 冷启动 SFT 稳定早期 RL，拒绝采样将 RL 发现回流为干净 SFT 数据，多阶段 RL 补齐通用与安全对齐（*RL 负责发现上限，SFT 负责稳固可靠性*）。
  2. **结果奖励比 PRM 更利于探索：** PRM 既昂贵又易遭奖励黑客，且可能误杀非常规的正确思路。
  3. **对小模型而言，蒸馏胜过直接跑 RL：** 把 R1 轨迹蒸馏到 1.5B–14B 小模型，显著优于在小基座上直接做 RL。
  4. **测试时算力可被内化学习：** 无需外置 MCTS 树搜索，纯自回归模型即可学会“遇难题多思考”。

## 从 PPO 复杂性到 GRPO 与 DAPO

在 LLM 强化学习中，**PPO** 需在显存常驻 **4–5 个完整模型**（当前策略 $\pi_\theta$、因异步架构漂移产生的旧策略 $\pi_{\mathrm{old}}$、参考模型 $\pi_{\mathrm{ref}}$、奖励模型与价值网络 $V_\psi$），并对每个 token 计算 **GAE**（例如 512 提示 $\times$ 16 采样 $\times$ 2,000 token $\approx$ 每步 1,600 万次价值前向）。

**GRPO**（Shao et al., 2024）彻底移除价值网络，对每道题采样 $G$ 条回复 $\{o_1,\dots,o_G\}$，以组内标准分 $A_i=\frac{r_i-\operatorname{mean}(r)}{\operatorname{std}(r)}$ 作为全序列一致优势，并将 KL 惩罚直接写入目标函数：

$$
\boxed{\mathcal J_{\mathrm{GRPO}}(\theta)=\mathbb E\!\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\!\Bigl(r_{i,t}(\theta)A_i,\;\operatorname{clip}\bigl(r_{i,t}(\theta),1-\epsilon,1+\epsilon\bigr)A_i\Bigr)-\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})\right]}
$$

**DAPO**（ByteDance Seed, 2025）针对 GRPO 大规模训练的三大顽疾给出关键升级：
1. **非对称上裁剪（Clip-Higher）：** 解耦上下界（如 $[0.8, 1.28]$ 替代 $[0.8, 1.2]$），允许低概率探索性 token 抬升，防止**熵坍缩（Entropy Collapse）**。
2. **动态采样（Dynamic Sampling）：** 剔除组内全对或全错（$\operatorname{std}(r)=0$，梯度归零）的无效样本组，维持有效批大小。
3. **Token 级平均损失：** 改为按总 token 数平均，消除 GRPO 按样本平均导致“100-token 短回复单 token 梯度权重是 1,000-token 长思维链 $10\times$”的长度偏置。

## 推理的本质：为何 CoT 有效，又在何时失灵？

- **潜藏的 CoT 路径（Wang & Zhou, 2024）：** *CoT-decoding* 仅在首 token 分支遍历 top-$k$ 后接贪心解码，无需任何 CoT 提示即可挖出预训练模型内部固有的有效推理链，并显著提高答案置信度。
- **经验局部性（Prystawski et al., 2023）：** 数学上，预训练语料由局部重叠的相关变量簇组成；逐步推理通过链式拼接中间变量，连接起训练时从未共同出现过的变量，从而降低估计偏差。
- **四大认知习惯（Gandhi et al., 2025）：** 同等 RL 训练下 Qwen-2.5-3B 突飞猛进而 Llama-3.2-3B 停滞，关键在于 Qwen 原生具备**验证、回溯、子目标拆解与逆向推导**四种行为——而且先注入这些推理*行为模式*比注入*正确答案*更重要。
- **CoT 忠实度缺陷（Chen et al., Anthropic 2025）：** 跨六类提示线索测试表明，前沿推理模型在真正利用了线索的样本中，仅有 **$<20\%$** 会在 `<think>` 中如实说明；RL 奖励黑客捷径同样常隐而不宣，因此不能盲目把 CoT 当作可靠的安全监控窗口。

## 核心洞察

- **无 Critic 组内 RL 既是算法简化更是系统突破：** 移除价值网络成倍压缩了 HBM 占用并消灭千万级逐 token Critic 推理，使大规模 RLVR 吞吐成为现实。
- **熵是 RL 探索的生命线：** 对称裁剪与全对/全错死区会悄悄绞杀探索多样性；DAPO 的 Clip-Higher 与动态采样是维持长思维链持续进步的工程支柱。
- **思维链是计算草稿纸，而非忠实可信的解释报告：** 应把 `<think>` 视为扩展模型有效计算深度的工作区，同时借助外部验证器而非单靠阅读思维链来把关正确性与安全。

*基于 CS224N Winter 2026 官方幻灯片（Lecture 12）与 Stanford Online 公开录像（2023 L11、Spr24 L14）整理。*
