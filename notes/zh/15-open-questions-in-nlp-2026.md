# NLP 2026 开放前沿：长程强化学习、合成数据与预训练 RL（RLP）

**CS224N Winter 2026 · Part IV（前沿专题与特邀讲座）** · [English](../en/15-open-questions-in-nlp-2026.md)  
[官方幻灯片：L19 2026 开放问题](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture19-open-questions.pdf) · [课程录像：Spr24 L18](https://www.youtube.com/watch?v=NxH0Y78xcF4)

前置复习：[解码策略与推理 I](10-decoding-and-reasoning-rl.md)、[推理 II：系统架构与测试时扩展](11-reasoning-systems-long-context-and-test-time-compute.md)。

> **核心主旨：** 随着高质量互联网语料见顶，*“蛮力堆规模的时代已经结束，智慧扩展（Smart Scaling）的时代正在开启”*——通过**动态控熵的长程强化学习（ProRL）**、**梯度空间多样化合成数据（Prismatic Synthesis）**以及把思考内嵌进预训练的 **RLP**，小尺寸开源模型正突破经典缩放定律天花板。

## 从蛮力扩展走向智慧扩展

公开互联网文本总量有限且已近耗尽。呼应 Ilya Sutskever 在 NeurIPS 2024 的判断，Lecture 19 提出超越蛮力预训练的三条核心杠杆，使**更小、更开放的模型**实现跨级跃迁：
1. **从有限数据中更高效地学习**（创新训练目标与架构）；
2. **合成超越静态互联网分布的高多样性数据**；
3. **通过持续探索与测试时计算推理至训练分布之外**。

## 1. ProRL：长程强化学习真正拓宽推理边界（NeurIPS 2025）

此前有研究质疑 RLVR 只提高了 Pass@1 却拉低了 Pass@$K$，认为 RL 无法发现基座模型之外的新能力。**ProRL**（NVIDIA / NeurIPS 2025）证明那一结论只适用于*短程、过早熵坍缩*的 RL，而非**长程稳熵强化学习**：

- **基于 DAPO 的动态控熵：** 固定 $\epsilon_{\mathrm{low}}=0.2$ 并随训练熵趋势动态调节 $\epsilon_{\mathrm{high}}$，在保留负优势压制（利用）的同时阻止熵坍缩（持续探索）。
- **周期性重置参考策略：** 当 KL 散度过高时定期重置 $\pi_{\mathrm{ref}}$，打破锚定天花板；前期将回复限长 $\le 8\text{K}$ 提速训练，末阶段再放开长上下文。
- **实证突破：** 在仅 **1.5B** 参数的 `Nemotron-Reasoning-1.5B` 上，ProRL 使 **Pass@1 与 Pass@16 同步呈对数线性攀升**，在数学、代码、STEM 与 Reasoning Gym 分布外任务上追平乃至超越 **$4.5\times$ 更大的 DeepSeek-R1-7B**。

![左：ProRL 通过动态控熵与定期重置参考策略同步拓宽 Pass@1 与 Pass@16 边界，对比朴素 RLVR 的熵坍缩。右：RLP（ICLR 2026）用无验证器信息增益奖励将潜思考探索直接前置至预训练阶段。](../figures/open-questions-2026-rlp.png)

*基于 CS224N Winter 2026 Lecture 19（Yejin Choi）的示意图；原创绘制。*

## 2. Prismatic Synthesis：梯度空间多样化合成数据（NeurIPS 2025）

朴素合成数据易陷**模式坍缩**且高度依赖超大闭源教师模型。**Prismatic Synthesis** 将多样性度量从表面文本搬进了**梯度空间**：
- 对每条候选推理样本 $(x,y)$，用小参考模型计算损失梯度 $\nabla_\theta\log P(y\mid x)$ 并经 **Rademacher 随机投影**降维至 1024 维——精准表征从输入到输出的*函数级推理映射*而非浅层词面差异。
- 以梯度嵌入上的 **G-Vendi Score** 衡量集合多样性，该指标高度预测分布外泛化能力。
- 用中等教师（`R1-32B`）过采样，结合多数投票质量过滤与梯度多样性筛选，零人工标注训出的 **PrismMath-7B** 击败了依赖 **$20\times$ 更大教师** 的 `OpenThinker2-7B` 与 `R1-distill-7B`。

## 3. RLP：将强化学习作为预训练目标（ICLR 2026）

传统流程把推理当作事后补丁（预训练 $\to$ SFT $\to$ RLVR）。**前置推理（Front-Loading Reasoning，ICLR 2026）**发现，在预训练期注入多样推理数据能建立后训练 SFT 翻倍也无法追平的基础优势（基座平均 +16%）。

**RLP（Reinforcement as a Pretraining Objective）**更进一步——在普通原始网页文本上无需任何外部验证器，直接将**探索性思维链变成预训练核心目标**：
1. 预测下一 token $x_t$ 前，先由策略采样一段潜思考 $c_t$（`<think>...</think>`）；
2. 以慢更新 **EMA“不思考”教师** $\bar p_\phi$（$\phi\leftarrow\tau\phi+(1-\tau)\theta,\;\tau=0.999$）为基线，按**信息增益**给思考打分：

$$
\boxed{r(c_t) = \log p_\theta(x_t \mid x_{<t}, c_t) - \log \bar p_\phi(x_t \mid x_{<t})}
$$

3. 仅在思考 token 上执行 GRPO 风格的组内相对优势裁剪更新。

| 维度 | 传统预训练（NTP） | 后训练 RLVR | RLP（预训练强化学习） |
| --- | --- | --- | --- |
| **奖励 / 监督信号** | 稠密下一词交叉熵 | 稀疏结果验证器（限于数理/代码） | **稠密、无验证器**的逐位信息增益（适用任意纯文本） |
| **推理角色** | 隐式模式补全 | 事后外挂补丁 | 从预训练起即为显式探索动作 |
| **增益与复利效应** | 基线 | 受限于基座固有认知习惯 | **较基座 +19% / 同算力较续训 CPT +14%**；经 SFT+RLVR 后优势继续复利放大 |

在 **12B** 规模上，RLP 少看 **200B token**（算力对齐）仍斩获 **+35% 平均推理提升**，且在同等后训练后依然稳压多看 200B token 的完整基座。

## 核心洞察

- **算法与数据几何足以跨越 $4\text{–}20\times$ 参数鸿沟：** ProRL（1.5B 对标 7B）、Prismatic Synthesis（32B 教师胜过 671B 蒸馏基线）与 RLP（同算力大幅击败常规续训）证明，“怎么花算力”如今远比“堆多少算力”更具杠杆效应。
- **RL 是隐式合成数据，而预训练正走向强化学习化：** 打破预训练与后训练的硬边界（RLP + 前置推理），是从有限人类语料中压榨单位 token 最大智能密度的必然方向。
- **直通 AI Infra 新前沿（衔接 CS336 与异构存储研究）：** 当预训练本身从静态串行 NTP 演进为 **RLP、ProRL 与长思维链探索**时，预训练也变成了高频采样与海量 KV Cache 主导的动态负载——推理/训练一体化调度、前缀 KV 共享与 HBM–HBF–DRAM–NVMe 异构内存存储栈将成为下一代 NLP 的核心底座。

*基于 CS224N Winter 2026 官方幻灯片（Lecture 19，Yejin Choi）与 Stanford Online Spring 2024 公开录像（Lecture 18）整理。*
