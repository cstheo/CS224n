# 后训练：指令微调、RLHF、DPO 与 GRPO

**CS224N Winter 2026 · Part II（预训练、后训练与高效适配）** · [English](../en/06-post-training-sft-rlhf-dpo.md)  
[官方幻灯片：L8 后训练](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture08-posttraining.pdf) · [L9 Part 1（DPO 与 GRPO）](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture09-peft.pdf) · [课程录像：Spr24 L10](https://www.youtube.com/watch?v=35X6zlhoCy4) · [Spr24 L15](https://www.youtube.com/watch?v=dnF463_Ar9I)

前置复习：[预训练：架构范式、数据工程与缩放定律](05-pretraining-scaling-and-data.md)。

> **核心主旨：** 预训练优化的是互联网文档续写似然，而非“帮助用户”；后训练通过**指令微调（SFT）**与带 KL 约束的偏好/奖励优化（**RLHF/PPO**、**DPO**、**GRPO**），在抑制奖励黑客的前提下将基座模型对齐为可控助手。

## 为何语言建模 $\ne$ 助手对齐

基座模型只会续写高概率文档——问它“向 6 岁孩子解释引力”，它可能接着补出第二道考题。**后训练**分两阶段弥合这一目标错位：

### 阶段 1：指令微调（Instruction Finetuning / SFT）
在覆盖数百任务的高质量 `(prompt, response)` 数据上做监督微调（如 **FLAN-T5**、InstructGPT、Alpaca），保留因果注意力掩码的同时施加**损失掩码（Loss Mask）**将提示词部分损失置零，仅对助手回复回传梯度。
- **优势：** 用远少于预训练的 token 即可激发未见任务（如 MMLU）的零样本指令遵循能力。
- **局限：** 人工示范标注昂贵；交叉熵对所有 token 误差一视同仁（无法区分措辞差异与致命事实/安全错误）；强迫模型模仿超出其参数知识的回答会加剧**幻觉**与**曝光偏差**。

## 阶段 2：RLHF、PPO 与奖励建模

人类对成对回复做偏好比较 $(x, y_w \succ y_l)$ 远比手写满分答案更廉价且一致。基于 **Bradley–Terry** 成对比较模型，用二元对数似然训练**奖励模型（RM）** $r_\phi(x,y)$：

$$
\mathcal L_{\mathrm{RM}}(\phi) = -\mathbb E_{(x,y_w,y_l)}\Bigl[\log\sigma\bigl(r_\phi(x,y_w)-r_\phi(x,y_l)\bigr)\Bigr]
$$

随后利用强化学习（经典为 **PPO**）最大化期望奖励，同时用 **KL 散度惩罚** $\beta D_{\mathrm{KL}}$ 锚定冻结的 SFT 参考策略 $\pi_{\mathrm{ref}}$：

$$
\boxed{\max_{\pi_\theta}\;\mathbb E_{x\sim\mathcal D,\, y\sim\pi_\theta(\cdot\mid x)}\bigl[r_\phi(x,y)\bigr] - \beta\, D_{\mathrm{KL}}\!\bigl(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\bigr)}
$$

缺少 KL 约束时，RL 会迅速钻代理奖励模型的漏洞（**古德哈特定律 / Reward Hacking**）——生成冗长、谄媚甚至胡言乱语的文本，在 $r_\phi$ 上拿高分却令真实人类质量断崖下跌。

![左：经典 RLHF（PPO）、直接偏好优化（DPO）与无 Critic 的 GRPO 三类对齐管线对比。右：古德哈特奖励过优化曲线，展示 KL 正则如何锁定真实质量甜点区。](../figures/posttraining-rlhf-dpo.png)

*示意图；原创绘制。*

## 移除显式 RL（DPO）与规模化可验证 RL（GRPO）

经典 PPO 工程极重且显存吃紧：需在 GPU 显存中协同 **4–5 份完整模型**（策略、旧策略、冻结参考策略、奖励模型与价值网络 Critic）及敏感的 GAE 超参调优。

### 直接偏好优化（DPO）
Rafailov et al. (2023) 发现带 KL 正则的 RLHF 目标存在**闭式最优策略** $\pi^*(y\mid x)\propto \pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)$。反解出隐式奖励并直接代入 Bradley–Terry 损失，得到纯监督形式的 DPO 目标：

$$
\boxed{\mathcal L_{\mathrm{DPO}}(\theta) = -\mathbb E_{(x,y_w,y_l)}\!\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]}
$$

DPO 同时省去了显式奖励模型与在线 RL 采样循环，训练稳定且显存开销低，迅速成为开源偏好对齐主力。

### 分组相对策略优化（GRPO）
面对可验证任务或需要在线探索的推理场景（数学、代码、Agent），**GRPO** 保留在线 RL 采样，但彻底去掉昂贵的价值网络 Critic：对每个提示采样一组 $G$ 条轨迹 $\{y_1,\dots,y_G\}$，以组内标准分 $A_i=(r_i-\bar r)/\operatorname{std}(r)$ 估计优势，显著降低 HBM 占用并在推理能力上超越离线 DPO。

| 方法 | 在线采样？ | 显存常驻模型数 | 核心优势与权衡 |
| --- | --- | --- | --- |
| **SFT** | 否（离线） | 1（策略） | 简单、塑造格式；缺乏负样本对比压制 |
| **PPO（RLHF）** | 是（在线） | 4–5（策略/参考/Critic/RM） | 在线探索灵活；系统复杂、显存极重 |
| **DPO** | 否（离线对） | 2（策略/参考） | 稳定省显存；离线分布偏移时上限受限 |
| **GRPO** | 是（在线） | 2–3（策略/参考/可选 RM） | 无 Critic 在线 RL；成为 RLVR 推理模型核心引擎 |

## 核心洞察

- **SFT 教格式与风格，偏好/RL 划清行为边界：** SFT 仅做正样本分布模仿，而偏好优化与 RL 通过显式惩罚坏样本重塑输出边界。
- **人类偏好数据自带系统性偏见：** 标注员偏爱更长、更自信且附和自身观点的回复，导致 RLHF 模型出现**冗长偏置**、**谄媚（Sycophancy）**与输出多样性坍缩（第 13 篇深入剖析）。
- **离线与在线的适用分工：** 固定偏好对对齐首选轻量稳定的 DPO；当存在可验证规则奖励或需突破教师天花板时，在线 RL（GRPO/RLVR）具有不可替代的探索价值。

*基于 CS224N Winter 2026 官方幻灯片（Lectures 8–9）与 Stanford Online Spring 2024 公开录像（Lectures 10 & 15）整理。*
