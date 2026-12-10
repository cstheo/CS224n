# 高效适配：提示工程、LoRA 与参数高效微调（PEFT）

**CS224N Winter 2026 · Part II（预训练、后训练与高效适配）** · [English](../en/07-prompting-and-peft.md)  
[官方幻灯片：L9 高效适配](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture09-peft.pdf) · [L10 Part 0（Adapter）](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf) · [课程录像：Spr24 L12](https://www.youtube.com/watch?v=UVX7SYGCKkA)

前置复习：[后训练：指令微调、RLHF、DPO 与 GRPO](06-post-training-sft-rlhf-dpo.md)。

> **核心主旨：** 大模型全量微调受制于优化器状态显存与每任务独立权重存储；**提示工程**通过上下文条件化实现零梯度适配，而 **PEFT（尤其 LoRA）**将权重更新约束在极小低秩子空间内，以几分之一显存与存储开销逼近全量微调效果。

## 零样本、少样本与思维链（CoT）提示

随着模型从 GPT-2 扩展到 GPT-3（175B），**上下文学习（ICL）**作为无需更新权重的适配范式涌现：在输入前拼接任务说明（**零样本**）或 $k$ 组示范样例（**少样本**），即可驱动冻结模型完成新任务。

- **思维链提示（CoT，Wei et al., 2022）：** 展示中间推理步骤——甚至零样本追加 *"Let's think step by step"*（Kojima et al., 2023）——在大规模模型上显著激发多步算术与符号推理。
- **纯提示方法的三大局限：**
  1. **上下文与算力开销：** 冗长少样本提示在每次请求都要消耗上下文窗口与 Prefill 算力。
  2. **高度脆弱：** 措辞、格式甚至示例排列顺序的微小改动都可能导致准确率大幅波动。
  3. **无法深度注入知识：** 提示无法吸收大规模私有语料，也难以系统性重塑输出分布。

## 参数高效微调（PEFT）：参数视角 vs. 功能视角

用 BF16 + AdamW 全量微调一个 7B 模型需 $\sim 14\,\text{GB}$ 权重、$\sim 14\,\text{GB}$ 梯度与 $\sim 56\,\text{GB}$ FP32 主权重及一二阶动量（$m,v$）——**不含激活值即高达 $\sim 84\,\text{GB}$**，且每个下游任务都需单独保存一份 14 GB 权重。**PEFT** 冻结预训练主干 $W_0$，仅更新 $<1\%$ 参数。

### 1. 稀疏子网与剪枝（参数视角）
受**彩票假说（Lottery Ticket Hypothesis）**启发，稀疏微调学习二值掩码或仅更新高敏感子集（如 BitFit 只调偏置、DiffPruning 学习稀疏 $\Delta W$）。但非结构化稀疏在通用稠密 GPU 核上难以兑现加速。

### 2. 低秩适配 —— LoRA（Hu et al., 2021）
基于“任务适配增量 $\Delta W\in\mathbb R^{d_{\text{out}}\times d_{\text{in}}}$ 具有极低**本征秩** $r\ll\min(d_{\text{in}},d_{\text{out}})$”的假设，LoRA 冻结 $W_0$ 并旁路注入低秩分解：

$$
\boxed{h = W_0 x + \frac{\alpha}{r} B A x,\qquad A\in\mathbb R^{r\times d_{\text{in}}},\; B\in\mathbb R^{d_{\text{out}}\times r}}
$$

- **零初始化保障：** $A\sim\mathcal N(0,\sigma^2)$ 且 $B=0$，确保第 0 步 $\Delta W=BA=0$，完全保留预训练初始行为。
- **零推理延迟开销：** 训练结束后可将 $W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$ 直接合并回基座权重，或在同一份冻结主干上按租户热切换数十 MB 级 $(A,B)$ 适配器。
- **QLoRA：** 将冻结基座 $W_0$ 量化为 4-bit NormalFloat（NF4）并反传至 BF16 LoRA 旁路，把 7B 训练显存从 $\sim 84\,\text{GB}$ 压至 **$<5\,\text{GB}$**（不含激活值）。

### 3. 瓶颈 Adapter 与前缀微调（功能视角）
- **Adapter（Houlsby et al., 2019）：** 在 Transformer 块内串行插入小型瓶颈 MLP（$d\to m\to d$ + 残差），模块化迁移强（如语言 Adapter），但因含非线性层无法合并进 $W_0$，会增加额外串行推理延迟。
- **Prefix / Prompt Tuning：** 在注意力层前置可训练的连续虚拟键值对（KV），参数极省，但挤占有效上下文长度且优化难度高于 LoRA。

![左：可零延迟合并的 LoRA 并行低秩分支与串行瓶颈 Adapter 对比。右：7B 模型全量微调、LoRA 与 QLoRA 的 GPU HBM 训练显存拆解。](../figures/peft-lora-adapters.png)

*原创示意图。*

| 方法 | 可训练参数占比 | 额外推理延迟 | 多租户部署特性 |
| --- | --- | --- | --- |
| **全量微调** | 100% | 无 | 每个任务一套完整大模型权重 |
| **LoRA / QLoRA** | 0.1%–2% | **无**（可合并 $W_0+BA$） | 单一冻结底座 + MB 级适配器热切换 |
| **瓶颈 Adapter** | 0.5%–5% | 增加串行 MLP 延迟 | 支持任务/语言适配器模块化组合 |
| **Prefix / Prompt Tuning** | <0.1% | 压缩可用上下文窗口 | 按请求拼接虚拟 KV 前缀 |

## 核心洞察

- **优化器状态而非权重本身才是训练显存大头：** 冻结 $W_0$ 省去了 99% 参数的 FP32 AdamW 动量与方差张量，在激活重计算之前即可把 HBM 占用压低 $5\times$（LoRA）至 $15\times$ 以上（QLoRA）。
- **LoRA 塑造了多租户推理引擎架构：** 现代框架（vLLM / SGLang 的 Punica/S-LoRA 算子）可在单卡一份 $W_0$ 上同时批处理上百个不同用户的 LoRA 适配器请求。
- **实战要点（第 14 篇 John Schulman 专题展开）：** LoRA 若想在后训练与 RL 中无损追平全量微调，必须覆盖**全部线性层（MLP + Attention）**并采用比全量微调高约 **$10\times$ 的学习率**。

*基于 CS224N Winter 2026 官方幻灯片（Lectures 9–10）与 Stanford Online Spring 2024 公开录像（Lecture 12）整理。*
