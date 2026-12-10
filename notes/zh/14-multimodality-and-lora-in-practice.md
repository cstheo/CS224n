# 多模态基础模型与“无悔 LoRA”实战规律

**CS224N Winter 2026 · Part IV（前沿专题与特邀讲座）** · [English](../en/14-multimodality-and-lora-in-practice.md)  
[课程主页：L17 与 L18 参考文献](https://web.stanford.edu/class/cs224n/) · [课程录像：2023 L16 多模态（Douwe Kiela）](https://www.youtube.com/watch?v=5vfIT5LOkR0)

前置复习：[高效适配：提示工程、LoRA 与 PEFT](07-prompting-and-peft.md)、[预训练：架构范式与缩放定律](05-pretraining-scaling-and-data.md)。

> **核心主旨：** 统一多模态架构正从冻结视觉编码器的后期融合走向**早期离散词元融合（Chameleon）**、**自回归–扩散混合建模（Transfusion）**与**模态稀疏塔（Mixture-of-Transformers）**；而在微调侧，**LoRA Without Regret** 揭示只要覆盖全部层并将学习率放大约 $10\times$，低秩适配即可在 SFT 与 RL 中无损追平全量微调。

## 统一多模态基础模型（Luke Zettlemoyer, L17）

如何用单一基础模型同时感知并交错生成文本、图像与视觉推理草图？Lecture 17 推荐文献勾勒出清晰的四代架构演进：

| 架构范式 | 代表工作 | 核心机制 | 关键权衡 |
| --- | --- | --- | --- |
| **后期融合（Late Fusion）** | LLaVA、Flamingo | 冻结视觉编码器（CLIP/SigLIP）$\to$ 线性投影器 $\to$ LLM | 训练廉价；无法原生生图，且理解上限受冻结视觉特征制约 |
| **早期离散融合（Early Fusion）** | **Chameleon**（2024） | 用 VQ-VAE 将图像量化为离散 token，与文本 BPE 混排进同一因果 Transformer | 统一为纯下一词预测目标；离散量化损失细粒度画质，且极依赖 **QK-Norm** 稳训 |
| **自回归 + 扩散统一** | **Transfusion**（2024） | 单一 Transformer 对文本做**因果交叉熵**、对连续图像块做**块内双向扩散去噪** | 在单一主干上同时追平纯扩散图像质量与纯 LLM 文本质量 |
| **模态稀疏塔** | **Mixture-of-Transformers（MoT）**、**LMFusion**（2024） | 按模态解耦非嵌入参数（FFN、QKV、LayerNorm），仅共享**跨模态全局自注意力** | 达到同等损失仅需约 **50% 预训练 FLOPs**，同时保留完整跨模态融合能力 |

- **视觉思维链（Visual Sketchpad，2024）：** 赋予多模态智能体在交互式画板上画辅助线、裁剪放大与绘图的能力，把文本 CoT 延伸至几何与空间视觉推理。

![左：从后期融合视觉适配器到 Chameleon 早期离散融合与 Transfusion / MoT 统一多模态架构的演进。右：John Schulman“无悔 LoRA”法则——全层覆盖 + 约 10× 学习率放大追平全量微调。](../figures/multimodal-and-lora-scaling.png)

*基于 Lecture 17 参考文献与 John Schulman Lecture 18 的示意图；原创绘制。*

## Tinker 与“无悔 LoRA”（John Schulman, L18）

业界曾普遍误以为 LoRA 只是迫于显存不足的折中方案，效果必然落后于**全量微调（Full FT）**。John Schulman（Thinking Machines **Tinker** 平台 / *"LoRA Without Regret"*）系统定位了 LoRA 追平全量微调的精确条件与常见误区：

1. **覆盖全部线性层（尤其是 MLP），而非仅给 Attention $Q,V$ 加 LoRA：** 早期默认配置只改注意力投影，漏掉了承载绝大多数知识与行为变换的 MLP 层。只要把 LoRA 挂到**全部 MLP + Attention 矩阵**，即便中等秩 $r$ 也能追平全量微调。
2. **学习率需比全量微调高约 $10\times$：** 由于低秩乘积 $BA$ 的初始范数与梯度尺度远小于稠密矩阵，照搬 Full FT 学习率会造成严重欠训练。跨模型尺寸实测表明，LoRA 最优学习率稳定落在 Full FT 最优学习率的 **$\sim 10\times$** 附近（在合理 $\alpha/r$ 缩放下对秩 $r$ 不敏感）。
3. **容量法则 —— 秩 $r$ 与数据集信息量匹配：** 只要 LoRA 的可训练参数容量超过微调数据集携带的**信息总量**，即可无损匹配 Full FT：
   - **常规 SFT 与强化学习（RL / RLVR）：** 每条 RL 轨迹仅提供极少比特的结果反馈（$O(1)$ bit/rollout），因此**极低秩（$r=8\text{–}32$）在 RL 中几乎与全量微调完全等价**，使 LoRA 成为 Tinker 这类大规模多租户 RL 平台的理想原语。
   - **海量持续预训练（数十亿级 token）：** 数据信息量远超低秩容量，此时 LoRA 会早于 Full FT 饱和，除非按比例提高秩 $r$。
4. **算力与批大小特性：** LoRA 省去全量优化器状态显存，反向传播 FLOPs 仅为全量微调的约 $2/3$，但在超大 batch size 下略微更敏感。

## 核心洞察

- **统一多模态走向“混合目标 + 模态稀疏参数”：** 强把连续视觉信号塞进离散词表会牺牲画质，而 **Transfusion**（文本 NTP + 图像扩散）与 **MoT**（模态专用 FFN/QKV 塔 + 共享全局注意力）尊重各模态物理特性，兼得质量与算力效率。
- **RL 的低信息密度使 LoRA 成为一等系统原语：** 可验证 RL 每步传入的信息量远小于预训练，低秩更新既不损上限，又成倍削减显存与多作业隔离成本。
- **对 AI 训练与存储系统的直接红利：** 仅数十 MB 的 LoRA 权重增量（对比数十 GB 全量检查点）让 RL 推理集群与训练集群之间的**高速权重同步（PipelineRL / Tinker）**在 RDMA 网络与 NVMe 检查点落盘上轻盈数个数量级。

*基于 CS224N Winter 2026 特邀讲座 17（Luke Zettlemoyer 官方文献）、讲座 18（John Schulman）与 Stanford Online 2023 公开录像（Lecture 16）整理。*
