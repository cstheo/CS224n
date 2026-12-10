# 推理 II：投机解码、异步 RL、长上下文（RoPE）与测试时扩展

**CS224N Winter 2026 · Part III（检索、智能体、评测与推理）** · [English](../en/11-reasoning-systems-long-context-and-test-time-compute.md)  
[官方幻灯片：L13 推理（下）](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture13-reasoning-part2.pdf)

前置复习：[解码策略与推理 I](10-decoding-and-reasoning-rl.md)。

> **核心主旨：** 推理模型的规模化落地依赖四大系统与算法支柱：**投机解码**将带宽受限的逐词生成转化为并行批量校验；**异步 RL 与在策略蒸馏**化解采样吞吐与曝光偏差；**RoPE 频域扩展**支撑 100K–2M 长上下文；**测试时算力扩展**则用推理 FLOPs 置换模型参数规模。

## 投机解码（Speculative Decoding）：无损加速自回归推理

自回归解码每次仅吐出 1 个 token 却要全量搬运整张模型权重，GPU Tensor Core 大量空转。**投机解码**（Leviathan et al., 2022；Chen et al., 2023）抓住“多数 token 极易预测”的特性：由轻量**草稿器（Draft）**快速起草 $K$ 个候选 token $x_1,\dots,x_K$（概率 $p_i$），再让大**目标模型（Target）**通过**单次并行前向**同时验证全部 $K+1$ 个位置（得到目标概率 $q_i$）。

每个草稿 token 按概率 $\min\!\bigl(1,\, q_i(x_i)/p_i(x_i)\bigr)$ 接受；遇到首个拒绝位置时，从归一化残差分布 $\max(0,\, q_i - p_i)$ 重采样修正 token。依据拒绝采样定理，输出分布与**直接从目标模型采样数学完全等价**，实现 $2\text{–}3\times$ 零损加速。

| 现代投机解码演进 | 核心机制与硬件位置 | 最佳适用负载 |
| --- | --- | --- |
| **Draft–Target + 动态前瞻** | 独立小模型 + 基于置信度动态调节前瞻长度 $K$ | 通用推理服务 |
| **EAGLE-3** | 部署在 **GPU** 上的轻量 Transformer 头，读取目标模型**跨层融合隐特征**并生成动态草稿树 | 开放对话、创意写作与通用推理 |
| **Suffix Decoding**（Oliaro et al., 2025） | **无模型**后缀树运行在 **CPU**（$\sim 20\,\mu\text{s}$/token，零训练），复用提示与历史重复片段 | 代码生成、Agent 循环、RAG、SQL |

## 异步 RL 基础设施与在策略蒸馏（On-Policy Distillation）

- **在线 vs. 离线（Online/Offline）：** 训练期智能体能否与环境实时交互。**在策略 vs. 离策略（On-policy/Off-policy）：** 训练轨迹是否严格来自*最新*权重 $\pi_\theta$。
- **RL 集群为何必然产生离策略漂移：** 同步 RLHF 会被长尾慢轨迹拖垮 GPU 利用率。生产系统将推理与训练拆到独立集群，或采用**异步 RLHF** 与 **PipelineRL**（Piché et al., 2025，在 vLLM/SGLang 生成中途热流式注入新权重），从而产生混合策略/陈旧轨迹。缓解策略包括 PPO/GRPO 裁剪、KL 惩罚、无 Critic 缩短滞后窗口与减少单批更新轮次。

### 在策略蒸馏（GKD / On-Policy Distillation）
标准 SFT 与离线 KD 在固定教师或标注前缀上最小化**前向 KL（覆盖均值、离策略）**，存在训练–测试**曝光偏差**。**在策略蒸馏**（Gu et al., 2023；Agarwal et al., 2023；Qwen3）改为由**学生模型自行采样轨迹**，再在学生生成的上下文上最小化与强教师之间的**反向 KL（聚拢模态、在策略）**：
- **自纠错且锐利：** 学生学会从自身失误中恢复，集中拟合教师最高质量模式。
- **兼得 SFT 与 RL 之长：** 同时拥有 **在策略采样**（如 RL）与 **逐 token 稠密监督、低显存开销**（如 SFT），在开源模型领域中期训练后用于快速恢复指令遵循能力尤为惊艳。

![左：投机解码将带宽受限的 1-token 解码转化为并行 K+1 批量校验的时间线。右：测试时算力扩展前沿（14B 小模型 + PRM 搜索击败 4× 大模型）与 RoPE 相对旋转公式。](../figures/speculative-rope-testtime.png)

*示意图；原创绘制。*

## 长上下文扩展与旋转位置编码（RoPE）

代码库级工程、长程 Agent 与多轮试错推理需要 $100\text{K}\text{–}2\text{M}$ 上下文，但受限于互联网天然长文档稀缺（Common Crawl 典型仅 $600\text{–}1{,}200$ token）、注意力平方开销以及位置外推失效。

**RoPE（Su et al., 2021）**用正交分块旋转矩阵 $R_m$ 在每层对 Query 与 Key 的二维坐标对旋转 $m\theta_i$（不改 Value）：

$$
\boxed{(R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n-m} k}
$$

- **RoPE 成为现代 LLM 标配的原因：** 严格保持向量范数，直接把**精确相对距离** $(n-m)$ 注入每层点积，且支持低成本长上下文外推：
  1. **位置插值（PI）：** 线性压缩位置索引，使长序列落回预训练相位区间。
  2. **NTK-aware 缩放：** 调大旋转基频以保留高频局部位置分辨率。
  3. **YaRN：** 结合 NTK 与频段斜坡函数（低频插值、高频外推）并修正注意力温度。
- **渐进式长文配方（如 Llama 3.1）：** 修改 RoPE + 上采样长文档/代码，按 $8\text{K}\to 32\text{K}\to 128\text{K}$ 渐进续训，仅需原预训练 **$0.1\text{–}1\%$** token 即可完成，同时配合 FlashAttention 与 GQA 控住显存。

## 测试时算力扩展（Test-Time Compute Scaling）

Snell et al. (2024) 证明，合理分配推理算力（**Best-of-$N$**、**串行自我修订**与 **PRM 引导束搜索**）在同等推理预算下可击败盲目放大参数量：
- 在 **MATH-500** 上，**14B** 模型配合最优测试时搜索追平乃至超越标准解码的 **$4\times$ 更大模型**。
- 逐步打分的**过程奖励模型（PRM）**在束搜索下比结果奖励模型（ORM）节省 **$4\text{–}8\times$ 算力**。

## 核心洞察

- **投机解码是教科书级的 Roofline 优化：** 单 token 解码深陷 HBM 带宽墙；一次并行验证 $K$ 个草稿 token 在几乎相同访存代价下将算术强度提升约 $K\times$，直接榨干闲置 Tensor Core。
- **RL 系统架构反过来重塑优化数学：** 推理/训练解耦集群与在途权重流（PipelineRL + vLLM/SGLang）使“在策略”算法天然带有轻微离策略漂移，裁剪与无 Critic 成为算法与系统联合设计的必然产物。
- **不必盲目迷信最大参数模型：** 将高性价比的紧凑模型（配合 RoPE/YaRN 长窗与 GQA）与强验证器、测试时搜索结合，往往在固定服务预算下获得最优智力产出。

*基于 CS224N Winter 2026 官方幻灯片（Lecture 13）整理。*
