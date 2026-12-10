# 注意力机制与 Transformer 架构

**CS224N Winter 2026 · Part I（神经 NLP 基础）** · [English](../en/04-attention-and-transformers.md)  
[官方幻灯片：L5 Transformer](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf) · [L6 Part 1（编码器/解码器/交叉注意力）](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture06-final-project.pdf) · [课程录像：Spr24 L7](https://www.youtube.com/watch?v=J7ruSOIzhrE) · [2023 L8](https://www.youtube.com/watch?v=LWMzyfvuehA) · [Stanford 讲义](https://web.stanford.edu/class/cs224n/readings/cs224n-self-attention-transformers-2023_draft.pdf)

前置复习：[语言模型、循环神经网络与序列到序列模型](03-language-models-and-rnns.md)。对应作业：[Assignment 3（Transformer / PyTorch）](../../asst3/README.md)。

> **核心主旨：** Transformer 彻底抛弃循环结构，将可高度并行的**缩放点积多头自注意力**与位置编码、残差连接、归一化及逐 token 前馈网络堆叠组合——把 RNN 的 $O(T)$ 串行深度转化为 $O(1)$ 全局交互路径与 $O(T^2)$ 注意力计算。

## 从注意力到自注意力（Self-Attention）

注意力机制将一组隐状态视作可微的键值存储。**自注意力**让序列内部每个 token 同时充当查询与被查对象：对输入矩阵 $X\in\mathbb R^{T\times d}$ 线性投影得到 $Q=XW^Q,\;K=XW^K,\;V=XW^V\in\mathbb R^{T\times d_k}$：

$$
\boxed{\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V}
$$

- **为何除以 $\sqrt{d_k}$：** 若 $q,k$ 各维方差为 $1$，点积方差随 $d_k$ 线性增长；不缩放会将 Softmax 推入梯度趋近于零的饱和区。
- **多头注意力（MHA）：** 将 $d$ 拆为 $h$ 个独立子空间（$d_k=d/h$），使不同注意力头并行追踪句法依存、指代消解、局部位置偏移与实体绑定：
  $$\operatorname{MHA}(Q,K,V)=\operatorname{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O,\qquad \mathrm{head}_i=\operatorname{Attention}(XW_i^Q,XW_i^K,XW_i^V)$$

### 原始自注意力的四大障碍与 Transformer 解法

1. **置换等变性（丢失词序）：** 自注意力把输入看作无序集合。*解法：* 引入**位置表示**——早期为加在输入层的正弦/可学习位置向量，现代 LLM 统一采用在每层乘性旋转 $Q,K$ 的相对位置编码 **RoPE**。
2. **纯线性加权平均（缺乏深度非线性）：** 堆叠自注意力只会重复线性混合 Value。*解法：* 每个注意力子层后接逐 token 的**前馈网络（FFN）**（ReLU/GELU MLP 或现代门控 **SwiGLU**）。
3. **自回归训练中的未来信息泄漏：** 位置 $t$ 不能偷看 $j>t$。*解法：* 施加**因果掩码（Causal Mask）** $M_{t,j}=0\;(j\le t),\;-\infty\;(j>t)$，使全部 $T$ 个位置可在一次前向中完全并行训练。
4. **深层优化不稳定：** 堆叠数十上百层易出现激活尺度漂移与梯度退化。*解法：* **残差连接** $x+\operatorname{Sublayer}(x)$ 与 **LayerNorm / RMSNorm**（现代默认 **Pre-Norm**：$x+\operatorname{Sublayer}(\operatorname{RMSNorm}(x))$）。

![左：缩放点积多头注意力张量流与因果掩码。右：Transformer 编码器、解码器与带交叉注意力的编码器–解码器三类架构对比。](../figures/attention-and-transformer.png)

*原创示意图。*

## 三大 Transformer 架构家族

| 家族 | 注意力掩码与连接方式 | 核心优势 | 代表模型 |
| --- | --- | --- | --- |
| **仅编码器（Encoder）** | 双向自注意力 | 深度上下文表征、分类、稠密检索向量 | BERT、RoBERTa、ModernBERT |
| **仅解码器（Decoder）** | 因果掩码自注意力 | 自由自回归生成、统一多任务提示、KV Cache 复用 | GPT-2/3/4、Llama 3、Qwen 3、DeepSeek |
| **编码器–解码器** | 双向编码 + 因果解码 + **交叉注意力**（$Q$ 来自解码器，$K,V$ 来自编码器） | 条件序列转换、翻译与跨度去噪 | 原始 Transformer、T5、BART |

## 平方复杂度、FlashAttention 与 KV Cache 系统视角

朴素自注意力需 $O(T^2 d)$ 算力并在 GPU HBM 中实例化 $O(T^2)$ 注意力矩阵。Lecture 6 追问：*我们真的必须放弃平方注意力吗？*

- **FlashAttention（Dao et al., 2022–2024）：** 保持数学完全精确，利用分块（Tiling）与在线 Softmax 将 $Q,K,V$ 留在高速片上 **SRAM** 中流式计算，大幅削减 HBM 访存并把显存从 $O(T^2)$ 降至 **$O(T)$**，在 100K+ 上下文内反而快于多数线性近似注意力。
- **KV Cache 与显存带宽墙：** 解码阶段缓存历史 $(K_{1:t},V_{1:t})$ 避免重复计算，显存占用为 $2\cdot L\cdot n_{\mathrm{kv}}\cdot d_h\cdot T\cdot\text{bytes}$。**分组查询注意力（GQA）**与**多头潜在注意力（MLA）**通过共享/压缩键值头成倍降低 KV 容量与解码带宽压力。

## 核心洞察

- **并行化引爆规模红利：** 用高密度矩阵乘取代 RNN 的 $O(T)$ 串行递推，使 NLP 架构与 GPU Tensor Core 完美咬合，直接开启了万亿 token 预训练时代。
- **注意力搬运上下文，FFN 存储与变换知识：** 机理解析表明注意力头负责跨 token 信息路由，而 MLP/SwiGLU 层则充当高容量键值联想记忆体。
- **Prefill 与 Decode 非对称定义 AI Infra 契约：** 训练/Prefill 并行处理 $T$ 个 token（**算力受限**的大 GEMM），而逐 token Decode 每次都要全量读取权重与 KV Cache（**HBM 带宽受限**），直接催生了 PagedAttention、RadixAttention、GQA 与 PD 分离架构。

*基于 CS224N Winter 2026 官方幻灯片（Lectures 5–6）、Stanford 自注意力讲义草稿与 Stanford Online 公开录像（Spr24 L7、2023 L8）整理。*
