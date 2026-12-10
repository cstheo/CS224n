# 语言模型、循环神经网络与序列到序列模型

**CS224N Winter 2026 · Part I（神经 NLP 基础）** · [English](../en/03-language-models-and-rnns.md)  
[官方幻灯片：L4 语言模型与 RNN](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture04-rnnlm.pdf) · [L5 Part 1–2](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf) · [课程录像：Spr24 L5](https://www.youtube.com/watch?v=fyc0Jzr74y4) · [Spr24 L6](https://www.youtube.com/watch?v=Ba6Fn1-Jsfw) · [Stanford 讲义 5](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes05-LM_RNN.pdf)

前置复习：[神经网络、矩阵微积分与反向传播](02-neural-networks-and-backpropagation.md)。

> **核心主旨：** RNN 通过循环隐状态压缩任意长度历史，突破了 $n$-gram 的稀疏性与定长窗口限制；但反复的矩阵连乘带来了梯度消失、训练无法并行以及 Seq2Seq 单向量信息瓶颈三大根本缺陷。

## 语言建模：从 $n$-gram 到循环神经网络

**语言模型（LM）**依据概率链式法则为词序列分配联合概率：

$$
P(x^{(1)},\dots,x^{(T)}) = \prod_{t=1}^{T} P\bigl(x^{(t)}\mid x^{(1)},\dots,x^{(t-1)}\bigr)
$$

- **$n$-gram 语言模型：** 截断历史为前 $n-1$ 个词并按语料频次估计，面临**数据稀疏**（未见组合概率为零，需平滑/回退）与**存储爆炸**（$O(|V|^n)$ 项）双重死结。
- **定长窗口神经 LM（Bengio et al., 2003）：** 用共享词向量消除稀疏性，但仍受限于固定窗口且不同位置权重无法共享。
- **简单 RNN 语言模型：** 在每个时间步 $t$ 复用同一组循环权重 $(W_h, W_e)$：

$$
\boxed{h^{(t)} = \sigma\bigl(W_h h^{(t-1)} + W_e e^{(t)} + b_1\bigr),\qquad \hat y^{(t)} = \operatorname{softmax}(U h^{(t)} + b_2)}
$$

训练采用**随时间反向传播（BPTT）**最小化平均交叉熵 $J(\theta)=\frac{1}{T}\sum_{t=1}^T -\log\hat y^{(t)}_{x^{(t+1)}}$，并将各时间步对共享权重 $W_h$ 的梯度求和。常用**困惑度（Perplexity，越低越好）**衡量等效分支因子：

$$
\operatorname{PP} = \exp\!\bigl(J(\theta)\bigr) = \prod_{t=1}^{T} \left(\frac{1}{P(x^{(t+1)}\mid x^{(1:t)})}\right)^{1/T}
$$

## 梯度消失、梯度爆炸与门控机制

计算时间步 $t$ 的损失对更早状态 $h^{(j)}$ 的梯度需连乘 $t-j$ 个雅可比矩阵：

$$
\frac{\partial h^{(t)}}{\partial h^{(j)}} = \prod_{k=j+1}^{t}\operatorname{diag}\bigl(\sigma'(z^{(k)})\bigr)\,W_h
$$

- **梯度消失：** 若最大奇异值（含激活导数缩放）$\rho<1$，梯度随跨度 $t-j$ 指数衰减，参数更新几乎完全由近邻词主导，难以捕捉长距离主谓一致与指代关系。
- **梯度爆炸：** 若 $\rho>1$，梯度指数发散导致 `NaN` 或越过极小值。**梯度裁剪（Gradient Clipping）**可干净地抑制爆炸：当 $\|g\|>\tau$ 时缩放为 $g\leftarrow\frac{\tau}{\|g\|}g$。
- **LSTM 与 GRU（加法细胞状态高速路）：** 为根治梯度消失，**LSTM** 引入独立细胞状态 $c^{(t)}$，借由遗忘门 $f^{(t)}$、输入门 $i^{(t)}$ 与输出门 $o^{(t)}$ 进行**加法更新**：

$$
c^{(t)} = f^{(t)}\odot c^{(t-1)} + i^{(t)}\odot \tilde c^{(t)},\qquad h^{(t)} = o^{(t)}\odot\tanh(c^{(t)})
$$

当 $f^{(t)}\approx 1$ 时，$\frac{\partial c^{(t)}}{\partial c^{(t-1)}}\approx I$ 让梯度几乎无损跨越长程时间步——这正是 ResNet 与 Transformer **残差连接**在时间维度上的直接先驱。

![左：RNN 梯度随时间跨度 k 指数衰减或爆炸，以及梯度裁剪与 LSTM 细胞高速路。右：Seq2Seq 单向量信息瓶颈与 Attention 全状态直连捷径对比。](../figures/rnn-vanishing-bottleneck.png)

*合成数据；原创示意图。*

## 序列到序列（Seq2Seq）与信息瓶颈问题

**神经机器翻译（NMT）**采用双 RNN 结构：**编码器**读取源句 $x_1,\dots,x_S$ 得到隐状态 $h_1,\dots,h_S$，**解码器**仅依赖编码器末态 $h_S$ 自回归生成目标句 $y_1,\dots,y_T$。

| 架构 | 每步隐状态内存 | 任意位置 $i,j$ 路径长度 | 训练期并行度 |
| --- | --- | --- | --- |
| **RNN / LSTM** | $O(d)$ 固定状态 | $O(\|i-j\|)$ 串行步数 | $O(T)$ 严格串行，GPU 利用率低 |
| **无注意力 Seq2Seq** | $O(d)$ 单一向量 $h_S$ | $O(S+T)$ 穿过单一瓶颈 | 编码器与解码器均串行 |
| **Seq2Seq + Attention** | 保留全部 $h_{1:S}$（$O(Sd)$） | **$O(1)$ 直连任意源词** | 内部仍含 RNN 串行（下一讲由 Transformer 彻底移除） |

强行把整段源文本塞进单一固定维度向量 $h_S$ 构成了**信息瓶颈**，长句翻译质量急剧滑坡。**注意力机制（Attention）**让解码器在每一步 $s_t$ 动态对**全部**编码器状态 $h_1,\dots,h_S$ 做加权求和，既提供了软对齐又打通了 $O(1)$ 梯度捷径。

## 核心洞察

- **循环结构的根本权衡：** 常数 $O(1)$ 隐状态换来了极低推理显存，却以**有损定宽压缩**与**无法时间维并行训练**为代价，成为制约大模型扩展的死穴。
- **加法通路战胜乘法链：** LSTM 门控细胞状态、ResNet 跳跃连接与 Transformer 残差流共享同一数学本质——维持接近单位阵 $I$ 的雅可比以保护梯度穿透深度与时间。
- **Attention 本质是可微随机访问内存：** 从单一向量 $h_S$ 转向保留全部 $h_{1:S}$，是用 $O(S)$ 空间换取 $O(1)$ 无损随机寻址——这正是后来 Transformer LLM 中 **KV Cache** 的结构雏形。

*基于 CS224N Winter 2026 官方幻灯片（Lectures 4–5）、Stanford 讲义 5 与 Stanford Online Spring 2024 公开录像（Lectures 5–6）整理。*
