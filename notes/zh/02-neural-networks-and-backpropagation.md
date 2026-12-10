# 神经网络、矩阵微积分与反向传播

**CS224N Winter 2026 · Part I（神经 NLP 基础）** · [English](../en/02-neural-networks-and-backpropagation.md)  
[官方幻灯片：L3 神经网络与反向传播](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture03-neuralnets.pdf) · [课程录像：Spr24 L3](https://www.youtube.com/watch?v=HnliVHU2g9U) · [Spr24 L4 依存句法分析](https://www.youtube.com/watch?v=KVKvde-_MYc) · [Stanford 讲义 3](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes03-neuralnets.pdf)

前置复习：[NLP 发展史与词向量表示](01-history-of-nlp-and-word-vectors.md)。对应作业：[Assignment 2（神经依存句法分析器）](../../asst2/README.txt)。

> **核心主旨：** 神经 NLP 将命名实体识别与依存句法分析等结构化预测转化为词嵌入、矩阵乘法与非线性变换的可微组合，并通过计算图上的反向模式自动微分，在 $O(\text{前向})$ 复杂度内高效求得全部参数梯度。

## 面向 NLP 的神经窗口分类器

仅凭单个词向量无法区分上下文词义（如 *"Museums in **Paris**"* 与 *"**Paris** Hilton"*）。**窗口分类器**将中心词 $t$ 周围窗口的词向量拼接为 $x=[e_{t-2};e_{t-1};e_t;e_{t+1};e_{t+2}]\in\mathbb R^{5d}$，送入带非线性激活 $f$ 的隐藏层：

$$
z = Wx + b \in \mathbb R^h,\qquad a = f(z) \in \mathbb R^h,\qquad s = u^\top a \in \mathbb R
$$

推广到 $C$ 分类（或神经依存句法分析器的动作选择）时，用 $Ua\in\mathbb R^C$ 替代 $u^\top a$，并对真实标签 $y$ 最小化**交叉熵损失**：

$$
J(\theta) = -\log\frac{\exp(s_y)}{\sum_{c=1}^{C}\exp(s_c)} + \frac{\lambda}{2}\|\theta\|_2^2
$$

- **非线性的必要性：** 若无激活函数 $f$，多层线性映射坍缩为单一超平面，无法刻画窗口内不同位置词之间的高阶交互。
- **是否微调预训练词向量：** 下游标注数据极少时，更新词向量只会移动训练集里出现过的词，导致其与未见同义词脱节；因此小数据常冻结词向量，大数据才端到端微调。

## 矩阵微积分与形状约定（Shape Convention）

对向量函数 $f:\mathbb R^n\to\mathbb R^m$，**雅可比矩阵（Jacobian）**汇总全部偏导 $(J_f)_{ij}=\frac{\partial f_i}{\partial x_j}\in\mathbb R^{m\times n}$，使多变量链式法则保持简洁的矩阵连乘形式：

$$
\frac{\partial s}{\partial x} = \frac{\partial s}{\partial a}\frac{\partial a}{\partial z}\frac{\partial z}{\partial x}
$$

针对窗口分类器：$\frac{\partial s}{\partial a}=u^\top$，$\frac{\partial a}{\partial z}=\operatorname{diag}(f'(z))$，$\frac{\partial z}{\partial x}=W$，提炼出可复用的**局部误差信号** $\delta=(u\odot f'(z))\in\mathbb R^h$。
- **形状约定：** 工程与推导中通常约定 $\frac{\partial J}{\partial W}$ 与参数矩阵 $W$ 保持**完全相同的形状**，以便直接执行 $W\leftarrow W-\alpha\frac{\partial J}{\partial W}$。由维度匹配立即可得：

$$
\boxed{\frac{\partial s}{\partial b} = \delta \in \mathbb R^h,\qquad \frac{\partial s}{\partial W} = \delta x^\top \in \mathbb R^{h\times 5d},\qquad \frac{\partial s}{\partial x} = W^\top \delta \in \mathbb R^{5d}}
$$

![左：NER 窗口分类器前向层次与保持形状一致的参数梯度规则。右：计算图前向传播与反向传播（上游梯度 × 局部雅可比）流程。](../figures/backprop-computation-graph.png)

*原创示意图。*

## 计算图与反向传播（Backpropagation）

PyTorch、JAX 等框架将任意神经网络表达为由基本张量算子构成的**有向无环图（DAG）**：

1. **前向传播（Forward）：** 按拓扑序从输入算至标量损失 $J$，同时**缓存反向求导所需的中间激活值**（$x, z, a$）。
2. **反向传播（Backward）：** 从 $\frac{\partial J}{\partial J}=1$ 出发逆拓扑序回传；在每个节点 $z=g(x,W)$，将收到的**上游梯度** $\frac{\partial J}{\partial z}$ 乘以局部雅可比得到**下游梯度**：

$$
\text{下游梯度} = \text{上游梯度} \times \text{局部梯度}
$$

| 节点类型 | 前向运算 | 反向传播规则（给定上游梯度 $g$） |
| --- | --- | --- |
| **加法**（`+`） | $z = x + y$ | 将 $g$ 原样分发给两个输入分支 |
| **逐元素乘**（`*`） | $z = x \odot y$ | 互换因子：给 $x$ 传 $g\odot y$，给 $y$ 传 $g\odot x$ |
| **Max / ReLU** | $z = \max(0, x)$ | 仅沿激活通道（$x>0$）透传 $g$，其余置零 |
| **分叉（Fan-out）** | $x$ 流向多个下游节点 | 在 $x$ 处将所有回传上游梯度**相加** |

**衔接基于转移的依存句法分析（`asst2`）：** Arc-Standard 分析器维护栈（Stack）、缓冲区（Buffer）与依存弧集合，每步用紧凑的 2 层 MLP 拼接栈顶/缓冲区词向量、词性标签与依存标签嵌入，预测 `{SHIFT, LEFT-ARC, RIGHT-ARC}`（Chen & Manning, 2014），用稠密分布式表示取代了数百万维稀疏指示特征。

## 核心洞察

- **反向模式自动微分奠定了深度学习的可扩展性：** 通过缓存并复用中间误差信号 $\delta$，一次反向传播仅需约 $2\times$ 前向算力即可同时求得数百万至千亿参数的梯度。
- **激活值显存墙（AI Infra 视角）：** 反向传播强依赖前向缓存的 $x,z$；在长序列与深层 LLM 训练中，激活显存迅速压垮 GPU HBM——直接催生了**激活重计算（Activation Checkpointing）**与 FlashAttention 等融合算子。
- **向量化是 GPU 性能底线：** 将 Python 级循环替换为批量矩阵乘法（GEMM）可把算力从内核启动开销转向 Tensor Core 饱和计算，带来 $10\text{–}100\times$ 加速。
- **数值梯度校验拦截静默 Bug：** 在小张量上用中心差分 $\frac{J(\theta+h)-J(\theta-h)}{2h}$ 校验解析梯度，可在大规模训练前及早暴露转置与广播错误。

*基于 CS224N Winter 2026 官方幻灯片（Lecture 3）、Stanford 讲义 3 与 Stanford Online Spring 2024 公开录像（Lectures 3–4）整理。*
