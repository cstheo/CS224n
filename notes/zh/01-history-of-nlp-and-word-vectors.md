# NLP 发展史与词向量表示

**CS224N Winter 2026 · Part I（神经 NLP 基础）** · [English](../en/01-history-of-nlp-and-word-vectors.md)  
[官方幻灯片：L1 历史](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture01-history.pdf) · [L2 词向量](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture02-wordvecs.pdf) · [课程录像：Spr24 L1](https://www.youtube.com/watch?v=DzpHeXVSC5I) · [Spr24 L2](https://www.youtube.com/watch?v=nBor4jfWetQ) · [Stanford 讲义 1](https://web.stanford.edu/class/cs224n/readings/cs224n_winter2023_lecture1_notes_draft.pdf) · [讲义 2](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes02-wordvecs2.pdf)

对应作业：[Assignment 1（`exploring_word_vectors.ipynb`）](../../asst1/exploring_word_vectors.ipynb)。

> **核心主旨：** 自然语言处理从脆弱的符号规则演进为基于分布式假说的稠密连续表示——通过局部上下文预测（Word2Vec）或全局共现对数分解（GloVe），将词义编码为向量空间中的几何方向。

## NLP 的四个演进时代

| 时代 | 时期 | 核心范式 | 被下一代突破的关键瓶颈 |
| --- | --- | --- | --- |
| **1. 早期探索** | 1950s–1960s | 基于规则的机器翻译、早期感知机、香农信息论 | 词表极小，手工翻译规则在歧义面前彻底失效 |
| **2. 符号与文法系统** | 1970s–1980s | 形式/合一文法、逻辑语义、SHRDLU 微世界 | 离开受限场景极易崩溃，手工知识工程难以扩展 |
| **3. 统计自然语言处理（StatNLP）** | 1990s–2010s | 概率模型、$n$-gram、HMM、CRF、树库与 SVM | 离散稀疏特征维数爆炸，高度依赖人工特征工程 |
| **4. 深度学习与大语言模型** | 2012–至今 | 分布式表示、神经 Seq2Seq、Transformer 与基础模型 | 瓶颈转向算力、显存带宽、数据饱和与复杂推理 |

## 从离散符号到分布式词向量

若用 **One-hot 向量** $e_w\in\{0,1\}^{|V|}$ 表示单词，任意两个不同词完全正交（$e_{\text{motel}}^\top e_{\text{hotel}}=0$），完全丢失语义相似度且维度随词表 $|V|$ 线性增长；手工词典（如 WordNet）则难以覆盖新词、语境细微差异与主观相似性。

**分布式语义假说**（Firth, 1957：“观其伴而知其义”）将每个词映射为低维稠密向量 $v_w\in\mathbb R^d$（$d\ll |V|$），使得出现在相似上下文中的词在空间中距离相近。

### Word2Vec：Skip-gram 与负采样（SGNS）

给定语料 $w_1,\dots,w_T$ 与窗口半径 $m$，**Skip-gram** 用中心词 $w_t$ 预测周围上下文词 $w_{t+j}$，最小化平均负对数似然：

$$
J(\theta)=-\frac{1}{T}\sum_{t=1}^{T}\sum_{\substack{-m\le j\le m\\ j\ne 0}}\log P(w_{t+j}\mid w_t;\theta),\qquad
P(o\mid c)=\frac{\exp(u_o^\top v_c)}{\sum_{w\in V}\exp(u_w^\top v_c)}
$$

每个词维护中心向量 $v_w$ 与上下文向量 $u_w$。直接计算全词表 Softmax 分母需 $O(|V|\cdot d)$，开销过高。**负采样（SGNS）**将其转化为二元逻辑回归，区分真实上下文 $(c,o)$ 与按 $3/4$ 次幂平滑的一元分布 $P_n(w)\propto U(w)^{3/4}$（提升低频词采样率）抽出的 $K$ 个噪声词：

$$
\boxed{J_{\mathrm{SGNS}}(c,o)=-\log\sigma(u_o^\top v_c)-\sum_{k=1}^{K}\mathbb E_{w_k\sim P_n}\bigl[\log\sigma(-u_{w_k}^\top v_c)\bigr]}
$$

单步计算从 $O(|V|\cdot d)$ 降至 $O(K\cdot d)$（通常 $K\in[5,20]$），稀疏 SGD 仅更新当前窗口涉及的行向量。

![左：Skip-gram 负采样用 O(K·d) 二分类目标替代 O(|V|·d) 全词表 Softmax。右：词向量空间中的线性类比平行四边形几何与 GloVe 共现比值编码。](../figures/word-vectors-and-glove.png)

*合成数据；原创示意图。*

## 全局共现矩阵、SVD 与 GloVe

计数类方法先统计全局词–词共现矩阵 $X$（$X_{ij}$ 为词 $j$ 出现在词 $i$ 窗口内的次数），经对数/PMI 缩放抑制高频停用词后再做截断 SVD；但原始矩阵空间复杂度为 $O(|V|^2)$，SVD 耗时 $O(|V|^3)$。

**GloVe（Global Vectors**融合了全局计数统计与线性语义几何：共现概率比值 $P_{ik}/P_{jk}$ 能够精准剥离无关噪声词，把比值映射为向量差后，即可在 $X$ 的非零项上最小化加权最小二乘目标：

$$
\boxed{J_{\mathrm{GloVe}}=\sum_{i,j=1}^{|V|} f(X_{ij})\bigl(u_i^\top v_j + b_i + \tilde b_j - \log X_{ij}\bigr)^2,\qquad f(x)=\min\!\bigl((x/x_{\max})^\alpha,\,1\bigr)}
$$

权重函数 $f(X_{ij})$ 封顶高频共现并跳过零项，兼顾训练速度与全局统计精度。

### 评测与多义词局限

- **内在评测（Intrinsic）：** 词类比推理（$v_b-v_a+v_c\approx v_d$，如 `king - man + woman ≈ queen`）与人工相似度相关性（WordSim-353）。速度快，但不保证直接等价于下游收益。
- **外在评测（Extrinsic）：** 接入真实任务（NER、句法分析、QA）评测最终指标，耗时但权威。
- **静态词向量局限：** 一词一向量把多个词义（如 *pike* 可指鱼、公路或长矛）混叠为加权叠加，直接催生了 RNN 与 Transformer 的**上下文化表示**。

## 核心洞察

- **预测与计数在数学上统一：** SGNS 本质上是在隐式分解带偏移量的点互信息（PMI）矩阵，把神经预测模型与全局矩阵分解统一到了同一代数框架下。
- **线性几何源于对数概率比：** 语义与句法类比在向量空间表现为平行偏移，根本原因是对数共现比值自然化为向量减法。
- **静态嵌入仍是现代 LLM 的入口与出口：** 现代 Transformer LLM 首层的 $|V|\times d$ Token Embedding 查表与末层词表投影矩阵正是词向量思想的延续，而多义词消歧则交给了深层自注意力。

*基于 CS224N Winter 2026 官方幻灯片（Lectures 1–2）、Stanford 讲义 1–2 与 Stanford Online Spring 2024 公开录像整理。*
