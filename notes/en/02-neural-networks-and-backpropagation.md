# Neural Networks, Matrix Calculus, and Backpropagation

**CS224N Winter 2026 · Part I (Foundations of Neural NLP)** · [中文版](../zh/02-neural-networks-and-backpropagation.md)  
[Slides: L3 Neural Nets & Backprop](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture03-neuralnets.pdf) · [Recordings: Spr24 L3](https://www.youtube.com/watch?v=HnliVHU2g9U) · [Spr24 L4 Dependency Parsing](https://www.youtube.com/watch?v=KVKvde-_MYc) · [Stanford notes 3](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes03-neuralnets.pdf)

Review first: [History of NLP and word vectors](01-history-of-nlp-and-word-vectors.md). Assignment link: [Assignment 2 (Neural Dependency Parser)](../../asst2/README.txt).

> **Main idea:** Neural NLP turns structured prediction (such as NER and dependency parsing) into differentiable compositions of embeddings, matrix multiplies, and nonlinearities, trained in $O(\text{forward})$ time via reverse-mode automatic differentiation over a computation graph.

## Neural window classification for NLP

Linear classifiers over a single word vector cannot distinguish contextual uses (e.g., *"Museums in **Paris**"* vs. *"**Paris** Hilton"*). A **window classifier** concatenates embeddings around center word $t$, $x=[e_{t-2};e_{t-1};e_t;e_{t+1};e_{t+2}]\in\mathbb R^{5d}$, and passes them through a hidden layer with nonlinearity $f$:

$$
z = Wx + b \in \mathbb R^h,\qquad a = f(z) \in \mathbb R^h,\qquad s = u^\top a \in \mathbb R
$$

For $C$-class classification (or transition selection in a neural dependency parser), replace $u^\top a$ with $U a\in\mathbb R^C$ and minimize **cross-entropy loss** against the gold one-hot class $y$:

$$
J(\theta) = -\log\frac{\exp(s_y)}{\sum_{c=1}^{C}\exp(s_c)} + \frac{\lambda}{2}\|\theta\|_2^2
$$

- **Why nonlinearities are mandatory:** without $f$, $u^\top(Wx+b)$ collapses to a single linear hyperplane over concatenated embeddings, unable to capture word–word interactions across window positions.
- **Updating word vectors during task training:** if the downstream dataset is small, updating pretrained embeddings moves only words seen in training, drifting them away from unseen synonyms; freeze embeddings on tiny datasets and fine-tune end-to-end on large ones.

## Matrix calculus and the shape convention

For vector function $f:\mathbb R^n\to\mathbb R^m$, the **Jacobian** collects all partial derivatives $(J_f)_{ij}=\frac{\partial f_i}{\partial x_j}\in\mathbb R^{m\times n}$, allowing the multivariable chain rule to remain plain matrix multiplication:

$$
\frac{\partial s}{\partial x} = \frac{\partial s}{\partial a}\frac{\partial a}{\partial z}\frac{\partial z}{\partial x}
$$

For the window classifier above:
- $\frac{\partial s}{\partial a} = u^\top$, $\frac{\partial a}{\partial z} = \operatorname{diag}(f'(z))$, $\frac{\partial z}{\partial x} = W$, giving the reusable **local error signal** $\delta = \bigl(u\odot f'(z)\bigr)\in\mathbb R^h$.
- **Shape convention (practical shortcut):** rather than flattening parameter matrices into vectors, require $\frac{\partial J}{\partial W}$ to have the **exact same shape as $W$** so SGD writes $W\leftarrow W-\alpha\frac{\partial J}{\partial W}$ directly. By dimension matching:

$$
\boxed{\frac{\partial s}{\partial b} = \delta \in \mathbb R^h,\qquad \frac{\partial s}{\partial W} = \delta x^\top \in \mathbb R^{h\times 5d},\qquad \frac{\partial s}{\partial x} = W^\top \delta \in \mathbb R^{5d}}
$$

![Left: NER window classifier forward layers and shape-preserving parameter gradient rule. Right: computation graph forward pass and reverse-mode backpropagation combining upstream and local gradients.](../figures/backprop-computation-graph.png)

*Original illustration.*

## Computation graphs and backpropagation

Modern frameworks (PyTorch, JAX) represent any neural model as a **Directed Acyclic Graph (DAG)** of elementary tensor operations:

1. **Forward pass:** evaluate nodes in topological order from inputs to scalar loss $J$, **caching intermediate activations** ($x, z, a$) required for local derivatives.
2. **Backward pass:** start with $\frac{\partial J}{\partial J}=1$ and traverse in reverse topological order. At each node $z=g(x,W)$, receive the **upstream gradient** $\frac{\partial J}{\partial z}$ and multiply by local Jacobians to produce **downstream gradients**:

$$
\left[\text{downstream gradient}\right] = \left[\text{upstream gradient}\right] \times \left[\text{local gradient}\right]
$$

| Node type | Forward op | Backward rule (given upstream $g$) |
| --- | --- | --- |
| **Add** (`+`) | $z = x + y$ | Distributes $g$ unchanged to both inputs |
| **Multiply** (`*`) | $z = x \odot y$ | Switches inputs: $g\odot y$ to $x$, $g\odot x$ to $y$ |
| **Max / ReLU** | $z = \max(0, x)$ | Routes $g$ through active entries ($x>0$), zeros others |
| **Branch (fan-out)** | $x$ feeds multiple consumers | **Sums** all incoming upstream gradients at $x$ |

**Bridge to Transition-Based Dependency Parsing (`asst2`):** an arc-standard parser maintains a stack, buffer, and arc set, predicting one of $\{ \text{SHIFT}, \text{LEFT-ARC}, \text{RIGHT-ARC} \}$ at each step using a fast 2-layer MLP over embeddings of the top stack/buffer words, POS tags, and dependency labels (Chen & Manning, 2014)—replacing millions of sparse indicator features with dense distributed vectors.

## Core insights

- **Reverse-mode autodiff makes deep learning feasible:** computing $\nabla_\theta J$ for millions or billions of parameters takes roughly the same FLOPs as $2\times$ the forward pass because shared intermediate error signals $\delta$ are computed once and reused.
- **Activation memory wall (systems lens):** the backward pass requires forward activations $x, z$ at every layer; for long sequences or deep LLMs, storing activations dominates GPU HBM—motivating **activation checkpointing (recomputation)** and fused kernels like FlashAttention.
- **Vectorization is non-optional:** replacing Python loops over tokens/examples with batched matrix multiplications (GEMMs) achieves $10\text{–}100\times$ speedups by saturating GPU tensor cores rather than kernel-launch overhead.
- **Numeric gradient checks catch silent bugs:** verifying analytic gradients against finite differences $\frac{J(\theta+h)-J(\theta-h)}{2h}$ on small tensors catches transpose and broadcasting errors before expensive training runs.

*Based on CS224N Winter 2026 official slides (Lecture 3), Stanford reading notes 3, and Stanford Online Spring 2024 recordings (Lectures 3–4).*
