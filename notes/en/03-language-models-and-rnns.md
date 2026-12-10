# Language Models, RNNs, and Sequence-to-Sequence

**CS224N Winter 2026 · Part I (Foundations of Neural NLP)** · [中文版](../zh/03-language-models-and-rnns.md)  
[Slides: L4 LMs & RNNs](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture04-rnnlm.pdf) · [Slides: L5 Part 1–2](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf) · [Recordings: Spr24 L5](https://www.youtube.com/watch?v=fyc0Jzr74y4) · [Spr24 L6](https://www.youtube.com/watch?v=Ba6Fn1-Jsfw) · [Stanford notes 5](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes05-LM_RNN.pdf)

Review first: [Neural networks and backpropagation](02-neural-networks-and-backpropagation.md).

> **Main idea:** Recurrent Neural Networks overcome the sparsity and fixed-window limits of $n$-gram language models by compressing arbitrarily long histories into a recurrent hidden state, but repeated matrix multiplication causes vanishing gradients, sequential training bottlenecks, and the Seq2Seq single-vector compression bottleneck.

## Language modeling: from $n$-grams to RNNs

A **language model (LM)** assigns probabilities to token sequences via the chain rule:

$$
P(x^{(1)},\dots,x^{(T)}) = \prod_{t=1}^{T} P\bigl(x^{(t)}\mid x^{(1)},\dots,x^{(t-1)}\bigr)
$$

- **$n$-gram LMs** truncate history to $n-1$ words and estimate probabilities from corpus counts. They fail on two fronts: **sparsity** (unseen $n$-grams get zero probability, requiring smoothing/backoff) and **storage explosion** ($O(|V|^n)$ distinct $n$-grams).
- **Fixed-window neural LMs** (Bengio et al., 2003) remove sparsity by sharing dense embeddings, yet still hard-code a narrow window and cannot share weights across positions.
- **Simple RNN Language Model:** applies the **same recurrent weights** $(W_h, W_e)$ at every time step $t$:

$$
\boxed{h^{(t)} = \sigma\bigl(W_h h^{(t-1)} + W_e e^{(t)} + b_1\bigr),\qquad \hat y^{(t)} = \operatorname{softmax}(U h^{(t)} + b_2)}
$$

Training minimizes average **cross-entropy** $J(\theta)=\frac{1}{T}\sum_{t=1}^{T} -\log \hat y^{(t)}_{x^{(t+1)}}$ via **Backpropagation Through Time (BPTT)**, summing gradients across all steps where $W_h$ is reused. Quality is evaluated by **perplexity** (effective branching factor; lower is better):

$$
\operatorname{PP} = \exp\!\bigl(J(\theta)\bigr) = \prod_{t=1}^{T} \left(\frac{1}{P(x^{(t+1)}\mid x^{(1:t)})}\right)^{1/T}
$$

## Vanishing gradients, exploding gradients, and gating

Differentiating loss $J^{(t)}$ with respect to an earlier state $h^{(j)}$ multiplies $t-j$ consecutive Jacobians:

$$
\frac{\partial h^{(t)}}{\partial h^{(j)}} = \prod_{k=j+1}^{t}\operatorname{diag}\bigl(\sigma'(z^{(k)})\bigr)\,W_h
$$

- **Vanishing gradients:** if the largest singular value $\rho(W_h)$ (scaled by $\sigma'$) is $<1$, gradients decay exponentially with distance $t-j$. The RNN updates parameters mainly from nearby tokens, failing to learn long-range agreement or coreference.
- **Exploding gradients:** if $\rho>1$, gradients blow up to `NaN` or overshoot the loss basin. **Gradient clipping** cleanly fixes explosion by rescaling $g\leftarrow \frac{\tau}{\|g\|}g$ whenever $\|g\|>\tau$.
- **LSTM & GRU (additive cell-state highways):** to solve vanishing gradients without clipping, **LSTM** introduces a separate cell state $c^{(t)}$ updated **additively** via learned forget ($f^{(t)}$), input ($i^{(t)}$), and output ($o^{(t)}$) gates:

$$
c^{(t)} = f^{(t)}\odot c^{(t-1)} + i^{(t)}\odot \tilde c^{(t)},\qquad h^{(t)} = o^{(t)}\odot\tanh(c^{(t)})
$$

When $f^{(t)}\approx 1$, $\frac{\partial c^{(t)}}{\partial c^{(t-1)}}\approx I$ carries gradients unimpeded across many steps—the exact temporal precursor to **residual connections** in ResNets and Transformers.

![Left: exponential decay or blowup of RNN gradients over temporal distance k, mitigated by clipping and additive cell highways. Right: Seq2Seq single-vector bottleneck versus direct Attention lookup across all encoder states.](../figures/rnn-vanishing-bottleneck.png)

*Synthetic data; original illustration.*

## Sequence-to-Sequence (Seq2Seq) and the bottleneck problem

**Neural Machine Translation (NMT)** pairs two RNNs: an **Encoder** reads source tokens $x_1,\dots,x_S$ into hidden states $h_1,\dots,h_S$, and a **Decoder** generates target tokens $y_1,\dots,y_T$ conditioned on the encoder's final state $h_S$.

| Architecture | Memory per token | Path length between positions $i,j$ | Parallelism during training |
| --- | --- | --- | --- |
| **RNN / LSTM** | $O(d)$ fixed state | $O(\|i-j\|)$ sequential hops | Sequential $O(T)$ — blocks GPU utilization |
| **Seq2Seq (no attention)** | $O(d)$ single vector $h_S$ | $O(S+T)$ through one bottleneck | Sequential encoder + sequential decoder |
| **Seq2Seq + Attention** | Stores all $h_{1:S}$ ($O(Sd)$) | **$O(1)$ direct shortcut** to any $h_i$ | Still sequential inside RNNs (removed next by Transformer) |

Forcing an entire source sentence into one fixed-size vector $h_S$ creates an **information bottleneck**: translation quality collapses on long sentences, and gradients must traverse $O(S+T)$ recurrent steps. **Attention** resolves this by letting each decoder state $s_t$ compute a dynamic weighted average over **all** encoder hidden states $h_1,\dots,h_S$, providing both direct alignment and an $O(1)$ gradient highway.

## Core insights

- **The fundamental trade-off of recurrence:** constant $O(1)$ state size per step gives cheap inference memory, but forces **lossy fixed-width compression** of the entire history and **serial $O(T)$ training** that starves modern GPU parallelism.
- **Additive paths beat multiplicative chains:** LSTM's gated cell state, ResNet skip connections, and Transformer residuals all share one mathematical mechanism—preserving an identity Jacobian $\approx I$ so gradients survive depth or time.
- **Attention as differentiable random-access memory:** moving from a single vector $h_S$ to attending over all encoder states $h_{1:S}$ trades $O(1)$ state for $O(S)$ memory in exchange for lossless $O(1)$-hop access—the exact design shift that later becomes the **KV Cache** in Transformer LLMs.

*Based on CS224N Winter 2026 official slides (Lectures 4–5), Stanford reading notes 5, and Stanford Online Spring 2024 recordings (Lectures 5–6).*
