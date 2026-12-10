# Attention Mechanisms and the Transformer Architecture

**CS224N Winter 2026 · Part I (Foundations of Neural NLP)** · [中文版](../zh/04-attention-and-transformers.md)  
[Slides: L5 Transformers](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf) · [Slides: L6 Part 1 (Enc/Dec/Cross-Attn)](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture06-final-project.pdf) · [Recordings: Spr24 L7](https://www.youtube.com/watch?v=J7ruSOIzhrE) · [2023 L8](https://www.youtube.com/watch?v=LWMzyfvuehA) · [Stanford notes](https://web.stanford.edu/class/cs224n/readings/cs224n-self-attention-transformers-2023_draft.pdf)

Review first: [Language models and RNNs](03-language-models-and-rnns.md). Assignment link: [Assignment 3 (Transformer / PyTorch)](../../asst3/README.md).

> **Main idea:** The Transformer eliminates recurrence entirely by stacking parallelizable **scaled dot-product multi-head self-attention** with positional encodings, residual pathways, normalization, and token-wise FFNs—trading RNNs' $O(T)$ sequential depth for $O(1)$ interaction path length and $O(T^2)$ attention compute.

## From attention to self-attention

**Attention** treats a set of encoder states as a soft key–value store queried by a decoder state. **Self-attention** generalizes this so a sequence attends to itself: given input matrix $X\in\mathbb R^{T\times d}$, linear projections form Queries $Q=XW^Q$, Keys $K=XW^K$, and Values $V=XW^V$ ($\in\mathbb R^{T\times d_k}$), yielding:

$$
\boxed{\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V}
$$

- **Why scale by $1/\sqrt{d_k}$:** if coordinates of $q,k$ have variance $1$, their inner product has variance $d_k$. Without scaling, large dot products push softmax into near-zero gradient saturation regions.
- **Multi-Head Attention (MHA):** splits $d$ into $h$ parallel subspaces ($d_k=d/h$) so different heads simultaneously track syntax, coreference, positional offsets, and entity bindings:
  $$\operatorname{MHA}(Q,K,V)=\operatorname{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O,\qquad \mathrm{head}_i=\operatorname{Attention}(XW_i^Q,XW_i^K,XW_i^V)$$

### Four barriers of raw self-attention and their Transformer fixes

1. **Permutation equivariance (no word order):** self-attention treats inputs as a set. *Fix:* inject **positional representations**—originally sinusoidal embeddings $p_i$ added to input tokens, learned position embeddings (GPT-2/BERT), or modern relative rotary rotations (**RoPE**, applied multiplicatively to $Q,K$ at every layer).
2. **Purely linear weighted averages (no deep nonlinearity):** stacking attention alone only re-weights value vectors. *Fix:* follow every attention sublayer with a token-wise **Feed-Forward Network (FFN)** (ReLU/GELU MLP or modern gated **SwiGLU**).
3. **Future token leakage during autoregressive LM training:** position $t$ must not peek at $j>t$. *Fix:* **causal mask** $M_{t,j}=0$ for $j\le t$ and $-\infty$ for $j>t$, allowing all $T$ tokens to train in parallel in a single forward pass.
4. **Optimization instability at depth:** deep stacks suffer covariate shift and gradient decay. *Fix:* **residual connections** $x+\operatorname{Sublayer}(x)$ and **LayerNorm / RMSNorm** (modern LLMs use **Pre-Norm** $x+\operatorname{Sublayer}(\operatorname{RMSNorm}(x))$ for cleaner gradient flow).

![Left: scaled dot-product multi-head attention tensor flow and causal masking. Right: structural comparison of Transformer Encoder, Decoder, and Encoder-Decoder with Cross-Attention.](../figures/attention-and-transformer.png)

*Original illustration.*

## Three Transformer architecture families

| Family | Attention mask & wiring | Primary strengths | Representative models |
| --- | --- | --- | --- |
| **Encoder-only** | Bidirectional self-attention | Deep contextual representations, classification, dense retrieval embeddings | BERT, RoBERTa, ModernBERT |
| **Decoder-only** | Causal masked self-attention | Unbounded autoregressive generation, unified multitask prompting, KV caching | GPT-2/3/4, Llama 3, Qwen 3, DeepSeek |
| **Encoder-Decoder** | Bidirectional encoder + causal decoder + **Cross-Attention** ($Q$ from decoder, $K,V$ from encoder) | Conditional sequence transduction, translation, span denoising | Original Transformer, T5, BART |

## Quadratic cost, FlashAttention, and KV-cache systems bridge

Naive self-attention requires $O(T^2 d)$ FLOPs and materializes an $O(T^2)$ attention matrix in GPU HBM. Lecture 6 asks: *do we even need to remove quadratic attention?*

- **FlashAttention (Dao et al., 2022–2024):** keeps exact mathematical attention while tiling $Q,K,V$ blocks inside fast on-chip **SRAM** via online softmax, slashing HBM traffic and cutting attention memory from $O(T^2)$ to **$O(T)$**—making exact attention faster than most linear-attention approximations up to 100K+ tokens.
- **KV Cache & Memory-Bandwidth Wall:** during autoregressive decoding, recomputing past keys and values is redundant; caching $(K_{1:t},V_{1:t})$ per layer consumes $2\cdot L\cdot n_{\mathrm{kv}}\cdot d_h\cdot T\cdot\text{bytes}$ of memory. **Grouped-Query Attention (GQA)** and **Multi-Head Latent Attention (MLA)** shrink this cache and reduce decode HBM reads.

## Core insights

- **Parallelism unlocked scale:** replacing RNNs' $O(T)$ sequential recurrence with matrix-multiply-heavy self-attention aligned deep NLP directly with GPU tensor cores, enabling trillion-token pretraining.
- **Attention moves information across tokens; FFN stores and transforms knowledge per token:** mechanistic studies consistently show attention heads route context while MLP/SwiGLU layers act as high-capacity key–value associative memories.
- **Prefill vs. decode asymmetry defines AI Infra:** training and prefill process $T$ tokens in parallel (**compute-bound** large GEMMs), whereas token-by-token decoding reads full weights + KV cache for 1 token (**HBM-bandwidth-bound**), driving PagedAttention, RadixAttention, GQA, and Prefill–Decode disaggregation.

*Based on CS224N Winter 2026 official slides (Lectures 5–6), Stanford Self-Attention & Transformers draft notes, and Stanford Online recordings (Spr24 L7, 2023 L8).*
