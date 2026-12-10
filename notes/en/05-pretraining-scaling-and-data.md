# Pretraining: Architectures, Data, and Scaling Laws

**CS224N Winter 2026 · Part II (Pretraining, Post-training, and Adaptation)** · [中文版](../zh/05-pretraining-scaling-and-data.md)  
[Slides: L7 Pretraining](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture07-pretraining.pdf) · [Recording: 2023 L9](https://www.youtube.com/watch?v=DGfCRXuNA2w)

Review first: [Attention and Transformers](04-attention-and-transformers.md).

> **Main idea:** Self-supervised pretraining replaces task-specific feature engineering with a single general-purpose model trained on massive raw text—whose loss follows predictable power-law **scaling laws** in parameters $N$, tokens $D$, and compute $C$, shifting modern LLM engineering from architecture tweaks to data quality and compute-optimal allocation.

## Subword modeling and the pretraining–finetuning shift

Fixed word vocabularies fail on morphology, rare names, and typos (`<UNK>`). **Byte-Pair Encoding (BPE)** initializes a vocabulary with characters/bytes and iteratively merges the most frequent adjacent pair into a new subword unit until reaching target $|V|$ (typically $32\text{K}\text{–}256\text{K}$). Common words stay single tokens while rare words decompose into meaningful morphemes or bytes with zero OOV errors.

Instead of initializing only word vectors (Word2Vec/GloVe) and training task networks from scratch, **whole-model pretraining** initializes *every* Transformer parameter via self-supervision over web-scale corpora, transferring syntax, world knowledge, and reasoning priors to every downstream task.

## Pretraining objectives across the three architectures

| Architecture | Pretraining objective | Key variants & findings |
| --- | --- | --- |
| **Encoder (BERT)** | **Masked LM (MLM):** corrupt 15% of tokens (80% `[MASK]`, 10% random, 10% unchanged) + Next Sentence Prediction (NSP) | **RoBERTa** showed dropping NSP and training longer on more data beats BERT; **SpanBERT** masks contiguous spans for harder reasoning. Cannot naturally generate text. |
| **Encoder-Decoder (T5)** | **Span Corruption:** replace contiguous spans with sentinel tokens `<X>`, `<Y>` and autoregressively generate the missing spans | Strong seq2seq denoising and instruction transfer (FLAN-T5); requires managing both encoder and decoder stacks. |
| **Decoder (GPT / Llama)** | **Causal Next-Token Prediction (NTP):** $-\frac{1}{T}\sum_{t=1}^T \log P_\theta(x_t\mid x_{<t})$ | Supervises **100% of tokens** per pass; unified interface for generation and zero/few-shot **in-context learning (ICL)** at scale (GPT-3, Llama 3). |

![Left: Masked LM (BERT), Span Corruption (T5), and Causal Next-Token Prediction (GPT/Llama) objectives. Right: Chinchilla compute-optimal scaling line D≈20N versus inference-optimal overtraining (Llama-3-8B on 15T tokens).](../figures/pretraining-scaling-laws.png)

*Schematic; original illustration.*

## Data pipelines, memorization, and scaling laws

Modern pretraining draws from web crawls (Common Crawl), code (GitHub), books, Wikipedia, and curated academic/STEM corpora—requiring aggressive **deduplication**, quality/toxicity filtering, and domain reweighting. Because models memorize repeated training passages, verbatim memorization raises copyright, fair-use, and benchmark contamination concerns.

### Scaling laws and Chinchilla compute-optimality

Empirical cross-entropy loss $L(N,D)$ follows smooth power laws in parameter count $N$, dataset tokens $D$, and total training FLOPs $C \approx 6ND$ (for dense Transformers: $2ND$ forward + $4ND$ backward):

$$
\boxed{L(N,D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta},\qquad C \approx 6ND}
$$

- **Chinchilla (Hoffmann et al., 2022):** for a fixed training FLOP budget $C$, optimal performance scales parameters and tokens **roughly equally** ($N_{\mathrm{opt}}\propto C^{0.5},\; D_{\mathrm{opt}}\propto C^{0.5}$), yielding the rule of thumb **$D \approx 20N$** (e.g., 70B model on 1.4T tokens). Earlier models like GPT-3 (175B on 300B tokens) were heavily undertrained.
- **Inference-optimal overtraining (2024–2026 shift):** Chinchilla optimizes *training* FLOPs only. Because serving costs scale with $N$ over billions of user queries, production open models (e.g., **Llama-3-8B** trained on **15T tokens**, $\approx 1875N$) deliberately train far beyond Chinchilla-optimal $D$ so a smaller, cheaper model achieves frontier quality at low serving latency.

## Core insights

- **Next-token prediction is a universal compression objective:** minimizing cross-entropy across diverse text forces the network to learn grammar, facts, code semantics, and world models as latent features—not mere surface statistics.
- **Training-optimal $\ne$ total-cost-optimal:** Chinchilla governs single-run training efficiency ($C\approx 6ND$), while real AI deployments minimize **training + amortized inference cost**, driving heavy overtraining of compact 7B–32B models and sparse MoE designs.
- **Data quality and uniqueness beat raw volume:** deduplication and high-signal mid-training mixes (math, code, long documents) shift the scaling curve downward (lower intercept/faster exponent), and finite high-quality web text sets up the post-training and synthetic-data frontiers in Lectures 8–19.

*Based on CS224N Winter 2026 official slides (Lecture 7) and Stanford Online 2023 recording (Lecture 9).*
