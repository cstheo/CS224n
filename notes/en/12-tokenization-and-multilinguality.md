# Tokenization and Multilinguality

**CS224N Winter 2026 · Part IV (Frontier Topics & Special Lectures)** · [中文版](../zh/12-tokenization-and-multilinguality.md)  
[Slides: L14 Tokenization & Multilinguality (Julie Kallini)](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture14-guest-julie-tokenization-multilinguality.pdf)

Review first: [Pretraining, scaling, and data](05-pretraining-scaling-and-data.md).

> **Main idea:** Tokenization is not a neutral preprocessing step—subword algorithms like BPE trade character-level structure for compression, creating systematic failure modes (spelling errors, glitch tokens) and severe cross-lingual **fertility disparities** that compound the **Curse of Multilinguality**.

## How language models see text: words, subwords, and bytes

What counts as a "word" breaks down across writing systems (Chinese/Japanese lack spaces; agglutinative languages pack whole clauses into one word; morphology decomposes words into roots and affixes). NLP systems span three tokenization granularities:

| Granularity | Mechanism & examples | Strengths | Weaknesses |
| --- | --- | --- | --- |
| **Word-level** | Split on whitespace/punctuation | Short sequences; semantic units | Huge $|V|$, `<UNK>` failures, blind to morphology/typos |
| **Subword (BPE / Unigram)** | Frequency merges (BPE) or probabilistic LM pruning (SentencePiece Unigram); *Superword* merges across spaces | Balances sequence length & zero OOV; standard in GPT-4, Llama 3/4, Qwen | Blind to internal spelling; language-biased compression; glitch tokens |
| **Character / Byte-level** | Raw UTF-8 bytes (`|V|=256`): **ByT5**, CANINE, **MrT5** | Zero glitch tokens, perfect spelling, script-agnostic | $3\text{–}5\times$ longer sequences $\Rightarrow$ steep $O(T^2)$ attention cost |

*(Note: **SentencePiece** is a language-agnostic tokenizer library supporting both BPE and Unigram directly on raw Unicode streams without language-specific pre-tokenizers.)*

### Subword failure modes: spelling and glitch tokens
1. **Character blindness (the "strawberry" problem):** because BPE maps entire words or multi-letter chunks to atomic integer IDs, models cannot inspect constituent letters directly without memorizing spelling facts from text.
2. **Glitch tokens:** tokens added during BPE vocabulary construction on raw web text (e.g., Reddit usernames, numeric artifacts) that become rare or absent during actual model pretraining receive near-random embeddings—causing erratic hallucinations or repetitions across GPT, Llama, OLMo, and Qwen families.

![Left: subword fertility disparity across writing systems showing how non-Latin scripts pay 2–7× more tokens for the same meaning. Right: the Curse of Multilinguality under fixed model capacity.](../figures/tokenization-and-multilinguality.png)

*Schematic based on Petrov et al. (2023) & Conneau et al. (2020); original illustration.*

## Multilingual LMs, cross-lingual transfer, and two structural bottlenecks

Multilingual models (mBERT, XLM-R, mT5, modern frontier LLMs) train on dozens to 100+ languages in a shared representation space. Surprisingly, shared Transformer weights enable strong **zero-shot cross-lingual transfer**—fine-tuning on English NLI or QA transfers directly to other languages even with minimal shared vocabulary.

However, two deep bottlenecks persist:
1. **The Curse of Multilinguality (Conneau et al., 2020):** for a fixed model parameter budget and vocabulary size, adding languages initially boosts low-resource accuracy via positive cross-lingual transfer, but beyond a threshold ($\sim 15\text{–}20$ languages at modest scale) **capacity dilution** degrades *both* high-resource and low-resource performance unless model capacity and vocabulary scale up together.
2. **Tokenization unfairness (Petrov et al., 2023):** **subword fertility** (average tokens per word/parallel sentence) is heavily skewed toward English and Latin scripts. Non-Latin and lower-resource languages (Arabic, Hindi, Tamil, Burmese) can require **$2\text{–}7\times$ more tokens** for identical semantic content—simultaneously:
   - shrinking their effective context window by $2\text{–}7\times$,
   - inflating quadratic attention compute by $4\text{–}49\times$ and decode latency by $2\text{–}7\times$, and
   - multiplying commercial API billing costs for non-English users!

### Revisiting byte-level efficiency: MrT5
To capture byte-level fairness and zero-glitch robustness without paying full byte-length attention costs, **MrT5 (Merge-and-Delete ByT5, Kallini et al., 2025)** learns a differentiable **delete gate** inside encoder layers that dynamically compresses redundant byte states into shorter latent sequences—learning language-specific compression end-to-end without fixed subword dictionaries.

## Core insights

- **Tokenization dictates effective model capacity, speed, and equity:** fertility directly multiplies KV-cache footprint, prefill FLOPs, and autoregressive decode steps—making tokenizer design a first-order **AI systems & fairness** lever, not an afterthought.
- **Vocabulary size is an embedding-memory vs. sequence-length trade-off:** larger vocabularies ($|V|=128\text{K}\text{–}256\text{K}$ in Llama 3 / Qwen 3) shorten multilingual sequences and cut attention cost, at the price of larger input/output embedding tables and softmax projection FLOPs.
- **Learned dynamic compression bridges subwords and bytes:** hybrid/dynamic byte architectures (like MrT5 and Byte Latent Transformers) point toward tokenizer-free models that preserve exact character visibility while matching subword throughput.

*Based on CS224N Winter 2026 Guest Lecture 14 official slides (Julie Kallini).*
