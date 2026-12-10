# History of NLP and Word Vectors

**CS224N Winter 2026 · Part I (Foundations of Neural NLP)** · [中文版](../zh/01-history-of-nlp-and-word-vectors.md)  
[Slides: L1 History](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture01-history.pdf) · [Slides: L2 Word Vectors](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture02-wordvecs.pdf) · [Recordings: Spr24 L1](https://www.youtube.com/watch?v=DzpHeXVSC5I) · [Spr24 L2](https://www.youtube.com/watch?v=nBor4jfWetQ) · [Stanford notes 1](https://web.stanford.edu/class/cs224n/readings/cs224n_winter2023_lecture1_notes_draft.pdf) · [Notes 2](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes02-wordvecs2.pdf)

Assignment link: [Assignment 1 (`exploring_word_vectors.ipynb`)](../../asst1/exploring_word_vectors.ipynb).

> **Main idea:** NLP progressed from brittle symbolic rules to dense, continuous representations grounded in the distributional hypothesis—encoding word meaning as geometric directions learned either by local context prediction (Word2Vec) or global log-co-occurrence factorization (GloVe).

## Four eras of NLP

| Era | Period | Core paradigm | Key limitation overcome by next era |
| --- | --- | --- | --- |
| **1. Early Explorations** | 1950s–1960s | Rule-based MT, early Perceptrons, Shannon's information theory | Toy lexicons; rigid hand-coded translation rules failed on ambiguity |
| **2. Symbolic & Grammar Systems** | 1970s–1980s | Formal/unification grammars, logic-based semantics, SHRDLU | Brittle coverage outside narrow microworlds; manual knowledge engineering |
| **3. Statistical NLP ("StatNLP")** | 1990s–2010s | Probabilistic models, $n$-grams, HMMs, CRFs, treebanks, SVMs | Sparse discrete features; heavy hand-crafted feature pipelines |
| **4. Deep Learning & LLMs** | 2012–present | Distributed representations, neural seq2seq, Transformers, foundation models | Shifted bottlenecks to compute, memory bandwidth, data saturation, and reasoning |

## From discrete symbols to distributional word vectors

Representing words as **one-hot vectors** $e_w\in\{0,1\}^{|V|}$ makes every pair of distinct words orthogonal ($e_{\text{motel}}^\top e_{\text{hotel}}=0$), discarding semantic similarity and scaling linearly with vocabulary size $|V|$. Hand-built taxonomies like WordNet miss nuances, new slang, and subjective similarity.

**Distributional semantics** (Firth, 1957: *"You shall know a word by the company it keeps"*) instead represents each word as a dense vector $v_w\in\mathbb R^d$ ($d\ll |V|$) optimized so words appearing in similar contexts share similar vectors.

### Word2Vec: Skip-gram and Negative Sampling

Given a corpus $w_1,\dots,w_T$ and window radius $m$, **Skip-gram** predicts surrounding context words $w_{t+j}$ from center word $w_t$ by minimizing average negative log-likelihood:

$$
J(\theta)=-\frac{1}{T}\sum_{t=1}^{T}\sum_{\substack{-m\le j\le m\\ j\ne 0}}\log P(w_{t+j}\mid w_t;\theta),\qquad
P(o\mid c)=\frac{\exp(u_o^\top v_c)}{\sum_{w\in V}\exp(u_w^\top v_c)}
$$

where each word carries a center vector $v_w$ and an outside/context vector $u_w$. Computing the softmax denominator costs $O(|V|\cdot d)$ per token—prohibitive for large vocabularies. **Skip-gram with Negative Sampling (SGNS)** replaces the full softmax with binary logistic regressions distinguishing the true pair $(c,o)$ from $K$ noise words drawn from the unigram distribution raised to $3/4$, $P_n(w)\propto U(w)^{3/4}$ (upweighting rarer words):

$$
\boxed{J_{\mathrm{SGNS}}(c,o)=-\log\sigma(u_o^\top v_c)-\sum_{k=1}^{K}\mathbb E_{w_k\sim P_n}\bigl[\log\sigma(-u_{w_k}^\top v_c)\bigr]}
$$

This drops per-step complexity from $O(|V|\cdot d)$ to $O(K\cdot d)$ (typically $K\in[5,20]$), while sparse SGD updates only the rows touched in each window.

![Left: Skip-gram with Negative Sampling replaces O(|V|·d) softmax with O(K·d) binary logistic objectives. Right: linear semantic parallelogram geometry encoded by word vectors and GloVe log co-occurrence ratios.](../figures/word-vectors-and-glove.png)

*Synthetic data; original illustration.*

## Co-occurrence counts, SVD, and GloVe

Instead of iterating over local windows, count-based methods build a global word–word co-occurrence matrix $X$ ($X_{ij}$ = count of word $j$ near word $i$), scale counts (e.g., $\log$/PMI) to tame high-frequency stop words, and factorize via truncated SVD. However, raw $X$ scales poorly with $|V|^2$ and SVD costs $O(|V|^3)$.

**GloVe (Global Vectors)** bridges count-based statistics and predictive linear geometry. Ratios of co-occurrence probabilities $P_{ik}/P_{jk}$ cleanly separate relevant probes from irrelevant ones; encoding these ratios as vector differences yields a weighted least-squares objective over nonzero entries of $X$:

$$
\boxed{J_{\mathrm{GloVe}}=\sum_{i,j=1}^{|V|} f(X_{ij})\bigl(u_i^\top v_j + b_i + \tilde b_j - \log X_{ij}\bigr)^2,\qquad f(x)=\min\!\bigl((x/x_{\max})^\alpha,\,1\bigr)}
$$

The weighting function $f(X_{ij})$ caps frequent stop-word pairs and skips $X_{ij}=0$, training fast on global corpus statistics.

### Evaluation and polysemy

- **Intrinsic evaluation:** word analogies ($v_b - v_a + v_c \approx v_d$, e.g., `king - man + woman ≈ queen`) and human similarity correlations (WordSim-353). Fast to run, but not guaranteed to predict downstream gains.
- **Extrinsic evaluation:** plugging embeddings into real tasks (NER, parsing, QA). Slower, yet definitive.
- **Static embedding limitation:** a single vector conflates multiple word senses (e.g., *pike* as fish, road, or weapon) as a weighted superposition—motivating **contextualized representations** in RNNs and Transformers.

## Core insights

- **Unified theory of embeddings:** SGNS implicitly factorizes a shifted Pointwise Mutual Information (PMI) matrix, uniting predictive neural embeddings and global count factorization under one algebraic lens.
- **Geometry encodes relational meaning:** Linear offsets in embedding space capture syntactic and semantic analogies because log-probability ratios become vector subtractions.
- **Static embeddings are the input table of every modern LLM:** The $|V|\times d$ token embedding lookup table (and its tied unembedding projection) remains the first and last layer of Transformer LLMs, while deep contextual layers solve polysemy.

*Based on CS224N Winter 2026 official slides (Lectures 1–2), Stanford reading notes 1–2, and Stanford Online Spring 2024 recordings.*
