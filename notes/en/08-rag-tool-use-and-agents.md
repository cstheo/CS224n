# Retrieval-Augmented Generation, Tool Use, and Language Agents

**CS224N Winter 2026 · Part III (Retrieval, Agents, Evaluation, and Reasoning)** · [中文版](../zh/08-rag-tool-use-and-agents.md)  
[Slides: L10 RAG & Agents](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf) · [Recording: Spr24 L14](https://www.youtube.com/watch?v=I0tj4Y7xaOQ)

Review first: [Efficient adaptation: prompting and PEFT](07-prompting-and-peft.md).

> **Main idea:** Parametric weights alone are static, finite, and prone to hallucination; **RAG** decouples world knowledge into an updatable non-parametric index, while **Language Agents (ReAct / Tool Use)** close the perception–reasoning–action loop over external environments—creating brand-new prefix-reuse and tool-wait I/O workloads for AI systems.

## Open-domain QA and Retrieval-Augmented Generation (RAG)

Storing all facts inside neural weights fails when knowledge updates daily, spans private enterprise corpora, or demands verifiable provenance. **RAG** pairs a **non-parametric memory** (searchable document store) with a **parametric reader/generator** (LLM), conditioning generation on retrieved passages $z_1,\dots,z_k$:

$$
P(y\mid x) \approx \sum_{z\in\operatorname{TopK}(x)} P_\eta(z\mid x)\, P_\theta(y\mid x, z)
$$

### Retrievers: fast vs. accurate (the two-stage pipeline)

| Retriever class | Scoring mechanism | Speed / Indexing | Trade-off |
| --- | --- | --- | --- |
| **Sparse lexical (BM25)** | Inverted index over exact term frequency / IDF | Sub-millisecond CPU | Excels on exact IDs/rare names; misses synonyms |
| **Dense Bi-Encoder (DPR)** | Independent encodings $s(q,d)=E_Q(q)^\top E_P(d)$ + ANN search (FAISS/HNSW) | Millisecond over millions of passages | Semantic matching; compresses passage to 1 vector |
| **Late Interaction (ColBERT)** | Pre-computed token vectors; MaxSim $\sum_i \max_j q_i^\top d_j$ | Fast with large vector index | Higher fidelity than single-vector DPR; heavier storage |
| **Cross-Encoder Reranker** | Joint self-attention over `[q; d]` | Slow ($O(K)$ forward passes) | Highest precision; used only to rerank top-100 → top-5 |

- **Joint & generative training:** systems like **REALM**, **RAG** (Lewis et al., 2020), and **Fusion-in-Decoder (FiD)** train retriever and reader end-to-end (or fuse encoded passages in the decoder) so retrieval optimizes downstream answer likelihood rather than surface similarity.
- **Lost in the Middle (Liu et al., 2023):** even long-context LLMs exhibit a sharp **U-shaped accuracy curve**—attending reliably to documents placed at the **start (primacy)** or **end (recency)** of the prompt while accuracy drops sharply when gold evidence sits in the middle, and performance saturates after $\sim 10\text{–}20$ retrieved passages.
- **Attribution & verification (RARR):** *Research and Revise* (Guo et al., 2023) queries search engines to verify claims in an LLM's draft and minimally edits unsupported spans to attach grounded citations.

![Left: Lost in the Middle U-shaped multi-document QA curve motivating rerankers. Right: ReAct Thought–Action–Observation agent loop and its AI Infra storage/KV-offload implications.](../figures/rag-and-react-agent.png)

*Schematic based on Liu et al. (2023); original illustration.*

## Language agents: from words to action

A **Language Agent** embeds an LLM inside an interactive loop with four core components:
1. **Policy / Reasoning engine (LLM):** plans subgoals, selects actions, and reflects on errors.
2. **Tools & Actions:** search engines, code interpreters, shell sandboxes, SQL/APIs (**Toolformer** trains models via self-supervised API filtering to decide *when* and *how* to call tools).
3. **Memory:** short-term working context (conversation + observations) and long-term external episodic/semantic stores (vector/graph memory).
4. **Environment & Grounding:** returns real observations $o_t$ (compiler errors, web pages, test outputs) that prevent ungrounded hallucination.

### ReAct: Synergizing Reasoning and Acting (Yao et al., 2022)
- **CoT alone (Reason without Act)** hallucinates intermediate facts because it cannot inspect external state.
- **Act alone (without Thought)** loses high-level goal tracking and fails on multi-hop planning.
- **ReAct** interleaves verbal **Thought** ($z_t$), executable **Action** ($a_t$), and grounded **Observation** ($o_t$) trajectories: $(z_1, a_1, o_1, z_2, a_2, o_2, \dots)$. Extensions like **Reflexion** add verbal self-critique stored in episodic memory across retries.

## Core insights

- **Decouple computation from storage:** RAG offloads volatile, long-tail, and private knowledge out of expensive parametric weights into cheap updatable storage—turning fact updates from retraining into index insertions.
- **Retrieval precision beats context stuffing:** because of *Lost in the Middle* and quadratic prefill cost, high-precision two-stage retrieval (hybrid BM25 + dense ANN → cross-encoder reranking) outperforms dumping 100 raw passages into the prompt.
- **Agent workloads reshape AI storage & memory systems (AI Infra lens):** multi-turn ReAct loops generate (1) massive **shared read-only prefixes** ideal for **RadixAttention / prefix KV caching**, (2) **100 ms–10 s tool-execution I/O bubbles** ideal for asynchronously offloading and prefetching KV caches across HBM ↔ DRAM/NVMe/HBF, and (3) fine-grained random ANN reads for long-term RAG memory.

*Based on CS224N Winter 2026 official slides (Lecture 10) and Stanford Online Spring 2024 recording (Lecture 14).*
