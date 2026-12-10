# Benchmarking, Metrics, and LLM Evaluation

**CS224N Winter 2026 · Part III (Retrieval, Agents, Evaluation, and Reasoning)** · [中文版](../zh/09-benchmarking-and-evaluation.md)  
[Slides: L11 Evaluation](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture11-evaluation.pdf) · [Recording: Spr24 L11](https://www.youtube.com/watch?v=TO0CqzqiArM)

Review first: [RAG, tool use, and language agents](08-rag-tool-use-and-agents.md). Assignment link: [Assignment 4 (LLM Evals, Judge & Red-Teaming)](../../asst4/README.md).

> **Main idea:** Evaluation defines the optimization target of the entire field—yet static benchmarks saturate rapidly due to spurious shortcuts and web contamination, forcing modern NLP toward harder dynamic/behavioral benchmarks, LLM-as-a-judge (with strict bias controls), and information-theoretic diversity/divergence metrics.

## Evolution and shrinking shelf-life of NLP benchmarks

Historically, a single benchmark guided years of progress; today, frontier models saturate benchmarks within months:

| Generation | Landmark benchmarks | What changed | Why it saturated / broke |
| --- | --- | --- | --- |
| **Narrow task & NLU** | SQuAD 1/2, GLUE, SuperGLUE | Span extraction + unanswerable QA; multi-task NLU leaderboards | Models exploited lexical overlap & annotation artifacts; surpassed human baselines rapidly |
| **Broad multitask knowledge** | **MMLU** (57 subjects), GSM8K, HELM | Evaluated general-purpose LLMs across breadth, calibration, fairness, efficiency | Web data contamination, noisy multiple-choice items, >90% frontier saturation |
| **Expert & frontier reasoning** | **GPQA** ("Google-proof" PhD QA), **HLE** (*Humanity's Last Exam*) | PhD-written questions resistant to web search and shallow pattern matching | Still static once released; demands continuous dynamic & agentic evals |

### Desiderata and common pitfalls of benchmark design
- **Spurious shortcuts ("Right for the Wrong Reasons"):** models exploit statistical artifacts rather than true linguistic competence—e.g., **HANS** (*Heuristic Analysis for NLI Systems*) showed NLI models with >90% MNLI accuracy collapsed near 0% when lexical overlap or subsequence heuristics were inverted.
- **Adversarial & dynamic benchmarks:** model-in-the-loop collection (e.g., Dynabench, Adversarial NLI) and fresh time-stamped tasks combat both shortcut exploitation and **train/test web contamination**.
- **Behavioral testing (CheckList):** tests invariance (paraphrase/typo stability), directional expectations, and minimum functionality rather than relying solely on aggregate test accuracy.

![Left: rapid saturation timeline from GLUE and MMLU to GPQA and Humanity's Last Exam. Right: taxonomy of model-free, embedding, LLM-judge, and distributional evaluation metrics alongside core pitfalls.](../figures/evaluation-metrics-landscape.png)

*Schematic; original illustration.*

## Evaluation metrics: from $n$-grams to LLM judges and information theory

Open-ended generation has many valid answers, making exact string matching insufficient.

1. **Model-free lexical metrics (Exact Match, F1, BLEU, ROUGE):** measure $n$-gram overlap against reference texts. Cheap and deterministic, but blind to valid paraphrases, factual polarity flips, and semantic equivalence.
2. **Embedding-based reference metrics (BERTScore):** match candidate and reference tokens via contextual cosine similarity. Captures paraphrases, yet often washes out critical factual errors (e.g., assigning high similarity to *"born in 1942"* vs. *"born in 1952"*).
3. **Reference-free & LLM-as-a-Judge (AlpacaEval, Chatbot Arena):** use a strong judge LLM (or human pairwise Elo rankings) to score helpfulness and correctness without fixed references. Fast and scalable, but vulnerable to **systematic judge biases**:
   - **Length bias:** judges favor verbose, markdown-heavy answers.
   - **Position bias:** favoring the first (or second) option in A/B prompts (mitigate by swapping order).
   - **Self-preference bias:** models rate their own family's style higher than competitors'.
4. **Information-theoretic distributional & diversity metrics:**
   - **MAUVE (Pillutla et al., 2021):** measures the area under the **divergence frontier** between human text $P$ and generated text $Q$ (balancing Type I *hallucination/low-precision* errors vs. Type II *mode-collapse/low-recall* errors where plain KL diverges on disjoint supports).
   - **Vendi Score & G-Vendi Score:** computes the effective number of unique items as the exponential Shannon entropy of the eigenvalues of a similarity kernel matrix $K/n$:
     $$\boxed{\operatorname{VS}(K) = \exp\!\left(-\sum_{i=1}^{n}\lambda_i\log\lambda_i\right)}$$
     **G-Vendi** applies this over model gradient embeddings to measure true reasoning diversity and predict out-of-distribution generalization.

## Red-teaming and human evaluation limits

Even **human evaluation**—long treated as the gold standard—suffers from annotator disagreement, surface-style preference (favoring fluent wrong answers over terse right ones), and non-reproducibility. **Red-teaming** (explored hands-on in `asst4`) proactively probes safety, jailbreaks, and worst-case failures rather than average-case accuracy.

## Core insights

- **Goodhart's Law governs leaderboards:** once a benchmark becomes an optimization target, climbing its score diverges from real-world capability via contamination, prompt overfitting, and judge gaming.
- **No single metric suffices:** rigorous evaluation pairs **verifiable execution/accuracy checks** (code tests, exact math) with **calibrated bias-controlled judges**, **behavioral stress tests**, and **diversity/divergence diagnostics** (Vendi/MAUVE).
- **Length-controlled and pairwise protocols are mandatory for LLM judges:** always randomize A/B order, control for response length, and audit judge agreement against expert human rubrics.

*Based on CS224N Winter 2026 official slides (Lecture 11) and Stanford Online Spring 2024 recording (Lecture 11).*
