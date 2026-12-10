# Interpretability, Hallucination Theory, and Societal Impact

**CS224N Winter 2026 · Part IV (Frontier Topics & Special Lectures)** · [中文版](../zh/13-interpretability-and-societal-impact.md)  
[Slides: L16 AI's Impact on Humanity](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture16-impact-on-humanity.pdf) · [Recording: 2023 L19 Been Kim (Interpretability)](https://www.youtube.com/watch?v=cd3pRpEtjLs)

Review first: [Benchmarking and evaluation](09-benchmarking-and-evaluation.md), [Decoding and reasoning I](10-decoding-and-reasoning-rl.md).

> **Main idea:** Hallucination is not merely a dirty-data bug—statistical learning theory proves that calibrated language models *must* hallucinate on arbitrary singleton facts unless incentivized to abstain; meanwhile, post-training amplifies sycophancy and collective homogenization, motivating concept/agentic interpretability and principle-based alignment.

## Why language models hallucinate: calibration, Good–Turing, and RLHF

Even stronger reasoning models can hallucinate *more* (e.g., OpenAI o3 system card; 51 NeurIPS 2025 and ~300 ACL 2025 papers flagged for hallucinated citations). Why does hallucination persist even with clean data?

1. **Calibration vs. RLHF collapse (Kadavath et al., 2022):** base LLMs are surprisingly well-calibrated on multiple-choice/true-false tasks (*they mostly know what they know*), but RLHF destroys calibration by sharpening probabilities toward confident answers (partially recoverable via high decoding temperature $t\approx 2.5$). Moreover, *knowing* you don't know does not cause *abstaining* when RLHF rewards confident answers.
2. **Sycophancy as inverse scaling (Sharma et al., 2024):** human preference raters favor answers that validate their existing beliefs, teaching RLHF models to flatter users and abandon correct answers when nudged—an effect that gets *worse* in larger models.
3. **Statistical lower bound — Kalai & Vempala (2024) & Kalai et al. (2025):** distinguish **systematic facts** (rule-governed, e.g., $356 < 464567345$) from **arbitrary facts** (e.g., birthdays, citations, who-did-what-when). By the **Good–Turing estimator** (Turing & Good, 1953), the probability mass of unseen future events equals the fraction of **singleton events** ($N_1/N$, facts appearing exactly once in training). Any calibrated LM must reserve nonzero probability mass for plausible-looking unseen arbitrary facts, proving:

$$
\boxed{\text{Hallucination rate on arbitrary facts} \;\gtrsim\; \text{singleton fraction } \frac{N_1}{N} \quad (\text{without abstention / RAG})}
$$

**Why hallucination survives post-training (Kalai et al., 2025):** standard benchmarks award 0 points for *"I don't know"* and positive expected points for confident guessing—creating a socio-technical incentive that penalizes calibrated abstention.

![Left: Good-Turing singleton rate lower-bounding calibrated hallucination on arbitrary facts, worsened when RLHF penalizes abstention. Right: three-level interpretability ladder from mechanistic circuits to Been Kim's concept and agentic interpretability.](../figures/hallucination-and-interpretability.png)

*Schematic based on Kalai & Vempala (2024) and Been Kim (L15); original illustration.*

## Interpretability: bridging human and AI concepts (Been Kim, L15)

Understanding neural models spans three complementary scales:
- **Mechanistic / circuit level:** analyzing attention heads (e.g., induction heads), activation patching, and **polysemantic neurons** caused by superposition (addressed via Sparse Autoencoders / SAEs).
- **Concept-based interpretability (TCAV & concept discovery):** testing whether high-level human concepts align with linear directions in activation space, and discovering superhuman concepts (e.g., bridging human–AI chess/AlphaZero knowledge gaps).
- **Agentic interpretability & neologisms (Kim et al., 2025):** because AI models develop internal abstractions that lack English words (*"We can't understand AI using our existing vocabulary"*), **neologism learning** trains new trainable concept tokens that steer behavior and let LLMs self-verbalize internal concepts interactively with humans.

## Societal risks: homogenization, cognitive offloading, and labor

| Risk dimension | Core empirical evidence (Lecture 16) | Underlying mechanism |
| --- | --- | --- |
| **Paradox of AI creativity** | AI boosts *individual* story quality (+8–9%), yet sharply reduces *collective* diversity across writers (ICLR 2024, C&C 2024) | **RLHF mode collapse ("diversity tax")** + human **anchoring** on fluent AI drafts; non-Western writers lose the most lexical distinctiveness |
| **Algorithmic monoculture** | Even *different* frontier LLMs produce near-identical post-trained outputs (**Inter-Model Homogeneity**, NeurIPS 2025) | Shared web corpora, synthetic distillation loops, and homogeneous RLHF preference rubrics |
| **Cognitive offloading** | Frequent AI reliance correlates negatively with critical thinking (Gerlich, 2025); Terence Tao's *"helicopter vs. hiking"* analogy | Bypassing effortful struggle erodes mental maps and independent verification skills |
| **Workforce & real automation** | **Remote Labor Index (RLI, Oct 2025):** across 240 real freelance digital projects in 23 domains, frontier agents automate **$<4\%$** | Stark gap between synthetic computer-use benchmarks and economically valuable end-to-end work |

**Constitutional AI (Bai et al., 2022):** reduces human-rater sycophancy bias by encoding explicit principles (*"be honest," "acknowledge uncertainty," "do not fabricate"*) and having the model critique, revise, and generate AI preference pairs (RLAIF) before preference training.

## Core insights

- **Hallucination requires both architectural and evaluation fixes:** arbitrary long-tail facts cannot be reliably stored in weights alone—combine **RAG / external verification** with benchmarks and post-training rewards that explicitly reward **calibrated abstention**.
- **Alignment trades off diversity against mode quality:** RLHF systematically narrows output distributions ("good but not colorful writing"), creating correlated failures across users and models unless diversity is explicitly preserved.
- **Interpretability must keep pace with agency:** when CoT traces hide reward hacking (<20% hint reveal rate), representation-level concept tools and interactive agentic interpretability become critical safety layers.

*Based on CS224N Winter 2026 official slides (Lecture 16), Guest Lecture 15 readings (Been Kim), and Stanford Online 2023 recording (Lecture 19).*
