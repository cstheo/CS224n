# Open Questions in NLP 2026: Prolonged RL, Synthetic Data, and RLP

**CS224N Winter 2026 · Part IV (Frontier Topics & Special Lectures)** · [中文版](../zh/15-open-questions-in-nlp-2026.md)  
[Slides: L19 Open Questions 2026](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture19-open-questions.pdf) · [Recording: Spr24 L18](https://www.youtube.com/watch?v=NxH0Y78xcF4)

Review first: [Decoding and reasoning I](10-decoding-and-reasoning-rl.md), [Reasoning II: systems & test-time compute](11-reasoning-systems-long-context-and-test-time-compute.md).

> **Main idea:** As high-quality internet text saturates, *"the era of brute-force scaling is over; the era of smart scaling begins"*—advancing intelligence through **prolonged entropy-controlled RL (ProRL)**, **gradient-diversified synthetic data (Prismatic Synthesis)**, and **Reinforcement as a Pretraining Objective (RLP)** that bakes thinking directly into pretraining.

## From brute-force scaling to smart scaling

Public web text is finite and largely exhausted. Following Ilya Sutskever's NeurIPS 2024 thesis, Lecture 19 frames three levers to transcend brute-force pretraining scaling—enabling **smaller, open models** to punch far above their parameter class:
1. **Learn better & faster from limited data** (novel objectives & architectures).
2. **Synthesize high-diversity data** beyond the static internet distribution.
3. **Reason beyond the training distribution** via sustained exploration and test-time compute.

## 1. ProRL: Prolonged RL expands reasoning boundaries (NeurIPS 2025)

A sharp critique of RLVR claimed that RL only *sharpens* Pass@1 while *hurting* Pass@$K$ compared to the base model—implying RL cannot discover genuinely new capabilities beyond pretraining. **ProRL** (NVIDIA / NeurIPS 2025) proved that conclusion holds only for *short, entropy-collapsed RL*, not **prolonged, entropy-stabilized RL**:

- **Dynamic entropy control on DAPO:** keeping $\epsilon_{\mathrm{low}}=0.2$ while dynamically adjusting $\epsilon_{\mathrm{high}}$ prevents premature entropy collapse without losing exploitation (suppression of negative advantages).
- **Periodic reference-policy reset:** resetting $\pi_{\mathrm{ref}}$ whenever KL grows too large unlocks continuous multi-stage progress (keeping responses $\le 8\text{K}$ early for efficiency, extending context in final stages).
- **Outcome:** trained on a compact **1.5B** model (`Nemotron-Reasoning-1.5B`), ProRL achieves **log-linear gains in both Pass@1 and Pass@16**, matching or surpassing the **$4.5\times$ larger DeepSeek-R1-7B**—especially on out-of-domain reasoning gym tasks where the base model started near zero.

![Left: ProRL dynamic entropy control and periodic reference resets expanding both Pass@1 and Pass@16 versus naive RLVR collapse. Right: RLP (ICLR 2026) replacing vanilla next-token prediction with verifier-free information-gain RL over latent thoughts during pretraining.](../figures/open-questions-2026-rlp.png)

*Schematic based on CS224N Winter 2026 Lecture 19 (Yejin Choi); original illustration.*

## 2. Prismatic Synthesis: gradient-diversified synthetic data (NeurIPS 2025)

Naive synthetic data generation suffers from **mode collapse** and relies on massive proprietary teacher models. **Prismatic Synthesis** treats diversity geometrically in **gradient space**:
- For each candidate reasoning pair $(x,y)$, compute its loss gradient $\nabla_\theta \log P(y\mid x)$ on a small reference model and project via **Rademacher random projection** to a 1024-dim vector—capturing the *functional reasoning mapping* from input to output rather than surface lexical overlap.
- Measure dataset diversity using the **G-Vendi Score** (Vendi Score over gradient embeddings), which strongly predicts out-of-distribution generalization.
- Overgenerate from a modest teacher (`R1-32B`), apply majority-vote quality filtering + gradient-diversity selection: **PrismMath-7B** beats `OpenThinker2-7B` and `R1-distill-7B` using a **$20\times$ smaller teacher** and **zero human-labeled answers**.

## 3. RLP: Reinforcement as a Pretraining Objective (ICLR 2026)

Standard pipelines treat reasoning as an afterthought (Pretraining $\to$ SFT $\to$ RLVR). **Front-Loading Reasoning (FLR, ICLR 2026)** showed that injecting diverse reasoning early in pretraining builds an irreplaceable foundation (+16% base gain) that doubling SFT data later *cannot* replicate.

**RLP** goes one step further—making **exploratory chain-of-thought an intrinsic pretraining objective** over ordinary raw web text without any external verifier:
1. Before predicting next token $x_t$ from context $x_{<t}$, sample a latent thought $c_t$ (`<think>...</think>`).
2. Score $c_t$ by **information gain** against a slow-moving **EMA "no-think" teacher** $\bar p_\phi$ ($\phi\leftarrow\tau\phi+(1-\tau)\theta,\;\tau=0.999$):

$$
\boxed{r(c_t) = \log p_\theta(x_t \mid x_{<t}, c_t) - \log \bar p_\phi(x_t \mid x_{<t})}
$$

3. Update *only* the thought tokens via clipped GRPO-style group-relative advantages.

| Property | Standard Pretraining (NTP) | Post-training RLVR | RLP (Pretraining RL) |
| --- | --- | --- | --- |
| **Reward / supervision** | Dense next-token cross-entropy | Sparse outcome verifier (math/code only) | **Dense, verifier-free** information gain on *any* text |
| **Role of reasoning** | Implicit pattern completion | Post-hoc add-on | Explicit exploratory action from pretraining onward |
| **Compounding effect** | Baseline | Limited by base model's latent habits | **+19% over Base / +14% FLOP-matched over CPT**; compounds after SFT + RLVR |

Even on a **12B** model trained on **200B fewer tokens** (FLOP-matched), RLP delivers a **+35% average reasoning gain** and retains a persistent margin after identical SFT + RLVR post-training.

## Core insights

- **Algorithms and data geometry can beat $4\text{–}20\times$ raw parameter scale:** ProRL (1.5B matching 7B), Prismatic Synthesis (32B teacher beating 671B-distilled baselines), and RLP (+14% FLOP-matched over continual pretraining) show that *how* compute is spent now dominates *how much* compute is spent.
- **RL is implicit synthetic data generation—and pretraining is becoming RL:** blurring the boundary between pretraining and post-training (via RLP and mid-training reasoning injection) extracts far more intelligence per finite human token.
- **New horizon for AI Infra (connecting to CS336 & storage research):** moving from static sequential NTP pretraining to **RLP, ProRL, and long-CoT exploration** turns pretraining itself into a dynamic rollout-and-KV-cache-heavy workload—making high-throughput inference/training co-design, prefix KV sharing, and heterogeneous memory tiers central to the next era of NLP.

*Based on CS224N Winter 2026 official slides (Lecture 19, Yejin Choi) and Stanford Online Spring 2024 recording (Lecture 18).*
