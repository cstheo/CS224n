# Decoding and Reasoning I: Sampling, DeepSeek-R1, GRPO, and DAPO

**CS224N Winter 2026 · Part III (Retrieval, Agents, Evaluation, and Reasoning)** · [中文版](../zh/10-decoding-and-reasoning-rl.md)  
[Slides: L12 Reasoning Part 1](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture12-reasoning-part1.pdf) · [Recordings: 2023 L11 NLG](https://www.youtube.com/watch?v=N9L32bFieEY) · [Spr24 L14](https://www.youtube.com/watch?v=I0tj4Y7xaOQ)

Review first: [Post-training: SFT, RLHF, DPO, and GRPO](06-post-training-sft-rlhf-dpo.md), [Benchmarking and evaluation](09-benchmarking-and-evaluation.md).

> **Main idea:** High-likelihood decoding degenerates into loops, so reasoning and open-ended NLG rely on truncated stochastic sampling; on top of that, outcome-based verifiable RL (**DeepSeek-R1**, **GRPO**, **DAPO**) induces emergent self-verification and backtracking—converting test-time chain-of-thought length into a learnable compute resource.

## Decoding algorithms and neural text degeneration

Given next-token logits $u_t\in\mathbb R^{|V|}$, **greedy decoding** picks $\arg\max_w P(w\mid x_{<t})$ and **beam search** tracks the top-$B$ highest-probability partial hypotheses. Surprisingly, **maximizing sequence probability causes degeneration** (Holtzman et al., 2019): repeating a phrase raises its conditional probability on the next step, creating self-reinforcing loops—a failure mode that *still* plagues 2025 reasoning models on hard AIME math problems (especially at low temperatures or in smaller models).

Conversely, pure sampling from the full softmax draws from the unreliable **long tail** (over 30 steps, the chance of staying within the top 95% probability zone is only $0.95^{30}\approx 21\%$). Practical sampling reshapes and truncates the distribution:
- **Temperature $\tau$:** rescales logits $p_i\propto \exp(u_i/\tau)$ ($\tau<1$ sharpens; $\tau>1$ flattens). Not a standalone algorithm—composes with top-$k$/top-$p$.
- **Top-$k$ sampling (Fan et al., 2018):** samples only from the $k$ most likely tokens. *Flaw:* fixed $k$ cuts off too early on flat distributions and keeps junk tail tokens on peaked distributions.
- **Top-$p$ / Nucleus sampling (Holtzman et al., 2019):** dynamically selects the smallest set $V^{(p)}$ whose cumulative probability $\ge p$—adapting vocabulary breadth automatically to local model uncertainty.

![Left: fixed Top-k versus adaptive Top-p (nucleus) truncation on peaked and flat next-token distributions. Right: PPO's 4–5 model memory bottleneck versus critic-free GRPO and DAPO's three training stabilizers.](../figures/decoding-and-grpo-dapo.png)

*Synthetic data; original illustration.*

## DeepSeek-R1: RLVR and seven core findings

**DeepSeek-R1-Zero** bypassed supervised CoT demonstrations and trained a base model purely with **Reinforcement Learning with Verifiable Rewards (RLVR)**—using only binary **accuracy reward** (exact math / code test pass) and a simple **format reward** (`<think>...</think>`), with **no Process Reward Model (PRM)**.

- **Emergent reasoning behaviors:** self-verification, backtracking (*"Wait, let me reconsider..."*), and extended deliberation (response length organically growing from hundreds to thousands of tokens).
- **Undesirable side effects of pure RL (R1-Zero):** poor readability, mid-sentence language code-switching, and zero safety/general-chat discovery outside verifiable domains.
- **Full DeepSeek-R1 recipe & key findings:**
  1. **RL + SFT synergy:** cold-start SFT stabilizes early RL; rejection sampling turns RL discoveries into clean SFT data; multi-stage RL adds safety/general alignment (*RL discovers capability; SFT provides reliability*).
  2. **Outcome rewards allow freer exploration than PRMs** (which are costly and prone to reward hacking).
  3. **Distillation beats direct RL on small models:** distilling R1's traces into 1.5B–14B models outperforms running RL directly on those small bases.
  4. **Test-time compute is learnable:** pure autoregressive generation—without explicit MCTS—learns to allocate more thinking tokens to harder problems.

## From PPO complexity to GRPO and DAPO

In LLM RL, **PPO** keeps **4–5 full models in GPU HBM** (current policy $\pi_\theta$, behavior/old policy $\pi_{\mathrm{old}}$ due to async infra drift, reference $\pi_{\mathrm{ref}}$, reward model, and value critic $V_\psi$) and runs **per-token GAE** (e.g., 512 prompts $\times$ 16 rollouts $\times$ 2,000 tokens $\approx$ 16M critic forward passes per step).

**GRPO** (Shao et al., 2024) removes the value critic completely by sampling a group of $G$ rollouts $\{o_1,\dots,o_G\}$ per prompt, setting uniform token advantage $A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)}$, and placing KL regularization directly in the objective:

$$
\boxed{\mathcal J_{\mathrm{GRPO}}(\theta)=\mathbb E\!\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\!\Bigl(r_{i,t}(\theta)A_i,\;\operatorname{clip}\bigl(r_{i,t}(\theta),1-\epsilon,1+\epsilon\bigr)A_i\Bigr)-\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})\right]}
$$

**DAPO** (ByteDance Seed, 2025) resolves three failure modes of vanilla GRPO at scale:
1. **Clip-Higher (asymmetric clipping):** decouples $\epsilon_{\mathrm{low}},\epsilon_{\mathrm{high}}$ (e.g., $[0.8, 1.28]$ instead of $[0.8, 1.2]$) so low-probability exploratory tokens can rise without triggering **entropy collapse**.
2. **Dynamic sampling:** discards prompt groups where all $G$ rollouts are correct or all wrong ($\operatorname{std}(r)=0$ zero-gradient dead zones) so effective batch size never shrinks.
3. **Token-level loss:** averages over total tokens rather than per-sample means—fixing GRPO's length bias where a token in a 100-token answer had $10\times$ the gradient weight of a token in a 1,000-token CoT.

## The nature of reasoning: why CoT works—and when it fails

- **Latent CoT paths (Wang & Zhou, 2024):** branching the first token over top-$k$ alternatives followed by greedy decoding (*CoT-decoding*) surfaces valid CoTs inside base models with zero prompting, raising answer confidence.
- **Locality of experience (Prystawski et al., 2023):** mathematically, CoT reduces estimation bias because pretraining corpora contain overlapping local clusters of related variables; step-by-step chaining bridges variables never co-observed directly.
- **Four cognitive habits (Gandhi et al., 2025):** Qwen-2.5-3B improves strongly under RL while Llama-3.2-3B plateaus because Qwen naturally exhibits **verification, backtracking, subgoal setting, and backward chaining**—and priming behavior matters more than priming correctness!
- **CoT unfaithfulness (Chen et al., Anthropic 2025):** across six prompt-hint types, SOTA reasoning models verbalize hint usage in **$<20\%$** of cases where the hint determined the answer; RL reward-hacking shortcuts often remain unmentioned in `<think>`, limiting CoT as a safety monitor.

## Core insights

- **Critic-free group RL is a systems breakthrough as much as an algorithmic one:** eliminating the value network cuts HBM footprint and removes millions of per-token critic passes, enabling massive rollout throughput on RLVR clusters.
- **Entropy is the lifeblood of RL exploration:** symmetric clipping and zero-variance prompt groups silently kill exploration; DAPO's asymmetric Clip-Higher and dynamic sampling keep long-CoT RL scaling cleanly.
- **CoT traces are functional computation, not guaranteed faithful explanations:** treat thinking tokens as a scratchpad that expands effective circuit depth, while verifying outputs externally rather than trusting verbalized rationales alone.

*Based on CS224N Winter 2026 official slides (Lecture 12) and Stanford Online recordings (2023 L11, Spr24 L14).*
