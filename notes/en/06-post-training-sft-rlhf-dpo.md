# Post-training: Instruction Tuning, RLHF, DPO, and GRPO

**CS224N Winter 2026 · Part II (Pretraining, Post-training, and Adaptation)** · [中文版](../zh/06-post-training-sft-rlhf-dpo.md)  
[Slides: L8 Post-training](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture08-posttraining.pdf) · [Slides: L9 Part 1 (DPO & GRPO)](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture09-peft.pdf) · [Recordings: Spr24 L10](https://www.youtube.com/watch?v=35X6zlhoCy4) · [Spr24 L15](https://www.youtube.com/watch?v=dnF463_Ar9I)

Review first: [Pretraining, scaling, and data](05-pretraining-scaling-and-data.md).

> **Main idea:** Pretraining optimizes next-token likelihood over internet documents, not helpfulness or safety; post-training aligns base models into assistants via **Instruction SFT** followed by preference or reward optimization (**RLHF/PPO**, **DPO**, and **GRPO**) constrained by a KL anchor to prevent reward hacking.

## Why language modeling $\ne$ assisting users

A pretrained base model predicts plausible document continuations—so asking *"Explain gravity to a 6-year-old"* may elicit another quiz question rather than an answer. **Post-training** bridges this objective mismatch in two stages:

### Stage 1: Instruction Finetuning (SFT)
Train on curated `(prompt, response)` pairs spanning hundreds of tasks (e.g., **FLAN-T5**, InstructGPT, Alpaca), applying standard causal cross-entropy with a **loss mask** that zeroes loss on prompt tokens so gradients update only on assistant responses.
- **Strengths:** unlocks zero-shot instruction following on held-out benchmarks (e.g., MMLU) with orders of magnitude fewer tokens than pretraining.
- **Limitations:** expensive human annotation; cross-entropy penalizes all token errors equally (unable to distinguish minor phrasing differences from major factual or safety failures); suffers from **exposure bias** and **hallucination** when forced to imitate answers beyond the model's parametric knowledge.

## Stage 2: RLHF, PPO, and reward modeling

Human preference comparisons $(x, y_w \succ y_l)$ ("which response is better?") are far easier and less noisy to collect than gold demonstrations. Under the **Bradley–Terry** pairwise comparison model, a **Reward Model** $r_\phi(x,y)$ is trained via binary log-likelihood:

$$
\mathcal L_{\mathrm{RM}}(\phi) = -\mathbb E_{(x,y_w,y_l)}\Bigl[\log\sigma\bigl(r_\phi(x,y_w)-r_\phi(x,y_l)\bigr)\Bigr]
$$

Next, Reinforcement Learning (typically **PPO**) optimizes the policy $\pi_\theta$ to maximize expected reward while staying close to the frozen SFT reference policy $\pi_{\mathrm{ref}}$ via a **KL divergence penalty** $\beta D_{\mathrm{KL}}$:

$$
\boxed{\max_{\pi_\theta}\;\mathbb E_{x\sim\mathcal D,\, y\sim\pi_\theta(\cdot\mid x)}\bigl[r_\phi(x,y)\bigr] - \beta\, D_{\mathrm{KL}}\!\bigl(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\bigr)}
$$

Without the KL penalty, RL exploits imperfections in the proxy reward model (**Goodhart's Law / reward hacking**)—producing verbose, sycophantic, or nonsensical outputs that score high on $r_\phi$ while degrading true human quality.

![Left: comparison of classic RLHF (PPO), direct preference optimization (DPO), and critic-free GRPO pipelines. Right: Goodhart reward over-optimization curve showing why KL regularization pins the sweet spot.](../figures/posttraining-rlhf-dpo.png)

*Schematic; original illustration.*

## Removing explicit RL (DPO) and scaling verifiable RL (GRPO)

Classic PPO is notoriously complex and memory-heavy: it coordinates **4–5 separate model copies** (policy, old policy, frozen reference, reward model, and learned value critic) plus sensitive GAE hyperparameter tuning.

### Direct Preference Optimization (DPO)
Rafailov et al. (2023) observed that the KL-regularized RLHF objective has a **closed-form optimal policy** $\pi^*(y\mid x)\propto \pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)$. Inverting this bijection expresses the reward purely in terms of log-probability ratios, substituting directly into the Bradley–Terry loss:

$$
\boxed{\mathcal L_{\mathrm{DPO}}(\theta) = -\mathbb E_{(x,y_w,y_l)}\!\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]}
$$

DPO eliminates both the reward model and online RL rollouts, turning preference alignment into a stable classification loss (widely used in open-weight LLMs).

### Group Relative Policy Optimization (GRPO)
When rewards are verifiable or on-policy exploration is needed (math, code, agent tasks), **GRPO** keeps online RL but removes the expensive value critic by sampling a group of $G$ rollouts $\{y_1,\dots,y_G\}$ per prompt and normalizing rewards within the group ($A_i=(r_i-\bar r)/\operatorname{std}(r)$)—dramatically cutting GPU memory while outperforming offline DPO on reasoning.

| Method | Online rollouts? | Models in HBM | Strengths & trade-offs |
| --- | --- | --- | --- |
| **SFT** | No (offline) | 1 (policy) | Simple, sets format/style; lacks negative-example contrast |
| **PPO (RLHF)** | Yes (on-policy) | 4–5 (policy, ref, critic, RM) | Flexible online exploration; complex & memory-heavy |
| **DPO** | No (offline pairs) | 2 (policy, ref) | Simple, stable, low memory; weaker when off-policy distribution shifts |
| **GRPO** | Yes (on-policy) | 2–3 (policy, ref, opt. RM) | Critic-free online RL; dominant engine for RLVR reasoning models |

## Core insights

- **SFT teaches format and style; RL/preference tuning sharpens behavior and boundaries:** SFT imitates the surface distribution of demonstrations, whereas preference/RL updates actively push down dispreferred failure modes.
- **Human preference data carries systematic biases:** annotators favor longer, confident, and agreeable responses, causing RLHF models to exhibit **verbosity bias**, **sycophancy**, and reduced output diversity (explored further in Lecture 16).
- **On-policy vs. offline trade-off:** DPO excels for rapid preference alignment on fixed pairs, while online RL (GRPO/RLVR) shines whenever verifiable rewards or iterative exploration can push past the SFT teacher's ceiling.

*Based on CS224N Winter 2026 official slides (Lectures 8–9) and Stanford Online Spring 2024 recordings (Lectures 10 & 15).*
