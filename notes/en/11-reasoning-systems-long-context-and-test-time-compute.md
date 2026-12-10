# Reasoning II: Speculative Decoding, Async RL, Long Context (RoPE), and Test-Time Compute

**CS224N Winter 2026 · Part III (Retrieval, Agents, Evaluation, and Reasoning)** · [中文版](../zh/11-reasoning-systems-long-context-and-test-time-compute.md)  
[Slides: L13 Reasoning Part 2](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture13-reasoning-part2.pdf)

Review first: [Decoding and reasoning I](10-decoding-and-reasoning-rl.md).

> **Main idea:** Scaling reasoning models hinges on four systems-and-algorithm pillars: **speculative decoding** converts bandwidth-bound generation into parallel verification; **asynchronous RL & on-policy distillation** resolve rollout throughput and exposure bias; **RoPE frequency scaling** extends context to 100K–2M tokens; and **test-time compute scaling** trades inference FLOPs for parameter scale.

## Speculative decoding: exact acceleration of autoregressive inference

Autoregressive decoding streams the entire model from HBM to emit one token at a time—leaving GPU tensor cores idle. **Speculative decoding** (Leviathan et al., 2022; Chen et al., 2023) exploits the fact that most tokens are easy: a fast **draft** proposes $K$ candidate tokens $x_1,\dots,x_K$ with probabilities $p_i$, and the large **target** LLM scores all $K+1$ positions in **one parallel forward pass** (yielding target probabilities $q_i$).

Each drafted token $x_i$ is accepted with probability $\min\!\bigl(1,\, q_i(x_i)/p_i(x_i)\bigr)$; upon the first rejection, a replacement token is sampled from the normalized residual $\max(0,\, q_i - p_i)$. By rejection sampling, the resulting sequence is **mathematically identical to sampling directly from the target model**, yielding $2\text{–}3\times$ lossless speedups.

| Modern speculative method | Mechanism & hardware placement | Best workload |
| --- | --- | --- |
| **Draft–Target + Dynamic Lookahead** | Separate small LM with adaptive lookahead $K$ based on confidence | General-purpose serving |
| **EAGLE-3** | Small GPU Transformer head trained on **fused hidden features** of the target model + dynamic draft trees | Open-ended chat, creative & general reasoning |
| **Suffix Decoding** (Oliaro et al., 2025) | **Model-free** suffix tree on **CPU** ($\sim 20\,\mu\text{s}$/tok, zero training) matching prompt/history repeats | Coding, agentic loops, RAG, SQL generation |

## Asynchronous RL infrastructure and on-policy distillation

- **Online vs. Offline:** whether the policy interacts with the environment during training. **On-policy vs. Off-policy:** whether rollouts come strictly from the *current* weights $\pi_\theta$.
- **Why off-policy drift happens in RL clusters:** synchronous RLHF leaves GPUs idle waiting for long-tail rollouts. Production systems split dedicated inference and training clusters or run **Asynchronous RLHF** and **PipelineRL** (Piché et al., 2025, streaming **in-flight weight updates** mid-generation into vLLM/SGLang). This boosts throughput but creates stale/mixed-policy rollouts that risk biased gradients and importance-weight explosion—mitigated by PPO/GRPO clipping, KL penalties, and fewer epochs per rollout batch.

### On-Policy Distillation (Generalized Knowledge Distillation / GKD)
Standard SFT and offline KD evaluate losses on fixed teacher/gold prefixes (**forward KL**, mass-covering, off-policy), causing train–test **exposure bias**. **On-policy distillation** (Gu et al., 2023; Agarwal et al., 2023; Qwen3) generates rollouts from the **student** itself and minimizes **reverse KL** against a stronger teacher's token distribution on the student's own trajectories:
- **Mode-seeking & self-correcting:** the student learns to recover from its own mistakes and focuses sharply on high-reward modes.
- **Best of both worlds:** combines **on-policy** sampling (like RL) with **dense per-token feedback** and **light GPU cost** (like SFT). Remarkably effective for recovering instruction-following after domain mid-training!

![Left: speculative decoding timeline turning memory-bound 1-token decode into parallel K+1 target verification. Right: test-time compute scaling frontier showing a smaller 14B model with PRM search beating a 4× larger model, plus RoPE relative rotation.](../figures/speculative-rope-testtime.png)

*Schematic; original illustration.*

## Long-context extension and Rotary Position Embedding (RoPE)

Scaling reasoning (codebases, multi-turn agents, deep trial-and-error) requires $100\text{K}\text{–}2\text{M}$ context windows, blocked by scarce long internet docs (most Common Crawl pages are $600\text{–}1{,}200$ tokens), $O(T^2)$ attention cost, and positional extrapolation failure.

**RoPE (Su et al., 2021)** rotates each 2D pair of Query and Key coordinates at position $m$ by angle $m\theta_i$ (leaving $V$ untouched) using an orthogonal block-diagonal rotation matrix $R_m$:

$$
\boxed{(R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n-m} k}
$$

- **Why RoPE dominates modern LLMs:** preserves vector norms, injects exact **relative distance** $(n-m)$ directly into every attention layer's dot product, and unlocks cheap long-context extension:
  1. **Position Interpolation (PI):** linearly scales position indices down so extended sequences stay inside trained phase bounds.
  2. **NTK-aware scaling:** increases the rotary base frequency to preserve high-frequency local resolution.
  3. **YaRN:** combines NTK scaling with a frequency-band ramp (interpolating low frequencies while extrapolating high frequencies) plus attention temperature scaling.
- **Staged recipe (e.g., Llama 3.1):** modify RoPE + run progressive continual pretraining ($8\text{K}\to 32\text{K}\to 128\text{K}$) on upsampled long docs/code using just **$0.1\text{–}1\%$** of original pretraining tokens, paired with FlashAttention + GQA.

## Test-time compute scaling

Snell et al. (2024) demonstrated that allocating inference FLOPs intelligently (**Best-of-$N$**, **sequential self-revision**, and **PRM-guided beam search**) can beat scaling pretraining parameters:
- On **MATH-500**, a **14B** model with compute-optimal test-time search matched or surpassed a **$4\times$ larger** model using standard decoding.
- **Process Reward Models (PRMs)**—scoring intermediate reasoning steps—enabled **$4\text{–}8\times$ better compute efficiency** than Outcome Reward Models (ORMs) under beam search.

## Core insights

- **Speculative decoding is a textbook Roofline optimization:** decoding 1 token is severely HBM-bandwidth-bound; verifying $K$ drafted tokens in parallel reuses the exact same weight read across $K$ tokens, raising arithmetic intensity by $\sim K\times$ for nearly identical latency.
- **RL infrastructure design directly shapes optimization math:** disaggregated inference/training clusters and weight-streaming engines (PipelineRL + vLLM/SGLang) turn "on-policy" algorithms slightly off-policy, making clipping and critic-free updates essential systems-algorithm co-designs.
- **Don't default to the largest model:** pairing a compact overtrained/distilled backbone (with RoPE/YaRN long context and GQA) with high-quality verifiers and test-time compute often dominates raw parameter scaling on fixed serving budgets.

*Based on CS224N Winter 2026 official slides (Lecture 13).*
