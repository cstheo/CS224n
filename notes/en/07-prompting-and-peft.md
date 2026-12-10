# Efficient Adaptation: Prompting, LoRA, and PEFT

**CS224N Winter 2026 · Part II (Pretraining, Post-training, and Adaptation)** · [中文版](../zh/07-prompting-and-peft.md)  
[Slides: L9 Efficient Adaptation](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture09-peft.pdf) · [Slides: L10 Part 0 (Adapters)](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf) · [Recording: Spr24 L12](https://www.youtube.com/watch?v=UVX7SYGCKkA)

Review first: [Post-training: SFT, RLHF, DPO, and GRPO](06-post-training-sft-rlhf-dpo.md).

> **Main idea:** Full fine-tuning of large models is bottlenecked by optimizer-state memory and per-task deployment storage; **prompting** adapts models with zero gradient updates via in-context conditioning, while **PEFT (especially LoRA)** confines parameter updates to tiny low-rank subspaces that match full fine-tuning at a fraction of HBM and storage cost.

## Zero-shot, few-shot, and Chain-of-Thought prompting

As LLMs scaled from GPT-2 to GPT-3 (175B), **In-Context Learning (ICL)** emerged as a training-free adaptation mechanism: prepending task instructions (**zero-shot**) or $k$ input–output demonstrations (**few-shot**) conditions the frozen model to perform new tasks without changing any weights.

- **Chain-of-Thought (CoT) prompting** (Wei et al., 2022): supplying intermediate reasoning steps—or even zero-shot *"Let's think step by step"* (Kojima et al., 2023)—dramatically unlocks multi-step arithmetic and symbolic reasoning in sufficiently large models.
- **Limits of pure prompting:**
  1. **Context overhead:** long few-shot prompts burn context window and prefill FLOPs on every single query.
  2. **Brittleness:** minor changes to prompt wording, formatting, or demonstration order can swing accuracy dramatically.
  3. **No genuine knowledge injection:** prompting cannot absorb large domain corpora or systematically reshape output distributions like weight updates.

## Parameter-Efficient Fine-Tuning (PEFT): parameter vs. functional views

Full fine-tuning a 7B BF16 model with AdamW requires $\sim 14\,\text{GB}$ for weights, $\sim 14\,\text{GB}$ for gradients, and $\sim 56\,\text{GB}$ for FP32 master weights + first/second moments ($m,v$)—totaling **$\sim 84\,\text{GB}$ before activations**—and saves an entire 14 GB checkpoint per downstream task. **PEFT** freezes the pretrained backbone $W_0$ and updates $<1\%$ of parameters.

### 1. Sparse subnetworks and pruning (parameter view)
Inspired by the **Lottery Ticket Hypothesis** (Frankle & Carbin, 2019), sparse adaptation learns binary masks or updates only a tiny subset of high-sensitivity weights (e.g., BitFit updates only bias terms, DiffPruning learns sparse $\Delta W$). While parameter-light, unstructured sparsity rarely accelerates standard dense GPU kernels.

### 2. Low-Rank Adaptation — LoRA (Hu et al., 2021)
Hypothesizing that task-specific weight updates $\Delta W\in\mathbb R^{d_{\text{out}}\times d_{\text{in}}}$ have low **intrinsic rank** $r\ll\min(d_{\text{in}},d_{\text{out}})$, LoRA freezes $W_0$ and injects a parallel low-rank decomposition:

$$
\boxed{h = W_0 x + \frac{\alpha}{r} B A x,\qquad A\in\mathbb R^{r\times d_{\text{in}}},\; B\in\mathbb R^{d_{\text{out}}\times r}}
$$

- **Initialization:** $A\sim\mathcal N(0,\sigma^2)$ and $B=0$, so $\Delta W=BA=0$ at step 0 (preserving the exact pretrained behavior at initialization).
- **Zero inference latency overhead:** after training, merge $W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$ directly into the base weights—or hot-swap tiny MB-sized $(A,B)$ adapters per tenant on top of one shared frozen backbone!
- **QLoRA:** quantizes the frozen base weights $W_0$ to 4-bit NormalFloat (NF4) while backpropagating into BF16 LoRA adapters, shrinking 7B training memory from $\sim 84\,\text{GB}$ to **$<5\,\text{GB}$** (excluding activations).

### 3. Bottleneck Adapters and Prefix Tuning (functional view)
- **Adapters (Houlsby et al., 2019):** insert small serial bottleneck MLPs ($d\to m\to d$ with residual connection) inside each Transformer block. Strong modular transfer (e.g., language adapters), but adds sequential latency at inference because nonlinearities cannot be merged into $W_0$.
- **Prefix / Prompt Tuning:** prepends trainable continuous virtual key–value vectors to attention layers while freezing all weights—compact, but consumes sequence length and can be harder to optimize than LoRA.

![Left: LoRA parallel low-rank branch (mergeable at zero latency) versus sequential bottleneck Adapter. Right: GPU HBM training memory breakdown comparing Full FT, LoRA, and QLoRA for a 7B model.](../figures/peft-lora-adapters.png)

*Original illustration.*

| Method | Trainable params | Extra inference latency | Multi-tenant serving |
| --- | --- | --- | --- |
| **Full Fine-Tuning** | 100% | None | Separate full checkpoint per task |
| **LoRA / QLoRA** | 0.1%–2% | **None** (mergeable $W_0+BA$) | One frozen base + MB-sized hot-swappable adapters |
| **Bottleneck Adapters** | 0.5%–5% | Adds serial MLP layers | Modular task/language adapter composition |
| **Prefix / Prompt Tuning** | <0.1% | Shrinks usable context window | Virtual KV prefix prepended per request |

## Core insights

- **Optimizer states—not weights—dominate training memory:** freezing $W_0$ eliminates FP32 AdamW momentum/variance tensors for 99% of parameters, cutting HBM usage by $>5\times$ (LoRA) to $>15\times$ (QLoRA) even before activation checkpointing.
- **LoRA enables multi-tenant LLM serving systems:** modern engines (vLLM / SGLang Punica/S-LoRA kernels) share one pinned GPU copy of $W_0$ across hundreds of specialized customer LoRA adapters batched simultaneously.
- **Practical caveat (expanded in Lecture 18):** LoRA matches full fine-tuning on post-training and RL only when applied across **all linear layers (MLP + Attention)** with $\sim 10\times$ higher learning rates than full FT and sufficient rank $r$ for the dataset size.

*Based on CS224N Winter 2026 official slides (Lectures 9–10) and Stanford Online Spring 2024 recording (Lecture 12).*
