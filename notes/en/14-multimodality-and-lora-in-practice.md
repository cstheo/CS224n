# Multimodal Foundation Models and LoRA Without Regret

**CS224N Winter 2026 · Part IV (Frontier Topics & Special Lectures)** · [中文版](../zh/14-multimodality-and-lora-in-practice.md)  
[Course Website: L17 & L18 Readings](https://web.stanford.edu/class/cs224n/) · [Recording: 2023 L16 Multimodality (Douwe Kiela)](https://www.youtube.com/watch?v=5vfIT5LOkR0)

Review first: [Efficient adaptation: prompting and PEFT](07-prompting-and-peft.md), [Pretraining, scaling, and data](05-pretraining-scaling-and-data.md).

> **Main idea:** Unified multimodal architectures are moving beyond frozen late-fusion vision adapters toward **early-fusion tokens (Chameleon)**, **hybrid autoregressive–diffusion models (Transfusion)**, and **sparse modality-specific towers (Mixture-of-Transformers)**; on the adaptation side, **LoRA Without Regret** shows low-rank fine-tuning matches full fine-tuning across SFT and RL when applied to all layers with $\sim 10\times$ higher learning rates.

## Unified multimodal foundation models (Luke Zettlemoyer, L17)

How should a single foundation model perceive *and* generate interleaved text, images, and visual reasoning steps? The Lecture 17 reading progression traces four architectural stages:

| Paradigm | Representative work | Core mechanism | Trade-off |
| --- | --- | --- | --- |
| **Late Fusion** | LLaVA, Flamingo | Frozen pretrained vision encoder (CLIP/SigLIP) $\to$ projector $\to$ LLM | Cheap to train; cannot natively generate images and bottlenecked by encoder features |
| **Early-Fusion Discrete Tokens** | **Chameleon** (2024) | Quantize images via VQ-VAE into discrete tokens mixed freely with text BPE tokens in one causal Transformer | Unified next-token objective; discrete quantization caps fine visual fidelity and demands **QK-Norm** for training stability |
| **Unified NTP + Diffusion** | **Transfusion** (2024) | One Transformer trained with **cross-entropy** on text tokens (causal mask) and **diffusion denoising** on continuous image patches (bidirectional within-image mask) | Matches pure diffusion image quality + pure LLM text quality in one backbone |
| **Modality-Sparse Towers** | **Mixture-of-Transformers (MoT)** & **LMFusion** (2024) | Decouple non-embedding parameters (FFN, QKV, LayerNorm) per modality while sharing **global self-attention** across all tokens | Cuts multimodal pretraining FLOPs dramatically (~50% FLOPs for equal loss) while preserving cross-modal fusion |

- **Visual Chain-of-Thought (Visual Sketchpad, 2024):** equips multimodal agents to draw auxiliary lines, crop regions, and plot graphs in an interactive scratchpad—extending text CoT into spatial/geometric reasoning.

![Left: evolution from late-fusion vision adapters to Chameleon early-fusion tokens and Transfusion / Mixture-of-Transformers unified models. Right: LoRA Without Regret learning-rate (~10×) and all-layer coverage scaling matching full fine-tuning.](../figures/multimodal-and-lora-scaling.png)

*Schematic based on Lecture 17 readings & John Schulman's Lecture 18; original illustration.*

## Tinker and LoRA Without Regret (John Schulman, L18)

A widespread myth held that LoRA is merely a cheap approximation that trails **Full Fine-Tuning (Full FT)** on hard post-training and RL tasks. John Schulman's analysis (**"LoRA Without Regret"** / Thinking Machines' **Tinker** API) identifies the exact regimes where LoRA matches Full FT—and why naive LoRA fails:

1. **Apply LoRA to ALL weight matrices (especially MLPs), not just Attention $Q,V$:** early defaults adapted only attention projections, starving parameter capacity where most factual and behavioral transformations live. Putting LoRA on **all MLP + Attention layers** matches Full FT even at modest rank $r$.
2. **Scale the learning rate by $\sim 10\times$ relative to Full FT:** because LoRA updates a low-rank product $BA$ with a much smaller parameter norm, using Full FT's learning rate severely under-trains LoRA. Across model scales, optimal LoRA LR is consistently $\sim 10\times$ larger than optimal Full FT LR (and relatively insensitive to rank $r$ when properly scaled by $\alpha/r$).
3. **Capacity law — rank $r$ vs. dataset information:** LoRA matches Full FT whenever its trainable parameter count exceeds the **information content** of the fine-tuning dataset.
   - **Post-training SFT (moderate data) & RL / RLVR:** each RL episode carries very few bits of outcome feedback ($O(1)$ bit per rollout!). Consequently, **very low ranks ($r=8\text{–}32$) match Full FT identically in RL**, making LoRA ideal for large-scale multi-tenant RL platforms like Tinker.
   - **Massive continual pretraining (billions of tokens):** dataset information exceeds low-rank capacity, causing LoRA to saturate earlier than Full FT unless $r$ grows proportionally.
4. **Compute & batch-size sensitivity:** LoRA uses less HBM (no full optimizer state) and $\sim 2/3$ the backward FLOPs of Full FT, but can be slightly more sensitive to very large batch sizes.

## Core insights

- **Unified multimodality converges on hybrid objectives and sparse per-modality capacity:** forcing continuous pixels into discrete VQ tokens sacrifices fidelity, whereas **Transfusion** (hybrid NTP + diffusion) and **MoT** (modality-specific FFN/QKV towers with shared global attention) respect each modality's inductive bias without sacrificing cross-modal reasoning.
- **RL is inherently low-information per step—making LoRA a first-class RL primitive:** because verifiable RL transfers far fewer bits per update than pretraining, low-rank adapters match full-weight updates while slashing checkpoint transfer, GPU memory, and multi-job isolation overhead.
- **Systems implication for AI training & serving:** lightweight LoRA checkpoints (tens of MB instead of tens of GB) make **fast weight streaming** between RL inference and training clusters (e.g., PipelineRL / Tinker) orders of magnitude cheaper over RDMA and NVMe.

*Based on CS224N Winter 2026 Guest Lectures 17 (Luke Zettlemoyer, official readings) and 18 (John Schulman), plus Stanford Online 2023 recording (Lecture 16).*
