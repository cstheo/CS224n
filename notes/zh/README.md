# CS224N Winter 2026 课程学习笔记（中文版）

**授课教师：** Diyi Yang、Yejin Choi、Christopher Manning（特邀讲者：Julie Kallini、Been Kim、Luke Zettlemoyer、John Schulman）· [English Index](../en/README.md)  
**官方资料：** [CS224N Winter 2026 官网](https://web.stanford.edu/class/cs224n/) · [幻灯片与录像总目录](../../slides/README.md) · [YouTube 官方播放列表（Stanford Online Spr24）](https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D)

> **结合 `PLAN.md` W1 的 AI Infra 速通建议：** 若正按 3 天 CS224N 精华节奏向 CS336 与 AI 推理/存储研究推进，速览 `01`–`03` 吃透词向量与 RNN 瓶颈，重点精读标注 **`★ 核心`** 的 9 篇（`04`、`05`、`06`、`07`、`08`、`10`、`11`、`14`、`15`）。

## 全课程章节笔记目录（覆盖 Lectures 1–19）

| 编号 | 模块 | 专题（中文版） | English | 对应讲次 | 官方幻灯片 / 录像 | 优先级 |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | Part I · 神经 NLP 基础 | [NLP 发展史与词向量表示](01-history-of-nlp-and-word-vectors.md) | [EN](../en/01-history-of-nlp-and-word-vectors.md) | L1–L2 | [L1](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture01-history.pdf) · [L2](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture02-wordvecs.pdf) · [录像](https://www.youtube.com/watch?v=DzpHeXVSC5I) | 视野 |
| 02 | Part I · 神经 NLP 基础 | [神经网络、矩阵微积分与反向传播](02-neural-networks-and-backpropagation.md) | [EN](../en/02-neural-networks-and-backpropagation.md) | L3 | [L3](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture03-neuralnets.pdf) · [录像](https://www.youtube.com/watch?v=HnliVHU2g9U) | 视野 |
| 03 | Part I · 神经 NLP 基础 | [语言模型、循环神经网络与 Seq2Seq](03-language-models-and-rnns.md) | [EN](../en/03-language-models-and-rnns.md) | L4–L5a | [L4](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture04-rnnlm.pdf) · [录像](https://www.youtube.com/watch?v=fyc0Jzr74y4) | 视野 |
| 04 | Part I · 神经 NLP 基础 | [注意力机制与 Transformer 架构](04-attention-and-transformers.md) | [EN](../en/04-attention-and-transformers.md) | L5b–L6a | [L5](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf) · [录像](https://www.youtube.com/watch?v=LWMzyfvuehA) | ★ 核心 |
| 05 | Part II · 训练与高效适配 | [预训练：架构范式、数据工程与缩放定律](05-pretraining-scaling-and-data.md) | [EN](../en/05-pretraining-scaling-and-data.md) | L7 | [L7](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture07-pretraining.pdf) · [录像](https://www.youtube.com/watch?v=DGfCRXuNA2w) | ★ 核心 |
| 06 | Part II · 训练与高效适配 | [后训练：指令微调、RLHF、DPO 与 GRPO](06-post-training-sft-rlhf-dpo.md) | [EN](../en/06-post-training-sft-rlhf-dpo.md) | L8–L9a | [L8](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture08-posttraining.pdf) · [录像](https://www.youtube.com/watch?v=35X6zlhoCy4) | ★ 核心 |
| 07 | Part II · 训练与高效适配 | [高效适配：提示工程、LoRA 与 PEFT](07-prompting-and-peft.md) | [EN](../en/07-prompting-and-peft.md) | L9b–L10a | [L9](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture09-peft.pdf) · [录像](https://www.youtube.com/watch?v=UVX7SYGCKkA) | ★ 核心 |
| 08 | Part III · 智能体与推理 | [检索增强生成（RAG）、工具调用与语言智能体](08-rag-tool-use-and-agents.md) | [EN](../en/08-rag-tool-use-and-agents.md) | L10 | [L10](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf) · [录像](https://www.youtube.com/watch?v=I0tj4Y7xaOQ) | ★ 核心 |
| 09 | Part III · 智能体与推理 | [基准测试、指标体系与 LLM 评测](09-benchmarking-and-evaluation.md) | [EN](../en/09-benchmarking-and-evaluation.md) | L11 | [L11](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture11-evaluation.pdf) · [录像](https://www.youtube.com/watch?v=TO0CqzqiArM) | 视野 |
| 10 | Part III · 智能体与推理 | [解码策略与推理 I：采样、DeepSeek-R1、GRPO 与 DAPO](10-decoding-and-reasoning-rl.md) | [EN](../en/10-decoding-and-reasoning-rl.md) | L12 | [L12](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture12-reasoning-part1.pdf) · [录像](https://www.youtube.com/watch?v=N9L32bFieEY) | ★ 核心 |
| 11 | Part III · 智能体与推理 | [推理 II：投机解码、异步 RL、RoPE 与测试时扩展](11-reasoning-systems-long-context-and-test-time-compute.md) | [EN](../en/11-reasoning-systems-long-context-and-test-time-compute.md) | L13 | [L13](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture13-reasoning-part2.pdf) | ★ 核心 |
| 12 | Part IV · 前沿专题 | [分词技术（Tokenization）与多语言建模](12-tokenization-and-multilinguality.md) | [EN](../en/12-tokenization-and-multilinguality.md) | L14（特邀） | [L14](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture14-guest-julie-tokenization-multilinguality.pdf) | 视野 |
| 13 | Part IV · 前沿专题 | [可解释性、幻觉统计理论与社会影响](13-interpretability-and-societal-impact.md) | [EN](../en/13-interpretability-and-societal-impact.md) | L15–L16 | [L16](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture16-impact-on-humanity.pdf) · [录像（Kim）](https://www.youtube.com/watch?v=cd3pRpEtjLs) | 视野 |
| 14 | Part IV · 前沿专题 | [多模态基础模型与“无悔 LoRA”实战规律](14-multimodality-and-lora-in-practice.md) | [EN](../en/14-multimodality-and-lora-in-practice.md) | L17–L18（特邀） | [课程主页](https://web.stanford.edu/class/cs224n/) · [录像（多模态）](https://www.youtube.com/watch?v=5vfIT5LOkR0) | ★ 核心 |
| 15 | Part IV · 前沿专题 | [NLP 2026 开放前沿：ProRL、Prismatic Synthesis 与 RLP](15-open-questions-in-nlp-2026.md) | [EN](../en/15-open-questions-in-nlp-2026.md) | L19 | [L19](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture19-open-questions.pdf) · [录像](https://www.youtube.com/watch?v=NxH0Y78xcF4) | ★ 核心 |

*说明：本套中英双语笔记严格基于 Stanford CS224N Winter 2026 官方公开幻灯片、课程讲义与 Stanford Online 公开录像整理，并配有 `../figures/` 15 张原创示意图。*
