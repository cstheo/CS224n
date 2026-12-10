# CS224N: Natural Language Processing with Deep Learning

Course materials, assignments, and bilingual (`en/` & `zh/`) study notes for **Stanford CS224N (Winter 2026)**, taught by Diyi Yang and Yejin Choi.

- **Course Website:** [web.stanford.edu/class/cs224n](https://web.stanford.edu/class/cs224n/) (previous offerings: [Winter 2025](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1254/), [Spring 2024](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1246), [Winter 2023](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1234))
- **Bilingual Study Notes:** [Portal](notes/README.md) · [English (`notes/en/`)](notes/en/README.md) · [中文版 (`notes/zh/`)](notes/zh/README.md)
- **YouTube Playlists:** [Spring 2024](https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D) · [Winter 2023](https://www.youtube.com/playlist?list=PLoROMvodv4rMFqRtEuo6SGjY4XbRIVRd4) · [Winter 2021](https://www.youtube.com/playlist?list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ)

## Repository Layout

- `notes/` — Symmetric bilingual study notes ([`en/`](notes/en/README.md) and [`zh/`](notes/zh/README.md)) covering all 19 lectures, backed by 15 shared explanatory figures in [`figures/`](notes/figures/).
- `slides/` — Indexed catalog of official Winter 2026 slide PDFs, Stanford draft reading notes, and public recordings ([`slides/README.md`](slides/README.md)).
- `asst1/` — Assignment 1: Exploring Word Vectors (`exploring_word_vectors.ipynb`).
- `asst2/` — Assignment 2: Neural Transition-Based Dependency Parsing (`parser_model.py`, `parser_transitions.py`).
- `asst3/` — Assignment 3: Neural / Transformer Modeling in PyTorch (`train.py`, `model_solution.py`).
- `asst4/` — Assignment 4: LLM Evaluation, LLM-as-a-Judge, and Red-Teaming (`gsm8k.py`, `llm_judge.py`, `redteam.py`).

## Assignments

| # | Topic | Handout | Starter Code |
| --- | --- | --- | --- |
| 1 | Exploring Word Vectors (co-occurrence SVD, Word2Vec / GloVe) | [Notebook](asst1/exploring_word_vectors.ipynb) | [asst1/](asst1/README.md) |
| 2 | Neural Transition-Based Dependency Parsing | [PDF](https://web.stanford.edu/class/cs224n/assignments_w26/a2.pdf) | [asst2/](asst2/README.txt) |
| 3 | Neural / Transformer Modeling & Training | [PDF](https://web.stanford.edu/class/cs224n/assignments_w26/a3.pdf) | [asst3/](asst3/README.md) |
| 4 | LLM Evaluation (GSM8K, LLM-as-a-Judge, Red-Teaming) | [PDF](https://web.stanford.edu/class/cs224n/assignments_w26/a4.pdf) | [asst4/](asst4/README.md) |

## Lectures (Winter 2026)

| # | Date | Topic | Instructor | Material | Recording | Study Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Tue Jan 6 | History of NLP | Diyi Yang, Yejin Choi & Christopher Manning | [Intro](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture01-intro.pdf) · [History](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture01-history.pdf) | [YouTube](https://www.youtube.com/watch?v=DzpHeXVSC5I) | [01 EN](notes/en/01-history-of-nlp-and-word-vectors.md) · [中文](notes/zh/01-history-of-nlp-and-word-vectors.md) |
| 2 | Thu Jan 8 | Word Vectors (Word2Vec, SGNS, GloVe) | Diyi Yang | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture02-wordvecs.pdf) · [Notes 1](https://web.stanford.edu/class/cs224n/readings/cs224n_winter2023_lecture1_notes_draft.pdf) · [Notes 2](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes02-wordvecs2.pdf) | [YouTube](https://www.youtube.com/watch?v=nBor4jfWetQ) | [01 EN](notes/en/01-history-of-nlp-and-word-vectors.md) · [中文](notes/zh/01-history-of-nlp-and-word-vectors.md) |
| 3 | Tue Jan 13 | Backpropagation and Neural Network Basics | Diyi Yang | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture03-neuralnets.pdf) · [Notes](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes03-neuralnets.pdf) | [YouTube](https://www.youtube.com/watch?v=HnliVHU2g9U) · [Parsing](https://www.youtube.com/watch?v=KVKvde-_MYc) | [02 EN](notes/en/02-neural-networks-and-backpropagation.md) · [中文](notes/zh/02-neural-networks-and-backpropagation.md) |
| 4 | Thu Jan 15 | Language Models and RNNs | Diyi Yang | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture04-rnnlm.pdf) · [Notes](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes05-LM_RNN.pdf) | [YouTube](https://www.youtube.com/watch?v=fyc0Jzr74y4) · [Seq2Seq](https://www.youtube.com/watch?v=Ba6Fn1-Jsfw) | [03 EN](notes/en/03-language-models-and-rnns.md) · [中文](notes/zh/03-language-models-and-rnns.md) |
| 5 | Tue Jan 20 | Attention and Transformers | Diyi Yang | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf) · [Notes](https://web.stanford.edu/class/cs224n/readings/cs224n-self-attention-transformers-2023_draft.pdf) | [Spr24](https://www.youtube.com/watch?v=J7ruSOIzhrE) · [2023](https://www.youtube.com/watch?v=LWMzyfvuehA) | [04 EN](notes/en/04-attention-and-transformers.md) · [中文](notes/zh/04-attention-and-transformers.md) |
| 6 | Thu Jan 22 | Transformer Variants & Final Projects | Diyi Yang | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture06-final-project.pdf) | [YouTube](https://www.youtube.com/watch?v=J7ruSOIzhrE) | [04 EN](notes/en/04-attention-and-transformers.md) · [中文](notes/zh/04-attention-and-transformers.md) |
| 7 | Tue Jan 27 | Pretraining (Scaling, Systems, Data) | Diyi Yang | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture07-pretraining.pdf) | [YouTube](https://www.youtube.com/watch?v=DGfCRXuNA2w) | [05 EN](notes/en/05-pretraining-scaling-and-data.md) · [中文](notes/zh/05-pretraining-scaling-and-data.md) |
| 8 | Thu Jan 29 | Post-training (SFT, RLHF, DPO) | Diyi Yang | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture08-posttraining.pdf) | [YouTube](https://www.youtube.com/watch?v=35X6zlhoCy4) · [After DPO](https://www.youtube.com/watch?v=dnF463_Ar9I) | [06 EN](notes/en/06-post-training-sft-rlhf-dpo.md) · [中文](notes/zh/06-post-training-sft-rlhf-dpo.md) |
| 9 | Tue Feb 3 | Efficient Adaptation (Prompting + PEFT / LoRA) | Diyi Yang | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture09-peft.pdf) | [YouTube](https://www.youtube.com/watch?v=UVX7SYGCKkA) | [07 EN](notes/en/07-prompting-and-peft.md) · [中文](notes/zh/07-prompting-and-peft.md) |
| 10 | Thu Feb 5 | Agents, Tool Use, and RAG | Diyi Yang | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf) | [YouTube](https://www.youtube.com/watch?v=I0tj4Y7xaOQ) | [08 EN](notes/en/08-rag-tool-use-and-agents.md) · [中文](notes/zh/08-rag-tool-use-and-agents.md) |
| 11 | Tue Feb 10 | Benchmarking and Evaluation | Yejin Choi | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture11-evaluation.pdf) | [YouTube](https://www.youtube.com/watch?v=TO0CqzqiArM) | [09 EN](notes/en/09-benchmarking-and-evaluation.md) · [中文](notes/zh/09-benchmarking-and-evaluation.md) |
| 12 | Thu Feb 12 | Reasoning 1 (Decoding, DeepSeek-R1, GRPO, DAPO) | Yejin Choi | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture12-reasoning-part1.pdf) | [NLG](https://www.youtube.com/watch?v=N9L32bFieEY) · [Reasoning](https://www.youtube.com/watch?v=I0tj4Y7xaOQ) | [10 EN](notes/en/10-decoding-and-reasoning-rl.md) · [中文](notes/zh/10-decoding-and-reasoning-rl.md) |
| 13 | Tue Feb 17 | Reasoning 2 (Speculative Decoding, Async RL, RoPE, Test-Time Compute) | Yejin Choi | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture13-reasoning-part2.pdf) | — | [11 EN](notes/en/11-reasoning-systems-long-context-and-test-time-compute.md) · [中文](notes/zh/11-reasoning-systems-long-context-and-test-time-compute.md) |
| 14 | Thu Feb 19 | Guest lecture: Tokenization and Multilinguality | Julie Kallini | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture14-guest-julie-tokenization-multilinguality.pdf) | — | [12 EN](notes/en/12-tokenization-and-multilinguality.md) · [中文](notes/zh/12-tokenization-and-multilinguality.md) |
| 15 | Tue Feb 24 | Guest lecture: Interpretability | Been Kim | [Readings](https://web.stanford.edu/class/cs224n/) | [YouTube (2023)](https://www.youtube.com/watch?v=cd3pRpEtjLs) | [13 EN](notes/en/13-interpretability-and-societal-impact.md) · [中文](notes/zh/13-interpretability-and-societal-impact.md) |
| 16 | Thu Feb 26 | Social and Broader Impacts of NLP (Hallucination & Risks) | Yejin Choi | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture16-impact-on-humanity.pdf) | — | [13 EN](notes/en/13-interpretability-and-societal-impact.md) · [中文](notes/zh/13-interpretability-and-societal-impact.md) |
| 17 | Tue Mar 3 | Guest lecture: Multimodality | Luke Zettlemoyer | [Readings](https://web.stanford.edu/class/cs224n/) | [YouTube (2023)](https://www.youtube.com/watch?v=5vfIT5LOkR0) | [14 EN](notes/en/14-multimodality-and-lora-in-practice.md) · [中文](notes/zh/14-multimodality-and-lora-in-practice.md) |
| 18 | Thu Mar 5 | Guest lecture: Tinker and LoRA Without Regret | John Schulman | — | — | [14 EN](notes/en/14-multimodality-and-lora-in-practice.md) · [中文](notes/zh/14-multimodality-and-lora-in-practice.md) |
| 19 | Tue Mar 10 | Open Questions in NLP 2026 (ProRL, Prismatic Synthesis, RLP) | Yejin Choi | [Slides](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture19-open-questions.pdf) | [YouTube](https://www.youtube.com/watch?v=NxH0Y78xcF4) | [15 EN](notes/en/15-open-questions-in-nlp-2026.md) · [中文](notes/zh/15-open-questions-in-nlp-2026.md) |

## Review Tutorials

- **Python Review Session** — [YouTube](https://www.youtube.com/watch?v=8j4wpU98Q74) · [Slides](https://web.stanford.edu/class/cs224n/slides_w25/2024%20CS224N%20Python%20Review%20Session%20Slides.pptx.pdf)
- **PyTorch Tutorial** — [YouTube](https://www.youtube.com/watch?v=Uv0AIRr3ptg)
- **Hugging Face Transformers Tutorial** — [YouTube](https://www.youtube.com/watch?v=b80by3Xk_A8) · [Slides](https://web.stanford.edu/class/cs224n/materials/hf_transformers_tutorial.pdf)
