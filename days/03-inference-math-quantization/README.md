---
phase: 3
title: Inference arithmetic and quantization
weeks: [10, 13]
---

# Phase 3 · Inference arithmetic and quantization

Phases 1 and 2 measured a small model on your own machine. This phase generalizes those
measurements into arithmetic you can apply to any model and any GPU, then uses it to study the
most widely used optimization in inference: quantization. Week 10 derives FLOPs, bytes, the
ops-to-byte ratio and lower bounds on decode and prefill time, and packages them in a calculator.
Weeks 11 and 12 take number formats apart, quantize weights, activations and the KV cache,
put INT8 weights into your C++ engine, and sweep llama.cpp's formats on a real model with honest
quality evaluation. Week 13 derives the online softmax and tiled attention (the CPU version of
FlashAttention), adds mixture-of-experts arithmetic, and ends with a reproducible report.
Everything runs on a CPU; no GPU is needed until Phase 4.
Project: [P3 · Inference arithmetic and a quantization study](../../projects/P3-quantization.md).

<!-- phase-days:start -->

**Week 10**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 64](day-064.md) | FLOPs and bytes per token | 90 min |  |
| [Day 65](day-065.md) | Ops-to-byte ratio and the critical batch size | 90 min |  |
| [Day 66](day-066.md) | A latency model for decode | 90 min |  |
| [Day 67](day-067.md) | A latency model for prefill and attention | 90 min |  |
| [Day 68](day-068.md) | Flex day 5 | 90 min |  |
| [Day 69](day-069.md) | P3 milestone 1: the inference calculator | 210 min | [P3](../../projects/P3-quantization.md) |
| [Day 70](day-070.md) | Review 10: inference arithmetic | 180 min | [P3](../../projects/P3-quantization.md) |

**Week 11**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 71](day-071.md) | Number formats bit by bit | 90 min |  |
| [Day 72](day-072.md) | Quantization: scales, zero points and granularity | 90 min |  |
| [Day 73](day-073.md) | Weight-only INT8 and a perplexity harness | 90 min |  |
| [Day 74](day-074.md) | Outliers and why activations are hard | 90 min |  |
| [Day 75](day-075.md) | INT4 group quantization and packing | 90 min |  |
| [Day 76](day-076.md) | P3 milestone 2: INT8 GEMV in your C++ engine | 210 min | [P3](../../projects/P3-quantization.md) |
| [Day 77](day-077.md) | Review 11: quantization basics | 180 min | [P3](../../projects/P3-quantization.md) |

**Week 12**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 78](day-078.md) | GPTQ and AWQ: the ideas | 90 min |  |
| [Day 79](day-079.md) | FP8 formats and simulated FP8 | 90 min |  |
| [Day 80](day-080.md) | KV cache quantization | 90 min |  |
| [Day 81](day-081.md) | Evaluating quality without fooling yourself | 90 min |  |
| [Day 82](day-082.md) | Flex day 6 | 90 min |  |
| [Day 83](day-083.md) | P3 milestone 3: a llama.cpp quantization sweep | 210 min | [P3](../../projects/P3-quantization.md) |
| [Day 84](day-084.md) | Review 12: advanced quantization | 180 min | [P3](../../projects/P3-quantization.md) |

**Week 13**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 85](day-085.md) | Online softmax | 90 min |  |
| [Day 86](day-086.md) | Tiled attention on the CPU | 90 min |  |
| [Day 87](day-087.md) | The speed-quality frontier | 90 min |  |
| [Day 88](day-088.md) | Writing up an experiment | 90 min |  |
| [Day 89](day-089.md) | Mixture-of-experts arithmetic | 90 min |  |
| [Day 90](day-090.md) | P3 milestone 4: the quantization report | 210 min | [P3](../../projects/P3-quantization.md) |
| [Day 91](day-091.md) | Review 13 and phase 3 retrospective | 180 min | [P3](../../projects/P3-quantization.md) |

<!-- phase-days:end -->
