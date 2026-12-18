---
phase: 2
title: Linux, concurrency, PyTorch and the transformer
weeks: [5, 9]
---

# Phase 2 · Linux, concurrency, PyTorch and the transformer

A serving engine is a concurrent program on an operating system that runs a transformer. This
phase covers both halves. Week 5 is the operating system under a server: virtual memory and page
faults, memory-mapped weights, queues, memory ordering, event loops, and a thread pool measured
under load. Weeks 6 to 9 build GPT-2 small from raw tensors in PyTorch until it matches the
reference, add a KV cache and batching, profile it, and port it to C++ with memory-mapped
weights and threads. By Day 63 nothing between a prompt and a generated token is a black box.
Project: [P2 · Transformer from scratch with a KV cache](../../projects/P2-transformer-kv-cache.md).

<!-- phase-days:start -->

**Week 5**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 29](day-029.md) | Virtual memory and page faults | 90 min |  |
| [Day 30](day-030.md) | Loading weights with mmap | 90 min |  |
| [Day 31](day-031.md) | Mutexes, condition variables and a bounded queue | 90 min |  |
| [Day 32](day-032.md) | Atomics, memory ordering and a ring buffer | 90 min |  |
| [Day 33](day-033.md) | Event loops and async I/O | 90 min |  |
| [Day 34](day-034.md) | Lab: thread pool with a latency histogram | 210 min | [P5](../../projects/P5-serving-engine.md) |
| [Day 35](day-035.md) | Review 5: the operating system under a server | 180 min |  |

**Week 6**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 36](day-036.md) | PyTorch tensors: shape, stride and view | 90 min |  |
| [Day 37](day-037.md) | Inference mode, dtypes and timing PyTorch honestly | 90 min |  |
| [Day 38](day-038.md) | Linear layers, activations and FLOPs per token | 90 min |  |
| [Day 39](day-039.md) | Tokenization | 90 min |  |
| [Day 40](day-040.md) | Flex day 3 | 90 min |  |
| [Day 41](day-041.md) | P2 milestone 1: attention from scratch | 210 min | [P2](../../projects/P2-transformer-kv-cache.md) |
| [Day 42](day-042.md) | Review 6: PyTorch and attention | 180 min | [P2](../../projects/P2-transformer-kv-cache.md) |

**Week 7**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 43](day-043.md) | Embeddings and positions: learned and RoPE | 90 min |  |
| [Day 44](day-044.md) | LayerNorm, RMSNorm and the residual stream | 90 min |  |
| [Day 45](day-045.md) | Multi-head, multi-query and grouped-query attention | 90 min |  |
| [Day 46](day-046.md) | Loading real GPT-2 weights | 90 min |  |
| [Day 47](day-047.md) | Sampling: greedy, temperature, top-k and top-p | 90 min |  |
| [Day 48](day-048.md) | P2 milestone 2: a GPT-2 forward pass that matches the reference | 210 min | [P2](../../projects/P2-transformer-kv-cache.md) |
| [Day 49](day-049.md) | Review 7: the transformer block | 180 min | [P2](../../projects/P2-transformer-kv-cache.md) |

**Week 8**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 50](day-050.md) | Why a KV cache: prefill versus decode | 90 min |  |
| [Day 51](day-051.md) | Implementing the KV cache | 90 min |  |
| [Day 52](day-052.md) | Measuring prefill and decode separately | 90 min |  |
| [Day 53](day-053.md) | KV cache memory arithmetic | 90 min |  |
| [Day 54](day-054.md) | Flex day 4 | 90 min |  |
| [Day 55](day-055.md) | P2 milestone 3: batched generation with padding and masks | 210 min | [P2](../../projects/P2-transformer-kv-cache.md) |
| [Day 56](day-056.md) | Review 8: the KV cache | 180 min | [P2](../../projects/P2-transformer-kv-cache.md) |

**Week 9**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 57](day-057.md) | torch.profiler and traces | 90 min |  |
| [Day 58](day-058.md) | torch.compile on the CPU | 90 min |  |
| [Day 59](day-059.md) | Exporting weights to your own binary format | 90 min |  |
| [Day 60](day-060.md) | C++ forward pass, part 1 | 90 min |  |
| [Day 61](day-061.md) | C++ forward pass, part 2: validation | 90 min |  |
| [Day 62](day-062.md) | P2 milestone 4: C++ decode speed, profiling and threads | 210 min | [P2](../../projects/P2-transformer-kv-cache.md) |
| [Day 63](day-063.md) | Review 9 and phase 2 retrospective | 180 min | [P2](../../projects/P2-transformer-kv-cache.md) |

<!-- phase-days:end -->
