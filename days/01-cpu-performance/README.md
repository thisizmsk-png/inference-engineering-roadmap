---
phase: 1
title: CPU performance foundations
weeks: [1, 4]
---

# Phase 1 · CPU performance foundations

Every inference optimization is a contest between arithmetic and data movement. This phase
teaches you to see that contest on a machine you already own, where tools are free and
feedback is instant: you time code honestly, measure caches and bandwidth, learn what SIMD
and threads buy you, read hardware counters and profiles, and take one matrix multiply from
a textbook loop to a register-blocked, multi-threaded kernel placed on a roofline chart. By
Day 28 you can predict whether a kernel is compute-bound or memory-bound before you run it,
and you have a written measurement protocol that every later phase reuses. Project:
[P1 · CPU matmul and roofline benchmark harness](../../projects/P1-cpu-matmul-roofline.md).

<!-- phase-days:start -->

**Week 1**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 1](day-001.md) | Toolchain and your first timed loop | 90 min |  |
| [Day 2](day-002.md) | Benchmarking without lying to yourself | 90 min |  |
| [Day 3](day-003.md) | Memory layout: stack, heap and row-major arrays | 90 min |  |
| [Day 4](day-004.md) | Inside a CPU core: pipelines and instruction-level parallelism | 90 min |  |
| [Day 5](day-005.md) | Caches and the strided-access experiment | 90 min |  |
| [Day 6](day-006.md) | P1 milestone 1: naive matmul and the harness | 210 min | [P1](../../projects/P1-cpu-matmul-roofline.md) |
| [Day 7](day-007.md) | Review 1: measurement and memory | 180 min | [P1](../../projects/P1-cpu-matmul-roofline.md) |

**Week 2**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 8](day-008.md) | Memory bandwidth and the triad kernel | 90 min |  |
| [Day 9](day-009.md) | The roofline model | 90 min |  |
| [Day 10](day-010.md) | SIMD and your CPU's peak FLOP rate | 90 min |  |
| [Day 11](day-011.md) | Reading compiler output: auto-vectorization | 90 min |  |
| [Day 12](day-012.md) | Flex day 1 | 90 min |  |
| [Day 13](day-013.md) | P1 milestone 2: cache-blocked matmul | 210 min | [P1](../../projects/P1-cpu-matmul-roofline.md) |
| [Day 14](day-014.md) | Review 2: roofline and vectorization | 180 min | [P1](../../projects/P1-cpu-matmul-roofline.md) |

**Week 3**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 15](day-015.md) | Threads, data races and false sharing | 90 min |  |
| [Day 16](day-016.md) | Parallel matmul and scaling curves | 90 min |  |
| [Day 17](day-017.md) | Work partitioning: static versus dynamic scheduling | 90 min |  |
| [Day 18](day-018.md) | Hardware performance counters | 90 min |  |
| [Day 19](day-019.md) | Sampling profilers and flame graphs | 90 min |  |
| [Day 20](day-020.md) | P1 milestone 3: register-blocked micro-kernel | 210 min | [P1](../../projects/P1-cpu-matmul-roofline.md) |
| [Day 21](day-021.md) | Review 3: threads and profiling | 180 min | [P1](../../projects/P1-cpu-matmul-roofline.md) |

**Week 4**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 22](day-022.md) | Comparing against a tuned BLAS | 90 min |  |
| [Day 23](day-023.md) | GEMV is memory-bound: a preview of decode | 90 min |  |
| [Day 24](day-024.md) | Floating point: FP32, FP16, BF16 and accumulation error | 90 min |  |
| [Day 25](day-025.md) | A written measurement protocol | 90 min |  |
| [Day 26](day-026.md) | Flex day 2 | 90 min |  |
| [Day 27](day-027.md) | P1 milestone 4: final harness, roofline chart and report | 210 min | [P1](../../projects/P1-cpu-matmul-roofline.md) |
| [Day 28](day-028.md) | Review 4 and phase 1 retrospective | 180 min |  |

<!-- phase-days:end -->
