---
phase: 4
title: GPU kernels
weeks: [14, 18]
---

# Phase 4 · GPU kernels

Everything so far ran on a CPU. This phase moves the same ideas onto an NVIDIA GPU and writes
the kernels inference engines spend their time in. Week 14 covers the execution model (SMs,
warps, latency hiding), the GPU roofline, renting GPU time and your first CUDA kernel. Week 15
optimizes memory-bound kernels: coalescing, shared memory and bank conflicts, reductions with
warp shuffles, softmax and fusion. Week 16 climbs the matmul ladder to tensor cores and an
autotuned Triton matmul. Week 17 learns Nsight Systems and Nsight Compute, CUDA Graphs, and
FlashAttention for prefill and split-K for decode. Week 18 writes a quantized GEMV, a test
matrix, paged attention and PyTorch integration, and measures your kernels end to end.
GPU days need rented time (Day 94 plans a budget); each also has a CPU-only path through
Triton's interpreter and the models in `gpu_sim.py`.
Project: [P4 · GPU kernels for inference](../../projects/P4-gpu-kernels.md).

<!-- phase-days:start -->

**Week 14**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 92](day-092.md) | From CPU to GPU: SMs, warps and latency hiding | 90 min |  |
| [Day 93](day-093.md) | The GPU memory hierarchy and a GPU roofline | 90 min |  |
| [Day 94](day-094.md) | Getting GPU time and the CPU-only fallback | 90 min |  |
| [Day 95](day-095.md) | The CUDA programming model | 90 min |  |
| [Day 96](day-096.md) | Flex day 7 | 90 min |  |
| [Day 97](day-097.md) | P4 milestone 1: vector add, SAXPY and effective bandwidth | 210 min | [P4](../../projects/P4-gpu-kernels.md) |
| [Day 98](day-098.md) | Review 14: GPU fundamentals | 180 min | [P4](../../projects/P4-gpu-kernels.md) |

**Week 15**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 99](day-099.md) | Coalescing | 90 min |  |
| [Day 100](day-100.md) | Shared memory and bank conflicts: transpose | 90 min |  |
| [Day 101](day-101.md) | Reductions and warp shuffles | 90 min |  |
| [Day 102](day-102.md) | Softmax as a kernel | 90 min |  |
| [Day 103](day-103.md) | Normalization kernels and fusion | 90 min |  |
| [Day 104](day-104.md) | P4 milestone 2: fused softmax in Triton and CUDA | 210 min | [P4](../../projects/P4-gpu-kernels.md) |
| [Day 105](day-105.md) | Review 15: memory-bound kernels | 180 min | [P4](../../projects/P4-gpu-kernels.md) |

**Week 16**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 106](day-106.md) | Naive GPU matmul | 90 min |  |
| [Day 107](day-107.md) | Shared-memory tiling | 90 min |  |
| [Day 108](day-108.md) | Register tiling and occupancy | 90 min |  |
| [Day 109](day-109.md) | Tensor cores, cuBLAS and CUTLASS | 90 min |  |
| [Day 110](day-110.md) | Flex day 8 | 90 min |  |
| [Day 111](day-111.md) | P4 milestone 3: Triton matmul with autotuning | 210 min | [P4](../../projects/P4-gpu-kernels.md) |
| [Day 112](day-112.md) | Review 16: compute-bound kernels | 180 min | [P4](../../projects/P4-gpu-kernels.md) |

**Week 17**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 113](day-113.md) | Nsight Systems: the timeline | 90 min |  |
| [Day 114](day-114.md) | Nsight Compute: inside one kernel | 90 min |  |
| [Day 115](day-115.md) | Streams, launch overhead and CUDA Graphs | 90 min |  |
| [Day 116](day-116.md) | FlashAttention 1, 2 and 3 | 90 min |  |
| [Day 117](day-117.md) | Decode attention and split-K | 90 min |  |
| [Day 118](day-118.md) | P4 milestone 4: a flash-attention forward kernel in Triton | 210 min | [P4](../../projects/P4-gpu-kernels.md) |
| [Day 119](day-119.md) | Review 17: profiling and attention kernels | 180 min | [P4](../../projects/P4-gpu-kernels.md) |

**Week 18**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 120](day-120.md) | A quantized GEMV kernel | 90 min |  |
| [Day 121](day-121.md) | Testing kernels for correctness | 90 min |  |
| [Day 122](day-122.md) | Paged attention: block tables | 90 min |  |
| [Day 123](day-123.md) | Calling your kernel from PyTorch | 90 min |  |
| [Day 124](day-124.md) | Flex day 9 | 90 min |  |
| [Day 125](day-125.md) | P4 milestone 5: end-to-end integration and report | 210 min | [P4](../../projects/P4-gpu-kernels.md) |
| [Day 126](day-126.md) | Review 18 and phase 4 retrospective | 180 min | [P4](../../projects/P4-gpu-kernels.md) |

<!-- phase-days:end -->
