---
phase: 5
title: Serving
weeks: [19, 22]
---

# Phase 5 · Serving

A fast model is not a service. This phase builds the layer between users and the model and
measures it the way users experience it. Week 19 defines the serving metrics, builds an
open-loop load generator, explains latency curves with queueing theory, streams tokens over
HTTP and compares batching policies. Week 20 simulates schedulers, implements continuous
batching, reads the PagedAttention paper and builds a block allocator with preemption.
Week 21 adds prefix caching, chunked prefill, stop conditions and streaming detokenization,
metrics and SLOs, cancellation and backpressure, all covered by an automated test suite.
Week 22 tours vLLM, benchmarks it and llama.cpp's server, and compares them fairly with your
engine. Everything except the vLLM day runs on a laptop with the mock model.
Project: [P5 · A streaming LLM serving engine](../../projects/P5-serving-engine.md).

<!-- phase-days:start -->

**Week 19**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 127](day-127.md) | The request lifecycle and serving metrics | 90 min |  |
| [Day 128](day-128.md) | Load generation done right | 90 min |  |
| [Day 129](day-129.md) | Queueing: Little's law and utilization | 90 min |  |
| [Day 130](day-130.md) | Streaming over HTTP | 90 min |  |
| [Day 131](day-131.md) | Static, dynamic and continuous batching | 90 min |  |
| [Day 132](day-132.md) | P5 milestone 1: engine v0 with streaming | 210 min | [P5](../../projects/P5-serving-engine.md) |
| [Day 133](day-133.md) | Review 19 and a coding drill | 180 min | [P5](../../projects/P5-serving-engine.md) |

**Week 20**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 134](day-134.md) | A scheduler simulator | 90 min |  |
| [Day 135](day-135.md) | Continuous batching in the engine | 90 min |  |
| [Day 136](day-136.md) | The PagedAttention paper | 90 min |  |
| [Day 137](day-137.md) | A block allocator | 90 min |  |
| [Day 138](day-138.md) | Flex day 10 | 90 min |  |
| [Day 139](day-139.md) | P5 milestone 2: paged KV cache and preemption | 210 min | [P5](../../projects/P5-serving-engine.md) |
| [Day 140](day-140.md) | Review 20 and a design drill | 180 min | [P5](../../projects/P5-serving-engine.md) |

**Week 21**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 141](day-141.md) | Prefix caching | 90 min |  |
| [Day 142](day-142.md) | Chunked prefill | 90 min |  |
| [Day 143](day-143.md) | Stop conditions and streaming detokenization | 90 min |  |
| [Day 144](day-144.md) | Observability and SLOs | 90 min |  |
| [Day 145](day-145.md) | Failure modes, cancellation and backpressure | 90 min |  |
| [Day 146](day-146.md) | P5 milestone 3: the load-test suite | 210 min | [P5](../../projects/P5-serving-engine.md) |
| [Day 147](day-147.md) | Review 21 and a debugging drill | 180 min | [P5](../../projects/P5-serving-engine.md) |

**Week 22**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 148](day-148.md) | A tour of vLLM's architecture | 90 min |  |
| [Day 149](day-149.md) | Benchmarking vLLM | 90 min |  |
| [Day 150](day-150.md) | Benchmarking llama.cpp server | 90 min |  |
| [Day 151](day-151.md) | An apples-to-apples comparison | 90 min |  |
| [Day 152](day-152.md) | Flex day 11 and an open-source issue | 90 min |  |
| [Day 153](day-153.md) | P5 milestone 4: comparison report and engine design doc | 210 min | [P5](../../projects/P5-serving-engine.md) |
| [Day 154](day-154.md) | Review 22 and phase 5 retrospective | 180 min | [P5](../../projects/P5-serving-engine.md) |

<!-- phase-days:end -->
