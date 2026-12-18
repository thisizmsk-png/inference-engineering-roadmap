# Reference solutions

Authoring environment for the **tested** files: Apple Clang (C11/C++17) and Python 3.9 using
the standard library only, on an ARM64 laptop, December 2026. Your numbers will differ; the
*shape* of the results (which variant wins and why) is what matters.

## P1 · CPU matmul and roofline harness (`p1/`)

| File | Day | What it shows | Status |
|---|---|---|---|
| [bench.h](p1/bench.h) | 2 | Warm-up, repetitions, median/p90, `do_not_optimize` | tested |
| [ilp.c](p1/ilp.c) | 4 | One dependent FMA chain versus four independent chains | tested |
| [cache_walk.c](p1/cache_walk.c) | 5 | Pointer-chase latency by working-set size; stride sweep | tested |
| [matmul.cpp](p1/matmul.cpp) | 6, 7, 13, 16, 20 | naive, ikj, blocked, threads, micro, micro_threads with a correctness check | tested |
| [triad.cpp](p1/triad.cpp) | 8 | STREAM-style triad bandwidth, 1 to N threads | tested |
| [peak.c](p1/peak.c) | 10 | Single-core vector FMA throughput with the GCC/Clang vector extension | tested |
| [false_sharing.cpp](p1/false_sharing.cpp) | 15 | Two counters on one cache line versus padded | tested |
| [schedule.cpp](p1/schedule.cpp) | 17 | Static versus dynamic scheduling of uneven work | tested |
| [blas_sgemm.cpp](p1/blas_sgemm.cpp) | 22 | Timing `cblas_sgemm` (OpenBLAS or Accelerate) | tested (Accelerate) |
| [gemv.cpp](p1/gemv.cpp) | 23 | Memory-bound GEMV, one versus eight accumulators | tested |
| [fp_formats.py](p1/fp_formats.py) | 24 | FP32/FP16/BF16 rounding and accumulation error | tested |
| [roofline.py](p1/roofline.py) | 9, 13, 27 | Roofline chart as SVG, standard library only | tested |

## P2 · Transformer from scratch with a KV cache (`p2/`)

| File | Day | What it shows | Status |
|---|---|---|---|
| [page_faults.c](p2/page_faults.c) | 29 | Minor page faults on first touch versus second touch | tested |
| [mmap_load.c](p2/mmap_load.c) | 30 | `read` into a buffer versus `mmap` and touch | tested |
| [bounded_queue.h](p2/bounded_queue.h), [queue_test.cpp](p2/queue_test.cpp) | 31 | Blocking bounded MPMC queue with `close()`; 4×4 producer/consumer test | tested (also under ThreadSanitizer) |
| [spsc_ring.cpp](p2/spsc_ring.cpp) | 32 | Lock-free SPSC ring with release/acquire | tested (also under ThreadSanitizer) |
| [async_server.py](p2/async_server.py) | 33 | Event loop with and without a blocking handler | tested |
| [pool_latency.cpp](p2/pool_latency.cpp) | 34 | Thread pool under open-loop Poisson load; p50/p90/p99 versus utilization | tested |
| [rope.py](p2/rope.py) | 43 | RoPE's relative-position property | tested |
| [sampling.py](p2/sampling.py) | 47 | Greedy, temperature, top-k, top-p | tested |
| [attention.py](p2/attention.py) | 41 | Causal attention versus `scaled_dot_product_attention` | untested (needs PyTorch) |
| [gpt2.py](p2/gpt2.py) | 46–55 | GPT-2 from tensors, KV cache, left-padded batching, check against `transformers` | untested (needs PyTorch) |
| [export_gpt2.py](p2/export_gpt2.py) | 59 | Writes the IEG2 weight format with `[out, in]` linear weights | untested (needs PyTorch) |
| [make_random_weights.py](p2/make_random_weights.py) | 60 | A random GPT-2-shaped model in IEG2, standard library only | tested |
| [gpt2.cpp](p2/gpt2.cpp) | 60–62 | C++ GPT-2: `mmap` loader, KV cache, persistent thread pool, self-test against a full recompute | tested on random weights (12 layers, d = 768) |

Measured during authoring with `gpt2.cpp` on a random 12-layer, d = 768, 8,000-token-vocabulary
model (366 MB): 12.2 ms per token on 1 thread, 4.5 ms on 8 threads with the persistent pool,
6.5 ms on 8 threads when threads were started per matrix-vector product. An earlier version that
stored weights `[in, out]` and split outputs across threads did not speed up at all.
