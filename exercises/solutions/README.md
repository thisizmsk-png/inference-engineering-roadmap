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
| [matmul.cpp](p1/matmul.cpp) | 6, 7, 13, 16, 20 | naive, ikj, blocked, threads, micro, micro_threads; independent double oracle with a per-entry fp32 error bound, finite check, nonzero exit on failure or unknown variant, `selftest` with deliberately wrong outputs | tested |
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
| [attention.py](p2/attention.py) | 41 | Causal attention versus `scaled_dot_product_attention` | untested locally; CI-verified once pushed (`ci.sh torch`) |
| [gpt2.py](p2/gpt2.py) | 46–55 | GPT-2 from tensors, KV cache, left-padded batching; `check`, `cache` and `batch` assert logits within 1e-3, argmax and greedy tokens on 3 prompts and exit 1 on any mismatch | untested locally; CI-verified once pushed (`ci.sh torch`) |
| [export_gpt2.py](p2/export_gpt2.py) | 59 | Writes the IEG2 weight format with `[out, in]` linear weights | untested locally; CI-verified once pushed (`ci.sh torch`) |
| [make_random_weights.py](p2/make_random_weights.py) | 60 | A random GPT-2-shaped model in IEG2, standard library only | tested |
| [gpt2.cpp](p2/gpt2.cpp) | 60–62 | C++ GPT-2: `mmap` loader, KV cache, persistent thread pool, self-test against a full recompute | tested on random weights (12 layers, d = 768) |

Measured during authoring with `gpt2.cpp` on a random 12-layer, d = 768, 8,000-token-vocabulary
model (366 MB): 12.2 ms per token on 1 thread, 4.5 ms on 8 threads with the persistent pool,
6.5 ms on 8 threads when threads were started per matrix-vector product. An earlier version that
stored weights `[in, out]` and split outputs across threads did not speed up at all.

## P3 · Inference arithmetic and a quantization study (`p3/`)

| File | Day | What it shows | Status |
|---|---|---|---|
| [calc.py](p3/calc.py) | 64–69, 80, 89 | Resident vs multiplied vs read parameters (input embedding is a lookup), KV bytes, decode and prefill lower bounds, total-throughput upper bound, MoE experts touched at decode and prefill, capacity warnings | tested |
| [quant.py](p3/quant.py) | 71–80 | Format decoding (fp32, fp16, bf16, E4M3, E5M2), int8/int4 at three granularities, int4 packing, outliers with decomposition and smoothing, FP8 simulation, activation-aware scaling | tested (`python3 quant.py`) |
| [int8_gemv.cpp](p3/int8_gemv.cpp) | 76 | Weight-only INT8 GEMV with per-row scales versus FP32, across thread counts | tested |
| [online_softmax.py](p3/online_softmax.py) | 85–86 | Online softmax, the merge rule, tiled attention matching naive attention (causal and not) | tested |
| [ppl.py](p3/ppl.py) | 73, 75, 79–81 | Sliding-window perplexity plus masked KL and top-1 vs fp32 with fake-quantized weights (int8, int4 grouped, FP8) and KV cache; tied head excluded by storage identity; `--selftest` fixture for KL and top-1 | untested locally; CI-verified once pushed (`ci.sh torch`) |

Measured during authoring with `int8_gemv` on an 8,192 × 8,192 GEMV (a 12-core laptop):

| Threads | FP32 ms | INT8 ms | INT8 speedup |
|--:|--:|--:|--:|
| 1 | 8.24 | 8.63 | 0.96× |
| 4 | 2.24 | 2.22 | 1.01× |
| 8 | 2.18 | 1.16 | 1.87× |
| 12 | 2.26 | 1.04 | 2.17× |

FP32 stops scaling at about 120 GB/s from 4 threads (DRAM-bound); INT8 keeps scaling because it
moves 4× fewer bytes but is limited per core by its convert-and-multiply work. The llama.cpp
commands for Day 83 were checked against the help output of llama.cpp build 11960; the sweep
itself was not run during authoring.

## P4 · GPU kernels for inference (`p4/`)

| File | Day | What it shows | Status |
|---|---|---|---|
| [gpu_sim.py](p4/gpu_sim.py) | 93, 99, 100, 108 | Sectors per warp access, shared-memory bank conflicts, occupancy limits for A100, L4 and H100 | tested |
| [split_k_attention.py](p4/split_k_attention.py) | 117, 122 | Split-K decode attention with the merge step; a paged KV cache read through block tables | tested |
| [kernels.cu](p4/kernels.cu) | 97–107, 109, 120 | SAXPY, transpose (naive, tiled, padded), reductions, online softmax, matmul (naive, tiled, cuBLAS), INT8 GEMV; each transpose, reduction and matmul variant (naive, tiled, cuBLAS separately) is written to a freshly NaN-poisoned buffer and checked before the next runs; non-finite values are rejected; transpose at n = 1000 and reduce at n = 1,000,003 test the guards; `inject` mode proves a wrong transpose, a NaN and a naive matmul missing one k term all fail while a correct matmul passes | untested (no NVIDIA GPU or nvcc during authoring; host and device syntax checked with clang against stub headers) |
| [triton_kernels.py](p4/triton_kernels.py) | 97, 104, 111, 118 | Vector add, fused softmax, autotuned matmul, causal flash-attention forward; `--cpu` runs under `TRITON_INTERPRET=1`, where the matmul skips autotuning and uses one fixed config | untested locally; CI-verified once pushed (`ci.sh torch`) |

The untested files were reviewed by hand for indexing, masking and synchronization, but expect
to fix small problems on first compile. Their built-in checks tell you whether they work.

[ci.sh](ci.sh) runs the built-in checks that need no GPU. `sh ci.sh stdlib` needs nothing beyond
Python and a C/C++ compiler (it passed on the authoring laptop). It runs every stdlib Python file:
most exit nonzero on a wrong result, while `fp_formats.py` and `sampling.py` only print a table,
so for them CI is a smoke run (they execute without error) and you read the output yourself;
`roofline.py` and `make_random_weights.py` just have to produce their files. It compiles every
C/C++ file in P1 to P3 with warnings as errors, runs the three with a pass/fail gate (`matmul`,
`gpt2` and `int8_gemv` at 512 × 512), and smoke-runs `mmap_load`, `queue_test` and `spsc_ring`;
the other C/C++ files are timing tools whose output you read yourself. `blas_sgemm.cpp` is skipped, with a message,
where no BLAS library is installed.
`sh ci.sh torch` runs the PyTorch, transformers and Triton-interpreter files on a CPU. The GitHub Actions workflow
[solutions.yml](../../.github/workflows/solutions.yml) runs both on every push that touches this
folder and keeps the exact package versions as an artifact. `kernels.cu` and the Triton GPU path
still need a CUDA machine.

## P5 · A streaming LLM serving engine (`p5/`)

| File | Day | What it shows | Status |
|---|---|---|---|
| [sched_sim.py](p5/sched_sim.py) | 129, 131, 134 | M/M/1 against theory and Little's law; static, dynamic and continuous batching under Poisson load | tested |
| [backend.py](p5/backend.py) | 132, 140, 158–160 | The backend interface (`logits`, `next_token`): the timing mock and `TinyLM`, a deterministic model with real logits over the whole context, probabilities, seeded sampling, a `draft()` model and `verify()` (k+1 logit rows) for speculative decoding, with a simulated step cost (`sim_cost_ms`) because the Python draft is not actually faster | tested (`--selftest`, and engine tests run on it) |
| [block_manager.py](p5/block_manager.py) | 137, 139, 141 | Paged KV blocks with reference counts; reserved versus computed positions, with blocks published to the prefix cache only after their KV exists; chained block hashes with an optional per-tenant namespace, LRU eviction, failure without leaks | tested |
| [detok.py](p5/detok.py) | 143 | Incremental UTF-8 detokenization and stop strings that never leak | tested |
| [engine.py](p5/engine.py) | 130–145 | Asyncio HTTP/SSE engine whose backend (mock or `--backend tiny`) reads its context back through the block table: per-tenant prefix-cache isolation, 400 for requests that can never fit the KV pool, per-request failure isolation, continuous batching, paging, preemption by recompute, prefix caching, chunked prefill, stop token, metrics, cancellation, 429 backpressure, OpenAI-style `/v1/completions` | tested via `loadgen.py --selftest` and `python3 -m unittest test_engine` |
| [loadgen.py](p5/loadgen.py) | 128, 146, 149–151 | Open- and closed-loop load with a seeded, fixed-length or replayed (JSONL) workload and token-id prompts; HTTP chunked decoding and an incremental SSE parser; success only on `[DONE]`; output tokens from server `usage` (chunk counts labelled as such); TTFT/TPOT/chunk-gap/E2E percentiles, goodput; `--selftest` checks the engine end to end | tested (`--selftest`, `python3 -m unittest test_loadgen`) |

Measured during authoring with the mock model (`loadgen.py --selftest`): at 10 requests per
second TTFT p99 was 34 ms; at 40 requests per second it rose to 449 ms and goodput (TTFT under
200 ms, TPOT under 50 ms) fell to 17.8 of 20.7 completed requests per second. In `sched_sim.py`,
continuous batching kept median TTFT near 40 ms at 6 requests per second where static and
dynamic batching exceeded 30 s.

## P6 · Capstone building blocks (`p6/`)

| File | Day | What it shows | Status |
|---|---|---|---|
| [ring_allreduce.py](p6/ring_allreduce.py) | 155 | Ring all-reduce (reduce-scatter then all-gather) for 2–8 workers, checked against a direct sum, with bytes sent per worker against 2(N−1)/N × the buffer size; ring against a naive gather for the Day 155 exercise | tested |
| [tp_mlp.py](p6/tp_mlp.py) | 156 | A Megatron-style tensor-parallel MLP across 2 and 4 worker processes, matching the unsplit MLP; shows why a row split of the first matrix needs an extra all-reduce | tested |
| [spec_sampling.py](p6/spec_sampling.py) | 158, 162, 163 | The speculative acceptance rule with a chi-squared test; a draft-then-verify loop with exact greedy equality and a matching 2-token joint distribution; measured tokens per step against (1 − α^(k+1)) / (1 − α); the Day 158 exercise | tested |

Measured during authoring: a 32 MiB fp16 all-reduce on 8 GPUs at an assumed 300 GB/s per GPU
takes about 0.20 ms with the ring and 1.57 ms through one worker. With a draft token costing 5% of
a target step, the best draft length is k = 4 (1.92× speedup) at α = 0.6 and k = 10 (3.70×) at
α = 0.85.
