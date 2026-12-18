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
