---
id: P1
title: CPU matmul and roofline benchmark harness
phase: 1
weeks: [1, 4]
---

# P1 · CPU matmul and roofline benchmark harness

You build a small C++ benchmark harness and use it to take one operation, single-precision
matrix multiply, from a textbook triple loop to a register-blocked, multi-threaded kernel. You
place every version on a roofline chart for your own machine and explain, with hardware
counters, why each step helped or did not. Matrix multiply is the operation that dominates
transformer compute; matrix-vector multiply (GEMV), which you add at the end, is the one that
dominates single-stream decoding. Everything later in the course reuses this harness and the
measurement protocol you write here.

## Spec

- Language: C++17, built with `-O3` and the native architecture flag, plus a `Makefile`.
- Command line: `./matmul <variant|all> <n> [threads]`, printing CSV rows
  `variant,n,threads,median_ms,p90_ms,gflops,max_abs_err,err_over_tol,ok`. An unknown variant
  name is an error (nonzero exit), never an empty table.
- Variants: `naive` (i-j-k), `ikj`, `blocked`, `threads`, `micro` (register-blocked with
  packed B), `micro_threads`; plus a separate `gemv` binary.
- Every variant is checked against an independent reference computed in `double` (not another
  float variant) and fails loudly, with a nonzero exit, if any entry is not finite or its error
  exceeds a stated tolerance. A `selftest` proves the check rejects a corrupted entry, a NaN and
  an unwritten row.
- Timing uses warm-up runs, at least five repetitions, and reports the median and p90.
- A `results/` folder holds raw CSV, a roofline SVG and `REPORT.md`; `PROTOCOL.md` describes
  how every number was produced.

Reference solution: [exercises/solutions/p1/](../exercises/solutions/p1/). Use it to get
unstuck or to compare after you finish, not as a starting point.

## Milestone 1

**Day 6 · Naive matmul and the harness.** A timing harness (warm-up, repetitions, median,
p90, a guard against dead-code elimination), a naive matmul, a correctness check, CSV output
and a GFLOP/s number for n = 256, 512 and 1024. Day 7 adds the i-k-j loop order.

## Milestone 2

**Day 13 · Cache blocking.** A blocked variant with a tile-size sweep (16 to 256), the
bandwidth number from Day 8 and peak-FLOP estimate from Day 10, and a first roofline chart
with naive, i-k-j and blocked on it.

## Milestone 3

**Day 20 · Register blocking and threads.** A micro-kernel that keeps an MR × NR block of C in
registers, packing of B, a threaded version, a scaling curve from 1 thread to all cores, and
`perf stat` counters (or the macOS fallback) for at least three variants.

## Milestone 4

**Day 27 · Final harness and report.** Comparison against a tuned BLAS (Day 22), the GEMV
binary (Day 23), the written protocol (Day 25), a final roofline chart and `REPORT.md`:
what you built, the numbers, the fraction of peak each variant reaches and why.

## Stretch goals

- Use explicit SIMD intrinsics (AVX2/AVX-512 or NEON) in the micro-kernel and compare with the
  compiler's auto-vectorized version.
- Add a second level of blocking sized to L2, in the style of the Goto paper's GEPACK layout.
- Pin threads to cores and measure the difference in run-to-run variance.
- Add an `fp16` or `bf16` storage variant that converts to `fp32` for arithmetic, and
  measure the effect on GEMV bandwidth.

## Rubric

| Area | 1 · Not yet | 2 · Developing | 3 · Solid | 4 · Excellent |
|---|---|---|---|---|
| Correctness | No reference check | Check exists, tolerance arbitrary | Every variant checked with a justified tolerance | Randomized shapes and edge sizes tested |
| Measurement | Single run | Repetitions, no percentiles | Warm-up, median and p90, protocol written | Variance reported, environment pinned, outliers explained |
| Performance | Naive only | Loop order or blocking | Register-blocked and threaded, ≥ 25% of BLAS | ≥ 50% of BLAS, with the gap explained |
| Analysis | Numbers without explanation | Some explanation | Each step explained with roofline and counters | Predictions written before measuring and checked |
| Communication | No report | Raw tables | Report with chart and conclusions | A newcomer could reproduce and learn from it |

## Acceptance criteria

- [ ] `make` builds `matmul` and `gemv` with `-Wall -Wextra` and no warnings.
- [ ] `./matmul all 512` prints one CSV row per variant and every `max_abs_err` is below the tolerance stated in `PROTOCOL.md`.
- [ ] `./matmul selftest` passes, `./matmul bogus 64` exits nonzero, and a deliberately broken variant (for example `=` instead of `+=` when storing the micro-kernel accumulators) makes `./matmul all 512` exit nonzero.
- [ ] `results/` contains raw CSV for n = 256, 512 and 1024 and for 1, 2, 4 … all threads.
- [ ] `results/roofline.svg` shows every variant against your machine's measured bandwidth and estimated peak.
- [ ] `REPORT.md` states the best GFLOP/s, its fraction of peak and of BLAS, and explains the largest remaining gap.
- [ ] `PROTOCOL.md` lists compiler, flags, CPU model, thread count, repetitions and how outliers are handled.
