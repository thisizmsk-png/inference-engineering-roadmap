---
id: P4
title: GPU kernels for inference
phase: 4
weeks: [14, 18]
---

# P4 · GPU kernels for inference

You write the kernels an inference engine spends its time in, first in CUDA to see the hardware
and then in Triton to be productive: bandwidth-bound elementwise and reduction kernels, a fused
softmax, a tiled matrix multiply with autotuning, a flash-attention forward pass, and an INT8
GEMV for decode. Every kernel is tested against a reference, measured against the GPU's roofline,
and explained with a profiler. At the end you call them from PyTorch inside your GPT-2 and show
what they change end to end.

GPU time is rented by the hour (Day 94 plans a budget of roughly 25 GPU-hours on an L4-class
card). Every GPU day also has a CPU-only path: Triton's interpreter (`TRITON_INTERPRET=1`)
checks correctness (run one fixed kernel configuration there: autotuning benchmarks every
configuration with the GPU driver, which a CPU-only machine does not have), and the paper-and-pencil models in `gpu_sim.py` let you reason about
coalescing, bank conflicts and occupancy without a GPU.

## Spec

- `p4-kernels/kernels.cu`: one mode per kernel (SAXPY, transpose, reductions, softmax, matmul,
  INT8 GEMV), each timed with CUDA events and checked against a CPU reference. Check every
  variant immediately after it runs, on an output buffer poisoned with NaN, so no variant can
  pass on another's result; treat any non-finite output as a failure; run transpose and
  reduction on a size that is not a multiple of the tile or block; and include a mode that
  feeds the harness a deliberately wrong kernel and requires it to fail. Exit nonzero on any
  failure.
- `p4-kernels/triton_kernels.py`: fused softmax, autotuned matmul and causal/non-causal
  flash-attention forward, tested against PyTorch on odd shapes.
- `p4-kernels/tests/`: a test matrix per kernel (dtypes, shapes that do not divide the block
  sizes, edge cases) runnable with one command, on the GPU or with the Triton interpreter.
- `results/`: bandwidth and FLOP/s tables, a roofline chart with every kernel placed on it, and
  Nsight Systems and Nsight Compute captures with notes.
- `REPORT.md`: kernel-by-kernel results and the end-to-end effect on GPT-2 decode.

Reference solutions: [exercises/solutions/p4/](../exercises/solutions/p4/). The CUDA and Triton
files are untested drafts (written without GPU access) that print PASS or FAIL on first run;
`gpu_sim.py` and `split_k_attention.py` are tested on the CPU.

## Milestone 1

**Day 97 · Vector add, SAXPY and effective bandwidth.** A correct, error-checked SAXPY with
event timing, its effective bandwidth as a fraction of the datasheet peak, a block-size sweep, and
the coalesced-versus-strided comparison.

## Milestone 2

**Day 104 · Fused softmax in Triton and CUDA.** Row softmax in both, tested on widths that are
not powers of two, with achieved bandwidth compared to `torch.softmax` and to the copy kernel.

## Milestone 3

**Day 111 · Triton matmul with autotuning.** A tiled fp16 matmul with grouped ordering and an
autotuning search, compared to cuBLAS across sizes, with the chosen configurations explained.

## Milestone 4

**Day 118 · A flash-attention forward kernel in Triton.** Causal and non-causal attention matching
PyTorch's SDPA, timed across sequence lengths, with memory use compared to naive attention.

## Milestone 5

**Day 125 · End-to-end integration and report.** At least two of your kernels called from
PyTorch in GPT-2 decode on a GPU, with tokens per second before and after, a timeline capture,
and the report.

## Stretch goals

- Add register tiling (each thread computes a 4 × 4 or 8 × 8 block of outputs) to the CUDA matmul
  and close as much of the gap to cuBLAS as you can.
- Write the paged decode-attention kernel in Triton: read K and V through a block table, with
  split-K across the context.
- Port the INT8 GEMV to int4 with group-128 scales and unpack nibbles in registers.
- Capture a GPT-2 decode step in a CUDA graph and measure the launch-overhead saving at batch 1.

## Rubric

| Area | 1 · Not yet | 2 · Developing | 3 · Solid | 4 · Excellent |
|---|---|---|---|---|
| Correctness | Runs on one shape | Checked against a reference on a few shapes | Test matrix with odd shapes and stated tolerances per dtype | Tests also run on the CPU interpreter and catch injected bugs |
| Understanding | Copied structure | Can explain the indexing | Can explain each kernel's bottleneck on the roofline | Can predict the effect of a change (tile size, padding, warps) before measuring |
| Performance | Unmeasured | Times only | Bandwidth or FLOP/s as a fraction of peak, compared with a vendor baseline | Profile-driven improvement with Nsight evidence |
| Engineering | Scripts | Some structure | One command builds, tests and benchmarks | Results reproducible on a fresh rented machine from the README |
| Communication | No report | Numbers without context | Roofline chart and per-kernel explanations | A newcomer could learn GPU performance from the report |

## Acceptance criteria

- [ ] `kernels.cu` (or yours) builds with one command and every mode prints PASS on your GPU.
- [ ] The Triton tests pass on the GPU and under `TRITON_INTERPRET=1` with small shapes.
- [ ] SAXPY reaches at least 70% of the datasheet memory bandwidth, and the report explains the gap.
- [ ] The roofline chart places SAXPY, softmax, transpose, matmul and attention, with achieved numbers.
- [ ] The report includes one Nsight Systems timeline and one Nsight Compute analysis with conclusions. If `ncu` fails with `ERR_NVGPUCTRPERM` (no counter access, common on container instances; check it in Day 94's pre-flight), use [Day 114](../days/04-gpu-kernels/day-114.md)'s fallback instead: the Nsight Systems timeline plus a roofline placed from CUDA-event timings, registers from `nvcc -Xptxas -v`, occupancy from the occupancy API and bank conflicts from `gpu_sim.py`, labelled "derived, not profiled".
- [ ] GPT-2 decode on a GPU uses at least two of your kernels, with tokens per second before and after.

## CPU-only path

Without GPU time, meet each criterion above with its CPU alternate instead; the table has one row
per criterion, in the same order. Credit earned this way is **alternate credit**: in the progress
app tick *Met on the CPU-only path* as well, so it shows as a CPU alternate, never as a GPU result.
Label every number with a [result label](../NOTATION.md#result-labels), **measured (CPU)**,
**estimated** or **not measured**, and keep estimated numbers in their own table. The days work
the same way: every Phase 4 day whose exercise, Done-when items or minimum need a GPU run (28 of
the 35, Days 94–115, 118–121, 123 and 126) has a labelled CPU alternative in each of those places,
and the writing days accept numbers labelled measured (CPU) or estimated. What no CPU path can
give, such as cuBLAS TFLOP/s and the autotuner's choice on Day 111, is recorded as not measured.

| GPU criterion | CPU alternate | Label |
|---|---|---|
| `kernels.cu` builds and prints PASS on your GPU | `kernels.cu` compiles where `nvcc` is available (it needs no GPU), and the Triton version of each kernel passes under `TRITON_INTERPRET=1` on the same checks, including odd shapes and one injected bug the tests catch. Triton publishes Linux wheels only, so on macOS run the interpreter in a Linux container or a free Colab CPU runtime | measured (CPU) for correctness |
| Triton tests pass on the GPU and under the interpreter | The interpreter half alone, with small shapes; record the GPU half as not measured, with the reason | measured (CPU); GPU half not measured |
| SAXPY at 70% of datasheet bandwidth, gap explained | Your P1 `triad` bandwidth as a fraction of your CPU's datasheet memory bandwidth, with the gap explained; plus SAXPY's predicted time on a named GPU, 12 bytes per element divided by its datasheet bandwidth, with `gpu_sim.py`'s sector count showing which access pattern wastes transactions | measured (CPU) for triad, estimated for the GPU |
| Roofline with achieved numbers | The same chart with each kernel's arithmetic intensity and its *predicted* position for a named GPU, and your CPU's measured roofline from P1 beside it | estimated, and measured (CPU) for P1 |
| One Nsight Systems timeline and one Nsight Compute analysis | A PyTorch profiler trace of your GPT-2 decode on CPU ([`torch.profiler`](https://docs.pytorch.org/docs/stable/profiler.html), accessed 2026-12-18, with `export_chrome_trace`, opened in [Perfetto](https://ui.perfetto.dev/), accessed 2026-12-18), with the same questions answered: where the time goes, and what is launch or framework overhead | measured (CPU) |
| GPT-2 decode uses two of your kernels, tokens per second before and after | Two of your kernels called from GPT-2 decode on CPU through the interpreter (or the tested [split-K attention](../exercises/solutions/p4/split_k_attention.py) and your softmax), producing identical greedy tokens; the speed-up is the traffic model's estimate, not a measurement | measured (CPU) for correctness, estimated for speed |

The rubric's Performance row tops out at 3 on this path, because a level-4 profile-driven
improvement needs hardware counters. Every other row can reach 4.
