---
id: P6
title: Capstone
phase: 6
weeks: [23, 25]
---

# P6 · Capstone

You choose one technique that makes inference scale or go faster, build it into the system you
already own, prove it correct, measure it honestly and present it the way you would to a hiring
committee or a design review. The capstone is judged on scope and judgment more than on the size
of the speedup: a well-measured negative result with a clear explanation passes; an unexplained
speedup does not.

Every option has a **simulation path** that runs on a laptop, and a **real-model path** that
extends it. They are graded separately, and the write-up keeps their evidence apart:

| Path | What it uses | What it can prove | What it cannot prove |
|---|---|---|---|
| Simulation | Option A: `TinyLM` as target and `TinyLM().draft()` as draft, from the [P5 reference backend](../exercises/solutions/p5/backend.py); B: one tensor-parallel block on CPU processes; C: the NKI CPU simulator | Correctness (exact greedy equality, the sampled distribution, tolerance), acceptance rate, tokens per target pass, KV rollback, integration, load behaviour of the scheduler | Any wall-clock speedup of a real model; the baseline is the same simulator with the feature off |
| Real model | A: GPT-2 with a smaller draft; B: the full model across workers or GPUs; C: Trainium or Inferentia | Measured speedup, end-to-end latency and cost, on CPU or GPU, labelled as such | Nothing beyond the hardware it ran on |

The simulation path alone can earn a pass on every row of the rubric except Measurement level 4,
which needs real-model numbers. A GPU or a Trainium/Inferentia instance makes the numbers more
interesting but is not required.

## Spec

Choose **one** option on Day 159 and record why in `p6/DESIGN.md`.

- **Option A · Speculative decoding in your P5 engine.** A draft model (for example
  [distilgpt2](https://huggingface.co/distilbert/distilgpt2) (accessed 2026-12-18) drafting for your GPT-2, or an n-gram
  drafter built from the prompt) proposes k tokens; the target verifies them in one forward pass.
  Greedy acceptance must reproduce greedy output exactly; sampled acceptance must reproduce the
  target distribution (Day 158's rule); both are built on Day 160, before any measurement.
  Integrated behind a flag, with KV blocks reserved for draft positions and released on
  rejection, and a rollback test (Day 164) passing before the load curves.
- **Option B · Tensor-parallel or disaggregated inference.** Either a 2- or 4-way tensor-parallel
  transformer (Megatron split, Day 156; one block is the simulation-path minimum, the whole GPT-2
  is the real-model path) behind your engine's model interface, with workers as processes
  on CPU or as GPUs; or prefill and decode in separate worker pools with the KV cache handed over
  between them. Outputs must match the single-worker model to a stated tolerance.
- **Option C · An AWS Neuron NKI kernel.** A matmul, fused softmax or attention kernel written in
  NKI, tested against a NumPy reference in the NKI CPU simulator, and benchmarked on hardware if
  you have it. Follow [tracks/neuron-nki.md](../tracks/neuron-nki.md).

Every option produces:

- `p6/DESIGN.md`: context, goals, non-goals, design, alternatives, measurement plan with a numeric
  success threshold, risks, plan, and a "Review" section (Days 159 and 161).
- `p6/tests/`: correctness tests runnable with one command (Day 162).
- `p6/RESULTS.md`: baseline, sweep, load curves and ablations with spread (Days 160–167).
- `p6/WRITEUP.md`, `p6/README.md`, a demo of at most two minutes and `p6/adr/` (Days 169–174).

Reference solutions for the building blocks: [exercises/solutions/p6/](../exercises/solutions/p6/),
standard-library Python and tested: a ring all-reduce simulator, a 2-way tensor-parallel MLP with
`multiprocessing`, and speculative sampling with a distribution test.

## Milestone 1

**Day 160 · Design doc, baseline and core.** `DESIGN.md` with a success threshold, the baseline
measured under the plan, and the core mechanism working end to end on at least one input (for
Option A, both greedy and sampled acceptance). Reviewed on Day 161 against the checklist below.

## Milestone 2

**Day 167 · Tested, integrated and measured.** Correctness tests (Day 162), a parameter sweep on two
workloads (Day 163, on the standalone core and labelled as such), integration into the P5 engine
behind a flag with its rollback test (Day 164), open-loop load curves with the feature on and off
(Day 165), and at least two ablations (Day 167). Every number carries a [result label](../NOTATION.md#result-labels): simulation, measured (CPU) or measured (GPU).

## Milestone 3

**Day 174 · Portfolio and demo.** A write-up a stranger can follow (Day 169), ADRs (Day 170), the
runbook tested by a measured game day (Day 171), a README with a quick start and a demo of at most
two minutes.

## Design-review checklist

Use it on Day 161 (and on any design doc you review later):

1. Are the goals measurable, and is there a numeric success threshold fixed in advance?
2. Are the non-goals explicit, and do they rule out the obvious scope creep?
3. Is the baseline the strongest fair one (not a deliberately weak version)?
4. Does every number in the design (memory, bandwidth, FLOPs) show its arithmetic and assumptions?
5. Are at least two real alternatives described fairly, each with the reason it lost?
6. Is correctness defined (exact equality, distribution test or tolerance) and testable?
7. Does the measurement plan name workloads, metrics with units, runs and spread?
8. Are the main risks listed with what you will do if each happens?
9. Could someone else build and measure it from the doc alone?
10. Is there a point at which you would stop or change course, and is it written down?

## Interview rubric

Used on Days 172, 177 and 179. Score each row 1–4 with one sentence of evidence.

| Area | 1 · Not yet | 2 · Developing | 3 · Solid | 4 · Excellent |
|---|---|---|---|---|
| Requirements | Starts designing at once | Asks some questions | Clarifies latency targets, traffic shape and scale before designing | Also states assumptions and what would change the design |
| Capacity math | None | Rough numbers, gaps | Tokens per second, KV bytes, GPUs per replica, replica count | Checks numbers against a known reference point and revises |
| Design | Boxes without reasons | Reasonable components | Batching, memory, parallelism and routing chosen with reasons | Trade-offs compared with numbers; failure and overload handled |
| Operations | Not mentioned | Mentions monitoring | SLOs, alerts, autoscaling and rollout | Runbook-level detail on the two most likely incidents |
| Evidence | Claims without numbers | Numbers without a source | Each number labelled simulation, measured (CPU) or measured (GPU) | Says what each kind of evidence can and cannot support, unprompted |
| Communication | Hard to follow | Mostly clear | Structured, checks in with the interviewer | Drives the session, adapts to hints, summarizes the decision |
| Coding (coding rounds) | Does not finish | Works with help | Correct, tested, explained aloud | Clean, tested edge cases, complexity stated without prompting |

## Stretch goals

- Option A: tree-based drafting (several candidate continuations verified in one pass, as in
  [Medusa](https://arxiv.org/abs/2401.10774) (accessed 2026-12-18) or [EAGLE](https://arxiv.org/abs/2401.15077) (accessed 2026-12-18)), or an
  adaptive k chosen per step from batch size and measured acceptance.
- Option B: overlap the all-reduce with the next layer's compute and measure the gain, or add
  disaggregation on top of tensor parallelism.
- Option C: a second kernel, or a comparison of the same kernel in Triton on a GPU.
- Any option: a short public blog post of the write-up, or a contribution of a benchmark or fix to
  an open-source inference engine.

## Rubric

| Area | 1 · Not yet | 2 · Developing | 3 · Solid | 4 · Excellent |
|---|---|---|---|---|
| Scope and design | No design doc | Doc without alternatives or threshold | Doc meets the checklist | Review findings resolved in the doc; decisions recorded as ADRs |
| Correctness | Works on one input | Some tests | Exact, distributional or tolerance tests as appropriate, including edge cases | Tests proven to fail on injected bugs |
| Measurement | One number | Baseline and result | Sweep, load curves with spread, comparison with the threshold | Ablations attribute the result; gap to the model explained |
| Engineering | Standalone script | Integrated with manual steps | Behind a flag in the engine, one-command tests | Passes the stranger test from a fresh clone |
| Operations | No runbook | Runbook never exercised | Game day measured before, during and after, with a canary stop threshold, rollback and recovery to baseline | A reviewer replayed the game day from the runbook alone and got the same outcome |
| Communication | No write-up | Write-up without context | Public-quality write-up and demo | A reader without context retells the headline correctly |

## Acceptance criteria

- [ ] `p6/DESIGN.md` meets the design-review checklist and has a "Review" section with at least five resolved findings.
- [ ] Correctness tests run with one command and pass: exact greedy equality and a distribution test (A), tolerance against the single-worker model (B) or against NumPy (C).
- [ ] `RESULTS.md` has the baseline, a sweep on two workloads, on/off load curves (A and B) or tile-size results (C), at least two ablations, and the result stated against the success threshold.
- [ ] The feature runs inside the P5 engine behind a flag (A and B), or the kernel is callable from your model code (C).
- [ ] `WRITEUP.md`, `README.md`, at least two ADRs and a demo of at most two minutes exist, and the quick start works from a fresh clone.
- [ ] Every result in `RESULTS.md` and `WRITEUP.md` carries a [result label](../NOTATION.md#result-labels) (simulation, measured (CPU) or measured (GPU)), and no speedup claim rests on simulation alone.
- [ ] The Day 171 game day has a table of TTFT p99, error rate and free KV blocks before, during and after the incident; a canary stop threshold written down before it started; the rollback taken; and recovery to within the baseline's spread.
- [ ] If the engine shares a prefix cache, a test shows two tenants never share cache blocks.
- [ ] A reviewer (a study partner, or you a week later from a fresh clone) replayed the game day from the runbook alone and recorded the result.
- [ ] The capstone's integration was opened as a pull request in your `ie-lab` repository (not your fork of the course) and reviewed by another person, your study buddy on Day 170, with every comment answered and `Review status: peer-verified` recorded; you reviewed theirs. Day 170's solo fallback records `provisional (solo)` instead, which completes the day but not this criterion until a person reviews the pull request.
- [ ] One scoped open-source contribution to vLLM, SGLang or llama.cpp (Days 152 and 166): a pull request, or a reproduction, bisect result or benchmark posted on an issue, linked from `p6/README.md` whatever its review outcome.
