# Outline

This page is the plan for the whole course: who it is for, what you will be able to do at the
end, how the 180 days are paced, and how six projects grow across them. Read it once before
Day 1, then come back at every phase boundary.

## Who this is for

You are a working software engineer at roughly SDE-1 level. You ship backend or application
code comfortably: services, APIs, queues, databases, tests, code review. You have not spent much
time below the language runtime. Words like *cache line*, *warp*, *arithmetic intensity* or
*KV cache* are fuzzy. You want to become the engineer a team trusts to make model inference
fast, cheap and reliable, and to grow into SDE-2 scope while doing it.

### Prerequisites

You should already be able to:

- write and debug a few hundred lines of Python or another high-level language;
- use Git, a terminal and a text editor without thinking about them;
- read basic C-like syntax (braces, loops, functions), even if you have not written C;
- multiply two small matrices by hand and know what a dot product is.

If any of these is shaky, do the ten optional ramp-up days (R1–R10) first. They take about
ten hours in total.

You do **not** need prior C++, GPU, CUDA, machine learning or PyTorch experience.

## Learning outcomes

By Day 180 you can:

1. **Reason about performance from first principles.** Given a kernel or a model and a
   machine, estimate its compute and memory traffic, place it on a roofline, and predict
   whether it is compute-bound or memory-bound before measuring.
2. **Measure honestly.** Design a benchmark with warm-up, repetitions, percentiles, pinned
   configuration and a written protocol; spot and avoid coordinated omission, dead-code
   elimination and noisy neighbours.
3. **Explain and implement transformer inference.** Write a decoder-only transformer forward
   pass with a KV cache from scratch (PyTorch, then C++), and explain prefill versus decode.
4. **Trade accuracy for speed deliberately.** Quantize weights and the KV cache (INT8, INT4,
   FP8 concepts), measure the quality cost, and choose a format with evidence.
5. **Write and profile accelerator kernels.** Write memory-bound and compute-bound kernels in
   CUDA or Triton, use Nsight Systems and Nsight Compute (or a CPU-only fallback), and explain
   coalescing, shared memory, occupancy and fusion.
6. **Build and benchmark a serving engine.** Implement continuous batching and a paged KV
   cache with prefix caching and chunked prefill, then compare against vLLM and llama.cpp on
   time to first token, time per output token, throughput and tail latency.
7. **Scale and accelerate.** Explain tensor, pipeline and expert parallelism, collective
   communication costs, disaggregated prefill and decode, and speculative decoding, and
   deliver one of them as a measured capstone. Size the 2026 frontier on paper: FP4 formats on
   Blackwell, multi-head latent attention, long context, multi-LoRA serving and constrained
   decoding, and plan a deployment (container, autoscaling signal, cold start, rollout).
8. **Operate at SDE-2 level.** Write design docs and runbooks, own ambiguous problems end to
   end, debug performance regressions systematically, and pass an inference-focused interview
   loop (system design, performance debugging, coding). Work under review: a study buddy
   reviews your design doc and capstone pull request, you review theirs, and you make one
   scoped contribution to an open-source inference engine. See [SDE2-LEVEL.md](SDE2-LEVEL.md).
   The course is preparation for production experience, not proof of it.

## Time budget and weekly rhythm

The course assumes a full-time job. Day 1 is a Monday.

| Day of week | Kind of day | Time |
|---|---|---|
| Monday–Friday | Focused session: one concept, one small build, one measurement | 90 min |
| Saturday | Project day: a project milestone | 210 min (3.5 h) |
| Sunday | Weekly review: spaced retrieval, fix gaps, weekly log, light project polish | 180 min (3 h) |
| Friday of every even week | Flex / catch-up day (replaces new material) | 90 min |

That is **7.5 h on weekdays + 6.5 h at the weekend = about 14 h per week**. Each day also
lists a *minimum viable day* of 15–30 minutes for days when life happens; doing it keeps the
chain alive without pretending you did the full day.

Flex days fall on Days 12, 26, 40, 54, 68, 82, 96, 110, 124, 138, 152 and 166. Weekly review
days are every Sunday: Days 7, 14, 21 … 175. Week 26 has only five days (176–180) and ends the
course on a Friday.

If you fall behind, do **not** skip ahead. Use the next flex day, then drop stretch goals,
never the core milestones. If you are more than a week behind, push the calendar; the day
numbers are a sequence, not dates.

### What a day looks like

Every day has the same shape, so you never have to decide what to do next:

1. **Outcome**: what you can do at the end, plus the artifact you will have (code, a number, notes).
2. **Before you start**: which earlier day it builds on.
3. **Steps**: 3–6 ordered steps with minutes that add up to the day's budget.
4. **Exercise**: one task sized to the day, with a clear "done when".
5. **Minimum viable day**: the 15–30 minute version.
6. **Self-check**: 3–4 questions with hidden answers; answer from memory before opening.
7. **Project milestone** (project days only) and **Sources** (with access dates).
8. **Carry forward**: the link to the next day and what it will need from today.

Keep a lab repository of your own (the course calls it `ie-lab/`) with one folder per project
and a `notes/` folder with one short note per day. Your notes, numbers and charts are the
portfolio at the end.

## Hardware path

| Phase | What you need | Cost |
|---|---|---|
| 0–3 | Any laptop or desktop. Linux (native, VM or WSL2) is best for `perf`; macOS works with noted fallbacks | none |
| 4 | An NVIDIA GPU for about 25 hours, planned on Day 94 as sessions (five 3-hour project days and ten 1-hour measurement sessions, setup and teardown included), rented by the hour | roughly $15–$40 |
| 5 | CPU is enough for your own engine with a small model and for llama.cpp's server. A GPU for 4–8 hours to run vLLM well, or vLLM's CPU backend | roughly $0–$20 |
| 6 | CPU is enough for the capstone's simulation path (graded separately from the real-model path); optional GPU hours for real-model speed-ups; optional AWS Neuron track | $0–$40 |

That is 25–40 GPU hours for the whole course. **Without any GPU** you can still finish every
day and every project checklist through its CPU-only path (Triton's interpreter in a Linux
container or Colab on macOS, traffic models, PyTorch's profiler on CPU, vLLM's CPU backend, the
capstone simulation path). Every Phase 4 day that runs on a GPU (28 of 35) states its labelled
CPU alternative for the exercise, Done-when items and minimum. Some results change kind, and a
few GPU numbers, such as cuBLAS TFLOP/s on Day 111, are recorded as **not measured**. Every
number carries a [result label](NOTATION.md#result-labels) (**measured (GPU)**, **measured
(CPU)**, **estimated**, **simulation** or **not measured**), and no estimate or simulation is
presented as a GPU measurement; see [README.md](README.md#hardware-and-cost),
[P4's CPU-only path](projects/P4-gpu-kernels.md#cpu-only-path) and
[P5's](projects/P5-serving-engine.md#cpu-only-path). If a rented instance blocks GPU
performance counters, Day 94's pre-flight check catches it in the first five minutes and
Day 114 gives the fallback.

Prices are rough, taken from public on-demand price lists (an L4 or RTX 4090 class GPU for
under $1 per hour, an A100 around $2 per hour, an H100 around $3–$4.50 per hour at the time
of writing). Check current prices; see [README.md](README.md#hardware-and-cost).

## The six phases

Phases are aligned to weeks so every phase starts on a Monday. They average 30 days.

| Phase | Weeks | Days | Theme | Project finished |
|---|---|---|---|---|
| 1 | 1–4 | 1–28 | CPU performance foundations: C++, caches, SIMD, threads, perf counters, roofline | P1 |
| 2 | 5–9 | 29–63 | Linux and concurrency for servers; PyTorch; a transformer from scratch with a KV cache; C++ port | P2 |
| 3 | 10–13 | 64–91 | Inference arithmetic and quantization; attention cost; online softmax | P3 |
| 4 | 14–18 | 92–126 | GPU architecture, CUDA and Triton kernels, profiling, FlashAttention, paged attention | P4 |
| 5 | 19–22 | 127–154 | Serving: metrics, load testing, continuous batching, paged KV cache, prefix caching, chunked prefill, vLLM and llama.cpp baselines | P5 |
| 6 | 23–26 | 155–180 | Distributed inference, speculative decoding, capstone, design docs, interview preparation | P6 |

### Phase 1 · CPU performance foundations (Days 1–28)

Why: every inference optimization is a fight between arithmetic and memory traffic. You learn
to see that fight on a machine you already own, where the tools are free and the feedback is
instant. You also learn to measure, which every later phase depends on.

**Week 1.** 1 Toolchain and your first timed loop · 2 Benchmarking without lying to yourself ·
3 Memory layout: stack, heap, row-major arrays · 4 Inside a CPU core: pipelines and
instruction-level parallelism · 5 Caches and the strided-access experiment · 6 *P1: naive
matmul and the harness* · 7 *Review 1*

**Week 2.** 8 Memory bandwidth and the triad kernel · 9 The roofline model · 10 SIMD and your
CPU's peak FLOP rate · 11 Reading compiler output: auto-vectorization · 12 *Flex 1* ·
13 *P1: cache-blocked matmul* · 14 *Review 2*

**Week 3.** 15 Threads, data races and false sharing · 16 Parallel matmul and scaling
curves · 17 Work partitioning: static versus dynamic scheduling · 18 Hardware performance
counters · 19 Sampling profilers and flame graphs · 20 *P1: register-blocked micro-kernel* ·
21 *Review 3*

**Week 4.** 22 Comparing against a tuned BLAS · 23 GEMV is memory-bound: a preview of decode ·
24 Floating point: FP32, FP16, BF16 and accumulation error · 25 A written measurement protocol ·
26 *Flex 2* · 27 *P1: final harness, roofline chart and report* · 28 *Review 4 and phase
retrospective*

### Phase 2 · Linux, concurrency, PyTorch and the transformer (Days 29–63)

Why: a serving engine is a concurrent Linux program that runs a transformer. You learn the
operating-system pieces a server leans on, then build the model itself twice, in PyTorch for
clarity and in C++ for control, so nothing about inference stays a black box.

**Week 5.** 29 Virtual memory and page faults · 30 Loading weights with `mmap` · 31 Mutexes,
condition variables and a bounded queue · 32 Atomics, memory ordering and a ring buffer ·
33 Event loops and async I/O · 34 *Lab: thread pool with a latency histogram* · 35 *Review 5*

**Week 6.** 36 PyTorch tensors: shape, stride, view · 37 Inference mode, dtypes and timing
PyTorch honestly · 38 Linear layers, activations and FLOPs per token · 39 Tokenization ·
40 *Flex 3* · 41 *P2: attention from scratch* · 42 *Review 6*

**Week 7.** 43 Embeddings and positions (learned and RoPE) · 44 LayerNorm, RMSNorm and
residual streams · 45 Multi-head, multi-query and grouped-query attention · 46 Loading real
GPT-2 weights · 47 Sampling: greedy, temperature, top-k, top-p · 48 *P2: GPT-2 forward pass
that matches the reference* · 49 *Review 7*

**Week 8.** 50 Why a KV cache: prefill versus decode · 51 Implementing the KV cache ·
52 Measuring prefill and decode separately · 53 KV cache memory arithmetic · 54 *Flex 4* ·
55 *P2: batched generation with padding and masks* · 56 *Review 8*

**Week 9.** 57 `torch.profiler` and traces · 58 `torch.compile` on CPU · 59 Exporting weights
to your own binary format · 60 C++ forward pass, part 1 · 61 C++ forward pass, part 2:
validation · 62 *P2: C++ decode speed, profiling and threads* · 63 *Review 9 and phase
retrospective*

### Phase 3 · Inference arithmetic and quantization (Days 64–91)

Why: before touching a GPU you should be able to predict, on paper, how fast a model can
possibly run and where the bytes go. Quantization is the first lever that changes those
bytes, and it teaches you to treat quality as a measured quantity.

**Week 10.** 64 FLOPs and bytes per token · 65 Ops-to-byte ratio and the critical batch size ·
66 A latency model for decode · 67 A latency model for prefill and attention · 68 *Flex 5* ·
69 *P3: the inference calculator* · 70 *Review 10*

**Week 11.** 71 Number formats bit by bit · 72 Quantization: scales, zero points, granularity ·
73 Weight-only INT8 and a perplexity harness · 74 Outliers and why activations are hard ·
75 INT4 group quantization and packing · 76 *P3: INT8 GEMV in your C++ engine* · 77 *Review 11*

**Week 12.** 78 GPTQ and AWQ: the ideas · 79 FP8 formats and simulated FP8 · 80 KV cache
quantization · 81 Evaluating quality without fooling yourself · 82 *Flex 6 (finishes P3 milestone 2)* · 83 *P3:
llama.cpp quantization sweep* · 84 *Review 12*

**Week 13.** 85 Online softmax · 86 Tiled attention on the CPU · 87 The speed–quality frontier ·
88 Writing up an experiment · 89 Mixture of experts arithmetic · 90 *P3: final report* ·
91 *Review 13 and phase retrospective*

### Phase 4 · GPUs and kernels (Days 92–126)

Why: the GPU is where inference actually runs. With the roofline, caching and tiling ideas
from Phases 1 and 3 you learn the GPU's version of each, write kernels for the operations a
transformer spends its time in, and prove speedups with a profiler.

**Week 14.** 92 From CPU to GPU: SMs, warps and latency hiding · 93 The GPU memory hierarchy
and a GPU roofline · 94 Getting GPU time and the CPU-only fallback · 95 The CUDA programming
model · 96 *Flex 7* · 97 *P4: vector add, SAXPY and effective bandwidth* · 98 *Review 14*

**Week 15.** 99 Coalescing · 100 Shared memory and bank conflicts: transpose · 101 Reductions
and warp shuffles · 102 Softmax as a kernel · 103 Normalization kernels and fusion · 104 *P4:
fused softmax in Triton and CUDA* · 105 *Review 15*

**Week 16.** 106 Naive GPU matmul · 107 Shared-memory tiling · 108 Register tiling and
occupancy · 109 Tensor cores, cuBLAS and CUTLASS · 110 *Flex 8* · 111 *P4: Triton matmul
with autotuning* · 112 *Review 16*

**Week 17.** 113 Nsight Systems: the timeline · 114 Nsight Compute: inside one kernel ·
115 Streams, launch overhead and CUDA Graphs · 116 FlashAttention 1, 2 and 3 · 117 Decode
attention and split-K · 118 *P4: a flash-attention forward kernel in Triton* · 119 *Review 17*

**Week 18.** 120 A quantized GEMV kernel · 121 Testing kernels for correctness · 122 Paged
attention: block tables · 123 Calling your kernel from PyTorch · 124 *Flex 9* · 125 *P4:
end-to-end integration and report* · 126 *Review 18 and phase retrospective*

### Phase 5 · Serving (Days 127–154)

Why: users do not experience kernels; they experience time to first token, streaming speed
and tail latency under load. You build a small engine that has the same moving parts as
production engines, then measure it against two of them.

**Week 19.** 127 The request lifecycle and serving metrics · 128 Load generation done right ·
129 Queueing: Little's law and utilization · 130 Streaming over HTTP · 131 Static, dynamic
and continuous batching · 132 *P5: engine v0 with streaming* · 133 *Review 19 and coding drill;
frontier: multi-LoRA serving*

**Week 20.** 134 A scheduler simulator · 135 Continuous batching in the engine · 136 The
PagedAttention paper · 137 A block allocator · 138 *Flex 10* · 139 *P5: paged KV cache and
preemption* · 140 *Review 20 and design drill; frontier: FP4 and Blackwell*

**Week 21.** 141 Prefix caching · 142 Chunked prefill · 143 Stop conditions and streaming
detokenization · 144 Observability and SLOs · 145 Failure modes, cancellation and backpressure ·
146 *P5: the load-test suite* · 147 *Review 21 and debugging drill; frontier: multi-head latent
attention*

**Week 22.** 148 A tour of vLLM's architecture · 149 Benchmarking vLLM · 150 Benchmarking
llama.cpp server · 151 An apples-to-apples comparison · 152 *Flex 11 and an open-source issue* ·
153 *P5: comparison report and engine design doc* · 154 *Review 22, phase retrospective and
peer review of the design doc*

### Phase 6 · Scale, capstone and the SDE-2 transition (Days 155–180)

Why: SDE-2 work is defined by scope and judgment. You learn how inference scales past one
device and how speculative decoding trades compute for latency, then pick one, own it end to
end with a design doc and a measurement protocol, and finish by rehearsing the interview loop.

**Week 23.** 155 Collective communication and ring all-reduce · 156 Tensor parallelism by
hand · 157 Pipeline, expert and data parallelism; disaggregation · 158 Speculative decoding ·
159 Choosing the capstone and drafting its design doc · 160 *P6: baseline and core
implementation* · 161 *Review 23 and design review; frontier: long context and context
parallelism*

**Week 24.** 162 Capstone correctness tests · 163 Capstone parameter sweep · 164 Capstone
integration into the engine · 165 Capstone under load · 166 *Flex 12 and an open-source pull
request* · 167 *P6: ablations and final experiments* · 168 *Review 24, coding drill and
deployment*

**Week 25.** 169 Capstone write-up · 170 Reviewing design docs (your buddy's capstone pull
request) and writing ADRs · 171 Runbooks, on-call and a measured game day with rollback ·
172 Interview: inference system design 1 · 173 Interview: performance debugging · 174 *P6:
portfolio and demo* · 175 *Review 25; frontier: constrained decoding*

The frontier blocks are 60 minutes inside review days, and the open-source sessions are
45 minutes inside flex days, so the weekly budget stays at about 14 hours.

**Week 26.** 176 Interview: coding under time · 177 Interview: inference system design 2 ·
178 Interview: ownership stories · 179 Full mock loop · 180 Retrospective and the next 90 days

### Optional ramp-up (R1–R10)

One hour each, before Day 1, for anyone missing a prerequisite: R1 terminal and Git for a lab
repo · R2 C in one hour: compile, run, pointers · R3 the C++ you need · R4 build flags,
Makefiles and a debugger · R5 Python for experiments · R6 linear algebra for inference ·
R7 exponentials, logs and softmax · R8 turning numbers into a chart · R9 reading papers and
docs efficiently · R10 inventory your machine.

## The project spine

Six projects, each feeding the next. Specs, milestones mapped to days, stretch goals and
rubrics live in [projects/](projects/).

| Project | What you build | Milestone days | Feeds |
|---|---|---|---|
| P1 · CPU matmul and roofline harness | A C++ benchmark harness: naive, blocked, threaded and register-blocked matmul, plus GEMV, with GFLOP/s, GB/s, perf counters and a roofline chart | 6, 13, 20, 27 | P2's C++ kernels; the measurement protocol for everything |
| P2 · Transformer from scratch with a KV cache | GPT-2 small in PyTorch that matches the reference logits, with a KV cache and batching; then a C++ port that uses P1's kernels, `mmap`ed weights and threads | 41, 48, 55, 62 | P3's experiments; P5's model |
| P3 · Quantization experiments | An inference calculator, INT8/INT4 weight quantization and KV quantization with a perplexity harness, an INT8 GEMV in the C++ engine, a llama.cpp sweep and a speed–quality frontier | 69, 76 and 82, 83, 90 | P4's quantized kernel; P5's capacity math |
| P4 · GPU kernels | Vector add, fused softmax, tiled matmul and a flash-attention forward in Triton and/or CUDA, profiled with Nsight, integrated into the GPT-2 model; CPU fallback path throughout | 97, 104, 111, 118, 125 | P5's attention and paged gather |
| P5 · Mini serving engine | A streaming HTTP server behind a model backend interface (a timing mock and a tiny deterministic model with real logits, then your GPT-2), with continuous batching, a paged KV cache, per-tenant prefix caching, chunked prefill, metrics and a load-test suite, benchmarked against vLLM and llama.cpp; design doc peer-reviewed | 132, 139, 146, 153 | P6's platform |
| P6 · Capstone | Option A: speculative decoding in your engine. Option B: tensor-parallel or disaggregated inference. Option C: an AWS Neuron NKI kernel. A simulation path and a real-model path, graded separately. Each with a design doc, measurement protocol, peer-reviewed pull request, measured game day, write-up, and one open-source contribution | 159–174 | Your portfolio and interviews |

The Day 34 lab (a thread pool with a bounded queue and latency histogram) is a small
stand-alone build that becomes the skeleton of P5's request queue.

## Milestones and the SDE-2 ladder

| Checkpoint | Day | Evidence you produce | SDE-2 dimension it exercises |
|---|---|---|---|
| Measurement protocol written | 25 | `PROTOCOL.md` in P1 | Measurement rigor |
| P1 report | 27 | roofline chart, % of peak, explanation of the gap | Measurement rigor, communication |
| Reference-matching model | 48 | logits match to a stated tolerance | Debugging, correctness |
| C++ port | 62 | tokens/s, profile, explanation | Technical depth, ownership |
| Quantization report | 90 | speed–quality frontier with a recommendation | Ambiguity, trade-off judgment |
| Kernel report | 125 | Nsight evidence, end-to-end speedup | Depth, debugging |
| Engine design doc | 153 | design doc plus comparison against vLLM and llama.cpp | Design, ownership, operational excellence |
| Capstone design doc | 159, reviewed 161 | goals, non-goals, alternatives, measurement plan | Scope, design |
| Peer review of the engine design doc | 154 | written review given and received, with responses | Design, mentoring |
| Open-source contribution | 152, 166 | a pull request, or a reproduction, bisect or benchmark posted on an issue | Ownership, rigor, mentoring |
| Peer review of the capstone pull request | 170 | review given and received, every comment answered | Design, mentoring |
| Runbook and game day | 171 | runbook, before/during/after table, stop threshold, rollback and recovery, postmortem | Operational excellence |
| Capstone write-up | 169, 174 | public-quality write-up and demo | Ownership, communication, mentoring |
| Mock loop | 179 | scored rubric, gap list | Interview readiness |

[SDE2-LEVEL.md](SDE2-LEVEL.md) explains each dimension and what "good" looks like.

## Optional AWS Neuron track

[tracks/neuron-nki.md](tracks/neuron-nki.md) is a six-session side track for learners with
access to AWS Trainium or Inferentia (or who want to use the NKI CPU simulator). It can replace
the Option A or B capstone (Option C) or follow the course.

## Primary reading

The course cites primary sources (papers, official docs) on every day. One book is used as
the course's overview text: *Inference Engineering* by Philip Kiely (Baseten Books, 2026),
which is free to read online. Days point to its chapters and sections; the course never
reproduces its text. [RESOURCES.md](RESOURCES.md) compares the main books, courses and docs.
