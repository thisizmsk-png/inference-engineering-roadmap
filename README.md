# Inference engineering in 180 days

A free, project-driven, day-by-day course that takes a software engineer who is strong at
application and backend work but new to systems and GPUs, and in six months of part-time study
builds the skills and the portfolio that SDE-2 inference engineering roles look for. It is
preparation for production experience, not proof of it: you will have built, measured and
operated your own systems, and you should describe them that way.

It is a path, not a reading list. Every one of the 180 days tells you what to do, in order,
with minutes per step, what you will have at the end of it, one exercise, and a few
self-check questions. Six projects grow underneath the days, from a CPU matrix-multiply
benchmark to a serving engine with continuous batching and a paged KV cache, and end in a
capstone you can show in an interview.

<!-- start-here:start -->

**Start here.** Open [Day R1 · Terminal and Git for a lab repository](days/00-ramp-up/R01.md) and follow its steps in order. Every day ends with a *Next* link, so you never have to choose what to study.

1. [Day R1 · Terminal and Git for a lab repository](days/00-ramp-up/R01.md) (60 min)
2. [Day R2 · C in one hour: compile, run, pointers](days/00-ramp-up/R02.md) (60 min)
3. [Day R3 · The C++ you need for this course](days/00-ramp-up/R03.md) (60 min)
4. Keep following *Next*. The whole plan is in the [course map](COURSE-MAP.md).

To track progress, streaks and reviews offline, open [site/index.html](site/index.html) in a browser. Nothing leaves your machine.

<!-- start-here:end -->

## Who it is for

- You are around SDE-1: you ship services and APIs, write tests, review code.
- You have not worked much with C++, CPU internals, CUDA, PyTorch internals or model serving.
- You want to make models run faster and cheaper in production, and to operate with the
  scope, rigor and ownership expected at SDE-2.

Prerequisites and learning outcomes are in [OUTLINE.md](OUTLINE.md). If you are missing a
prerequisite, start with the ten optional one-hour ramp-up days (R1–R10).

## How to use it

1. Read [OUTLINE.md](OUTLINE.md) (20 minutes) and [SDE2-LEVEL.md](SDE2-LEVEL.md) (10 minutes).
2. Create your own lab repository, `ie-lab/`, with a `notes/` folder. Every day produces a
   short note and usually some code or a number.
3. Start at Day 1 on a Monday. Open the day, do the steps in order, do the exercise, answer
   the self-check from memory, then open the answers.
4. On Saturdays work on the project milestone; on Sundays do the weekly review.
5. When a day goes badly, do its *minimum viable day* instead and move on. Use the flex day
   (every second Friday) to catch up.
6. Keep the [habit tracker](HABIT-TRACKER.md)'s rules (never miss twice, Sunday review), and use
   [NOTATION.md](NOTATION.md) for the symbols and units in the math days.
7. Arrange a reviewer now. Two gates need another person: someone reviews your P5 design doc
   (Day 154) and your capstone pull request in `ie-lab` (Day 170), and you review theirs. A study
   buddy ([FORKING.md, peer reviews](FORKING.md#peer-reviews-days-154-and-170)), a colleague or a mentor all work; ask in the first
   month, not the week before. Without one you can finish those days with **provisional (solo)**
   status, which becomes **peer-verified** once someone reviews the work, even months later.

Each day lives in its own file under [days/](days/), grouped by phase. Projects are in
[projects/](projects/), starter code and worked solutions in [exercises/](exercises/), and
the book, course and documentation comparison in [RESOURCES.md](RESOURCES.md).

## Time budget

| When | Time |
|---|---|
| Monday to Friday | 90 minutes |
| Saturday (project day) | 3.5 hours |
| Sunday (review day) | 3 hours |
| **Per week** | **about 14 hours** |

Every day states its planned minutes, and every step inside it has its own minutes. Every
second Friday is a flex day for catching up. The whole course is about 360 hours.

## Hardware and cost

You can do Phases 1–3 (Days 1–91) on any laptop. Linux is preferred for the profiling days
because `perf` is Linux-only; macOS users get a documented fallback on those days. Windows
users should use WSL2.

From Phase 4 you benefit from an NVIDIA GPU. You do not need to own one:

| Option | What it is good for | Rough cost (checked 2026-12-18) |
|---|---|---|
| Google Colab | First CUDA and Triton steps in a notebook; GPU type and limits vary | Free tier or a paid plan |
| Hourly GPU clouds (for example RunPod, Lambda, Modal) | Nsight profiling, vLLM, longer runs | L4 class about $0.70/h, RTX 4090 about $0.90/h, A100 about $2.10/h, H100 about $2.90–$4.40/h on RunPod's public list |
| Your own GPU | Everything | Hardware you already have |

A realistic total is 25–40 GPU hours, so about **$20–$80** if you choose small GPUs for
most of it and an H100 only for a few hours. Stop instances when you are not using them.
**What a GPU is needed for, honestly.** Without one you can finish every day and every project
checklist through its CPU-only path: each Phase 4 day that runs on a GPU gives a labelled CPU
alternative for its exercise, Done-when items and minimum, and the GPU-sized questions in
Phases 5 and 6 are estimates or design drills. Some results change kind, and a few GPU numbers
(for example cuBLAS TFLOP/s and the autotuner's choice on Day 111) are recorded as not measured:

| Needs a GPU to be *measured* | CPU-only path instead | Label in your results |
|---|---|---|
| CUDA kernels running, achieved bandwidth and FLOP/s, Nsight captures (Phase 4) | Triton's interpreter for correctness, the tested CPU attention and GPU traffic models in the [P4 solutions](exercises/solutions/p4/), and PyTorch's profiler on CPU for timelines | measured (CPU) or estimated; GPU-only numbers not measured |
| GPU kernels speeding up GPT-2 decode (Day 125) | Your kernels' correctness inside GPT-2 on CPU, and the expected speed-up from the traffic model | measured (CPU) and estimated |
| vLLM on a GPU (Days 149–153) | vLLM's CPU backend, or llama.cpp's server, which runs well on a CPU | measured (CPU backend), or not measured |
| Real-model speculative or parallel speed-ups (Phase 6) | The capstone's simulation path, graded separately | simulation |

The projects' acceptance checklists say what each path must show ([P4](projects/P4-gpu-kernels.md#cpu-only-path),
[P5](projects/P5-serving-engine.md#cpu-only-path), [P6](projects/P6-capstone.md)). Never present an
estimated or simulated number as a measurement, and never turn a CPU number into a GPU capacity
claim.

The optional AWS Neuron track needs access to Trainium or Inferentia instances, or the NKI
CPU simulator for a no-cost subset. See [tracks/neuron-nki.md](tracks/neuron-nki.md).

Price sources: [RunPod pricing](https://www.runpod.io/pricing), accessed 2026-12-18;
[Lambda instances](https://lambda.ai/service/gpu-cloud), accessed 2026-12-18;
[Modal pricing](https://modal.com/pricing), accessed 2026-12-18. Prices change often.

## Software you will install yourself

The course tells you when you need each tool. In order: a C/C++ compiler (GCC or Clang),
Make, Python 3.10 or newer, `perf` (Linux), PyTorch, the Hugging Face `transformers` and
`safetensors` packages, llama.cpp, and on GPU days the CUDA toolkit, Triton, Nsight Systems,
Nsight Compute and vLLM. Install from each project's official instructions.

## What the code in this repository has been tested on

Solutions marked *tested* in [exercises/solutions/](exercises/solutions/) were compiled and
run during authoring with Apple Clang and Python 3.9 (standard library only) on an ARM64
laptop. PyTorch, CUDA and Triton solutions were written against the official documentation
but could not be executed in the authoring environment. The PyTorch, transformers and
Triton-interpreter ones are marked *untested locally; CI-verified once pushed*: a CPU workflow
([.github/workflows/solutions.yml](.github/workflows/solutions.yml)) runs them, with every other
solution, on each push. The CUDA kernels stay *untested* until someone runs them on a GPU, which
is exactly the kind of thing the course teaches you to verify.

## License

Prose is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (accessed
2026-12-18); code is licensed under the MIT License. See [LICENSE](LICENSE).

## Contributing

Corrections and better sources are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).
