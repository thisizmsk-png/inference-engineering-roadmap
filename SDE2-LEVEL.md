# What SDE-2 level means in this course

Titles differ between companies, so this page defines the bar the course aims at in plain
terms. "SDE-2" here means a mid-level engineer who can be handed a problem, not a task, and
be trusted to deliver it without close supervision. The course does not teach you to look
senior; it gives you repeated, evidence-producing practice in the behaviours below.

## The eight dimensions

### 1. Scope

| SDE-1 | SDE-2 |
|---|---|
| Delivers well-defined tasks inside one component | Delivers a feature or subsystem that spans components, and splits it into tasks for themselves and others |

In this course: P5 (an engine with a scheduler, allocator, server and benchmark suite) and the
P6 capstone are deliberately multi-component.

### 2. Ambiguity

| SDE-1 | SDE-2 |
|---|---|
| Needs the problem framed; asks what to build | Frames the problem: states goals, non-goals, constraints and the decision to be made, then picks an approach with evidence |

In this course: P3 asks "which quantization should we ship?" without a single right answer;
P6 asks you to choose a capstone and defend the choice.

### 3. Ownership

| SDE-1 | SDE-2 |
|---|---|
| Finishes the code | Owns the outcome: correctness, performance, documentation, rollout and follow-up |

In this course: every project ends with acceptance criteria, a rubric and a report you write
for someone else, and the capstone includes a demo and a runbook.

### 4. Design documents

| SDE-1 | SDE-2 |
|---|---|
| Contributes sections to others' designs | Writes the design doc: context, goals and non-goals, options with trade-offs, the decision, a measurement plan, risks and a rollout plan; runs the review and resolves comments |

In this course: the P5 engine design doc (Day 153), the capstone design doc (Days 159 and 161)
and design-review practice (Day 170).

### 5. Measurement rigor

| SDE-1 | SDE-2 |
|---|---|
| Reports a number from one run | Defines the metric and the workload, controls the environment, reports distributions (p50, p90, p99) with repetition counts and variance, states threats to validity, and compares against a baseline and a theoretical bound |

In this course: the measurement protocol (Day 25) is reused by every later project; every
result is compared with a roofline or a calculator prediction.

### 6. Debugging

| SDE-1 | SDE-2 |
|---|---|
| Debugs with print statements until it works | Forms hypotheses, bisects, builds a minimal reproduction, uses profilers and counters, and explains the root cause in writing |

In this course: matching reference logits (Day 48), validating the C++ port (Day 61), kernel
correctness harnesses (Day 121), and the performance-debugging drills (Days 147 and 173).

### 7. Operational excellence

| SDE-1 | SDE-2 |
|---|---|
| Ships code; operations are someone else's job | Builds in metrics, logs and traces; defines SLOs; writes runbooks; plans for failure (overload, out-of-memory, cancellation); writes blameless postmortems |

In this course: observability and SLOs (Day 144), failure modes and backpressure (Day 145),
runbooks and postmortems (Day 171).

### 8. Mentoring and communication

| SDE-1 | SDE-2 |
|---|---|
| Learns from others | Raises others: explains clearly, writes docs others learn from, reviews code constructively |

In this course: every phase retrospective asks you to write a short explainer for an engineer
one phase behind you; the capstone write-up is written for a public audience; you and a study
buddy review each other's P5 design doc (Day 154) and P6 capstone pull request (Day 170), both in
your `ie-lab` repositories, so arrange that reviewer before you start (see the README); and you
make one scoped contribution to an open-source inference engine (Days 152 and 166), where
maintainers you do not know review your work.

## How the milestones map to the dimensions

| Milestone | Day | Scope | Ambiguity | Ownership | Design | Rigor | Debugging | Ops | Mentoring |
|---|---|---|---|---|---|---|---|---|---|
| P1 report and protocol | 25, 27 | | | x | | x | | | x |
| P2 reference match and C++ port | 48, 62 | | | x | | x | x | | |
| P3 quantization recommendation | 90 | | x | x | | x | | | x |
| P4 kernel report | 125 | | | x | | x | x | | |
| P5 engine, comparison and design doc | 153 | x | x | x | x | x | x | x | |
| P6 capstone design doc and review | 159, 161 | x | x | x | x | | | | x |
| Peer review of P5 design doc | 154 | | | | x | | | | x |
| Open-source contribution (issue reproduction, benchmark or fix) | 152, 166 | x | x | x | | x | x | | x |
| Peer review of P6 pull request | 170 | | | | x | | | | x |
| Runbook and postmortem | 171 | | | x | | | x | x | |
| Capstone write-up and demo | 169, 174 | x | | x | | x | | | x |
| Mock interview loop | 179 | x | x | | x | x | x | | |

## Self-assessment

At Days 28, 63, 91, 126, 154 and 180, rate yourself 1–4 on each dimension, with one piece of
evidence for each rating (a link to a file in your lab repository):

1. Not yet: I have not done this.
2. With help: I did it, but someone else framed it or I needed a lot of guidance.
3. Independently: I did it on my own and the result held up.
4. Teaching: I could explain or review this for someone else.

SDE-2 level, for the purposes of this course, is a 3 on every dimension with evidence, and a
4 on at least two. Keep the ratings in `ie-lab/notes/sde2-self-assessment.md` and compare
them across the six checkpoints.

A rating counts only with evidence of the right kind. Label each piece of evidence with the
[result labels](NOTATION.md#result-labels), mainly **simulation** (a mock or tiny model, a
simulator, a cost model), **measured (CPU)** (real code or real weights timed on a CPU) and
**measured (GPU)**, and do not let one stand in for another. Four dimensions need more than a self-rating at Day 180:

- **Operational excellence 3 or above** needs the Day 171 game day: a before, during and after
  table of TTFT p99, error rate and free KV blocks, a canary stop threshold written down before
  the rollout, the rollback, and recovery to within the baseline's spread.
- **Ownership 3 or above** needs a reviewer, a study partner or you a week later from a fresh
  clone, to have replayed that game day from your runbook alone and recorded the outcome.
- **Design 3 or above** needs the capstone's tenant-isolation test if your engine shares a
  prefix cache, because a shared cache is a security boundary as well as a speed-up.
- **Mentoring and communication 3 or above** needs written reviews given and received: your
  review of a peer's design doc or pull request, their review of yours with your responses, and
  the link to your open-source pull request or issue comment, whatever its outcome. Reviews
  marked **provisional (solo)** ([FORKING.md, peer reviews](FORKING.md#peer-reviews-days-154-and-170)) do not count here until a
  person has reviewed your work and the status reads peer-verified.

Passing this gate means you practised these behaviours on your own systems. It is preparation
for production experience, not proof of it: an interviewer will still ask what you shipped,
to whom, and what happened when it broke.

## What this page is not

It is not any company's official leveling guide. It condenses common expectations for
mid-level engineers into checkable behaviours. If your employer publishes a leveling guide,
map these dimensions onto it and use its words in your promotion or interview material.
