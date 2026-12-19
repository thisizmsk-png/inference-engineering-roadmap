---
phase: 6
title: Scale, capstone and the SDE-2 transition
weeks: [23, 26]
---

# Phase 6 · Scale, capstone and the SDE-2 transition

SDE-2 work is defined by scope and judgment, so the last phase asks for both. Week 23 covers
how inference scales past one device (collectives and ring all-reduce, tensor parallelism by
hand, pipeline, expert and data parallelism, prefill/decode disaggregation) and how speculative
decoding trades spare compute for lower latency; then you choose a capstone and write its design
doc. Week 24 makes the capstone correct, sweeps its main parameter, integrates it into your P5
engine, measures it under load and runs ablations. Week 25 turns it into a write-up, a demo and a
portfolio piece, and covers design reviews, ADRs, runbooks and postmortems, plus the first
interview rehearsals. Week 26 is interview practice (coding, system design, ownership stories and
a mock loop) and a retrospective with a plan for the next 90 days. Every capstone option can be
done on a laptop.
Project: [P6 · Capstone](../../projects/P6-capstone.md). Optional side track:
[AWS Neuron NKI](../../tracks/neuron-nki.md).

<!-- phase-days:start -->

**Week 23**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 155](day-155.md) | Collective communication and ring all-reduce | 90 min |  |
| [Day 156](day-156.md) | Tensor parallelism by hand | 90 min |  |
| [Day 157](day-157.md) | Pipeline, expert and data parallelism; disaggregation | 90 min |  |
| [Day 158](day-158.md) | Speculative decoding | 90 min |  |
| [Day 159](day-159.md) | Choosing the capstone and drafting its design doc | 90 min | [P6](../../projects/P6-capstone.md) |
| [Day 160](day-160.md) | P6 milestone 1: baseline and core implementation | 210 min | [P6](../../projects/P6-capstone.md) |
| [Day 161](day-161.md) | Review 23 and a design review | 180 min | [P6](../../projects/P6-capstone.md) |

**Week 24**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 162](day-162.md) | Capstone correctness tests | 90 min | [P6](../../projects/P6-capstone.md) |
| [Day 163](day-163.md) | Capstone parameter sweep | 90 min | [P6](../../projects/P6-capstone.md) |
| [Day 164](day-164.md) | Capstone integration into the engine | 90 min | [P6](../../projects/P6-capstone.md) |
| [Day 165](day-165.md) | Capstone under load | 90 min | [P6](../../projects/P6-capstone.md) |
| [Day 166](day-166.md) | Flex day 12 and an open-source pull request | 90 min |  |
| [Day 167](day-167.md) | P6 milestone 2: ablations and final experiments | 210 min | [P6](../../projects/P6-capstone.md) |
| [Day 168](day-168.md) | Review 24 and a coding drill | 180 min | [P6](../../projects/P6-capstone.md) |

**Week 25**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 169](day-169.md) | Capstone write-up | 90 min | [P6](../../projects/P6-capstone.md) |
| [Day 170](day-170.md) | Reviewing design docs and writing ADRs | 90 min |  |
| [Day 171](day-171.md) | Runbooks, on-call and postmortems | 90 min |  |
| [Day 172](day-172.md) | Interview: inference system design 1 | 90 min |  |
| [Day 173](day-173.md) | Interview: performance debugging | 90 min |  |
| [Day 174](day-174.md) | P6 milestone 3: portfolio and demo | 210 min | [P6](../../projects/P6-capstone.md) |
| [Day 175](day-175.md) | Review 25: the whole course | 180 min |  |

**Week 26**

| Day | Title | Time | Project |
|---|---|--:|---|
| [Day 176](day-176.md) | Interview: coding under time | 90 min |  |
| [Day 177](day-177.md) | Interview: inference system design 2 | 90 min |  |
| [Day 178](day-178.md) | Interview: ownership stories | 90 min |  |
| [Day 179](day-179.md) | A full mock interview loop | 90 min |  |
| [Day 180](day-180.md) | Retrospective and the next 90 days | 90 min |  |

<!-- phase-days:end -->
