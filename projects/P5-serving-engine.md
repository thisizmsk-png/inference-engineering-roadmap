---
id: P5
title: A streaming LLM serving engine
phase: 5
weeks: [19, 22]
---

# P5 · A streaming LLM serving engine

You build the part of an inference stack between the network and the model: an HTTP server that
streams tokens, a scheduler that does continuous batching, a paged KV-cache manager with
preemption and prefix caching, chunked prefill, cancellation, backpressure and metrics. Then you
load-test it properly and compare it with vLLM and llama.cpp's server on the same workload. The
Day 34 thread-pool lab was milestone 0: the queue, the workers and the latency measurement.

The model sits behind a small backend interface: `logits(context)` returns one score per
vocabulary entry and `next_token(context)` picks the greedy token, where `context` is read back
through the block table. Milestone 1 ships two backends: a timing mock whose step time follows the
Phase 3 cost model, and a tiny deterministic model with real logits over the whole context (the
reference's `TinyLM`), so a wrong KV block changes the output and every engine test means
something on a laptop. Your GPT-2 (PyTorch on CPU or GPU) is a third backend behind the same two
methods. Scheduling, memory and HTTP behaviour are the same for all of them.

## Spec

- `p5-engine/backend.py`: the backend interface with the timing mock and the tiny deterministic
  logits model; Phase 6 reuses it for speculative decoding.
- `p5-engine/engine.py` (or another language): `POST /generate` with SSE streaming, `GET /metrics`,
  `GET /health`; continuous batching; a block manager with reference counts, prefix caching keyed
  per tenant, and preemption by recompute; a prefill token budget per iteration; stop conditions; cancellation on
  disconnect; a bounded queue that returns 429 when full.
- `p5-engine/loadgen.py`: open-loop (Poisson) and closed-loop load, TTFT, TPOT and end-to-end
  percentiles, throughput and goodput against an SLO.
- `p5-engine/sim/`: the scheduler simulator (Day 134) and queueing checks (Day 129).
- `tests/`: unit tests for the block manager, and end-to-end tests for streaming, batch
  invariance, stop conditions, cancellation, preemption and backpressure.
- `results/` and `REPORT.md`: load curves, the comparison with vLLM and llama.cpp, and
  `DESIGN.md`, a design document for the engine.

Reference solutions: [exercises/solutions/p5/](../exercises/solutions/p5/), all standard-library
Python and tested (`python3 loadgen.py --selftest` starts the reference engine and checks it).

## Milestone 1

**Day 132 · Engine v0 with streaming.** One request at a time (or static batches) over HTTP with
SSE, the backend interface with the timing mock and the tiny deterministic logits model behind it
(your GPT-2 as a third backend when it is ready), a load generator, and TTFT and TPOT measured from
the client.

## Milestone 2

**Day 139 · Paged KV cache and preemption.** Continuous batching (Day 135) on top of a block
manager (Day 137): sequences admitted only when blocks are free, preempted and recomputed when
memory runs out, with outputs identical to an unpressured run.

## Milestone 3

**Day 146 · The load-test suite.** Prefix caching, chunked prefill, stop conditions, metrics,
cancellation and backpressure, each covered by an automated test, plus load curves (latency
percentiles against arrival rate) and the knee of the curve.

## Milestone 4

**Day 153 · Comparison report and design doc.** Your engine, vLLM and llama.cpp's server on the
same workload and SLO, with a written explanation of every large difference, and `DESIGN.md`.

## Stretch goals

- Replace the mock with your GPT-2 doing true batched decode over a paged cache (gathering K and
  V through block tables, or your Day 122 kernel on a GPU).
- Add priority classes (interactive versus batch) and show the interactive SLO holding under a
  batch flood.
- Add speculative decoding behind the same interface after Phase 6.
- Run two engine replicas behind a router that routes by prefix hash, and measure the cache hit
  rate against round-robin.

## Rubric

| Area | 1 · Not yet | 2 · Developing | 3 · Solid | 4 · Excellent |
|---|---|---|---|---|
| Correctness | Streams tokens | Works for one client | Batch invariance, preemption and cancellation tested | Tests cover races (cancel during prefill, preempt during append) |
| Understanding | Copied structure | Can explain the scheduler loop | Can explain every metric and the shape of the load curve | Predicts the knee from the cost model before measuring |
| Performance | Unmeasured | Single-client latency | Open-loop curves with percentiles and goodput | Bottleneck explained with the simulator and the cost model |
| Engineering | One script | Some structure | Tested modules, metrics, config flags | Engine and load tests run with one command in CI style |
| Communication | No report | Numbers without context | Comparison with vLLM and llama.cpp explained | Design doc a reviewer could approve or challenge |

## Acceptance criteria

- [ ] The engine runs with at least two backends behind one interface, one of them a deterministic model with logits over the whole context, and every end-to-end test passes with both.
- [ ] `POST /generate` streams tokens over SSE, and identical prompts give identical tokens whether alone or in a batch of 16: exactly with the mock or tiny deterministic backend; with a real batched model, logits within a stated tolerance and greedy tokens equal except at documented near-ties, because the reduction order changes with batch shape ([Thinking Machines, "Defeating Nondeterminism in LLM Inference"](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), accessed 2026-12-18).
- [ ] Under KV-memory pressure the engine preempts and recomputes, and outputs are unchanged.
- [ ] A shared prompt prefix is served from the prefix cache (visible in `/metrics`), and chunked prefill bounds the decode stall caused by a long prompt.
- [ ] A test shows that two tenants sending the same prompt never share prefix-cache blocks, including blocks filled by generated tokens, while one tenant's repeat still hits.
- [ ] A disconnected client's request is cancelled and its blocks freed; a full queue returns 429.
- [ ] `results/` has open-loop latency percentiles against arrival rate for your engine, vLLM and llama.cpp's server, with the SLO and goodput, and every row carries its [result label](../NOTATION.md#result-labels): `measured (GPU)`, `measured (CPU)`, `measured (CPU backend)` or `not measured` with the reason, and for your engine on the mock or tiny model `measured (CPU) scheduler + HTTP; simulation model time`.
- [ ] `DESIGN.md` covers goals, non-goals, architecture, scheduling and memory policy, failure modes, metrics and alternatives considered.
- [ ] Someone else reviewed `DESIGN.md` (your study buddy on Day 154), its "Review" section lists their comments with your response to each and starts with `Review status: peer-verified`, and you reviewed theirs in return. Day 154's solo fallback records `provisional (solo)` instead, which completes the day but not this criterion until a person reviews the doc.

## CPU-only path

Every P5 requirement except a GPU number can be met on a laptop, and none of it is graded lower:

- Your engine with the timing mock or the tiny model has two parts: its scheduling, memory and
  HTTP behaviour is **measured (CPU)** and the model's step time is **simulation**, so its curves
  are labelled `measured (CPU) scheduler + HTTP; simulation model time`
  ([result labels](../NOTATION.md#result-labels)).
- llama.cpp's server runs on a CPU, so that comparison is **measured (CPU)** with a small model.
- vLLM runs on its CPU backend ([Day 149](../days/05-serving/day-149.md)) and is labelled
  **measured (CPU backend)**. If it will not run on your machine, record it as **not measured**
  and compare your engine with llama.cpp only.
- Never turn a CPU number into a GPU capacity claim; the report keeps the two kinds of evidence in
  separate tables.
