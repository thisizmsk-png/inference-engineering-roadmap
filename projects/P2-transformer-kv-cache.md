---
id: P2
title: Transformer from scratch with a KV cache
phase: 2
weeks: [6, 9]
---

# P2 · Transformer from scratch with a KV cache

You build GPT-2 small twice. First in PyTorch from raw tensors, matching the Hugging Face
reference to a stated tolerance, then with a KV cache and batched generation. Then in C++,
loading memory-mapped weights from your own binary format, reusing your P1 kernels and the
Day 34 thread pool, and explaining its speed against the memory-bandwidth ceiling. When you
finish, nothing between a prompt and a generated token is a black box, and you own a small
engine that later projects quantize (P3), accelerate (P4) and serve (P5).

## Spec

- `p2-transformer/gpt2.py`: `GPT2.forward(idx, cache=None, pos0=0, mask=None, positions=None)`
  built from tensors (no `nn.Module` from `transformers`), `generate()` with and without a KV
  cache, and `generate_batch()` with left padding.
- `p2-transformer/export_gpt2.py`: writes weights in a documented binary format with a
  header (magic, version, configuration) and linear weights as `[out, in]`.
- `p2-transformer/cpp/gpt2.cpp`: `mmap` loading with validation, a forward pass with a KV cache,
  a `selftest` mode against an independent full recompute, a `generate` mode reporting
  prefill time and ms per token, and a persistent thread pool.
- `tests/`: attention, model and cache tests runnable with one command.
- `results/`: prefill/decode curves, batch throughput, C++ scaling, profiles; `REPORT.md`.

Reference solutions: [exercises/solutions/p2/](../exercises/solutions/p2/). The C++ engine and
its random-weights generator are tested; the PyTorch files are untested drafts that you verify.

## Milestone 1

**Day 41 · Attention from scratch.** Causal scaled dot-product attention matching
`F.scaled_dot_product_attention`, with timings across sequence lengths. Day 42 adds tests.

## Milestone 2

**Day 48 · A reference-matching GPT-2.** Full forward pass with real weights; maximum absolute
logit difference against `transformers` below 1e-3 in float32 and identical argmax; greedy
generation. Day 49 adds tests.

## Milestone 3

**Day 55 · KV cache and batching.** Cached generation identical to uncached (Day 51), prefill and
decode measured separately (Day 52), and left-padded batched generation identical to
one-by-one, with a throughput-versus-batch chart.

## Milestone 4

**Day 62 · The C++ engine.** Export (Day 59), loader and building blocks (Day 60), validated
forward pass (Day 61), then thread scaling, pool versus spawn, a profile and the fraction of the
bandwidth ceiling reached.

## Stretch goals

- Add RMSNorm, RoPE and grouped-query attention to the C++ engine and run a small Llama-family
  model exported in the same style.
- Store weights in float16 or bfloat16 in the file and convert to float32 on the fly in the dot
  product; measure the change in ms per token.
- Implement batched decode in C++ (several sequences per step), and compare its throughput curve
  with PyTorch's from Day 55.
- Stream tokens as text from C++ by porting GPT-2's byte-level BPE decoder.

## Rubric

| Area | 1 · Not yet | 2 · Developing | 3 · Solid | 4 · Excellent |
|---|---|---|---|---|
| Correctness | Output looks plausible | Logits close but untested | All three equivalence checks pass with stated tolerances | Tests cover edge cases (1 token, near the context limit, padding) |
| Understanding | Copied structure | Can explain most shapes | Can explain every tensor, shape and FLOP | Can predict the effect of a change before running it |
| Performance | Unmeasured | Tokens per second only | Prefill and decode measured; C++ fraction of ceiling explained | Profile-driven improvement with before/after evidence |
| Engineering | One script | Some structure | Clean modules, tests, documented file format | Reproducible with one command from a clean checkout |
| Communication | No report | Numbers without context | Report with charts and conclusions | Explainer a newcomer can learn from |

## Acceptance criteria

- [ ] `python gpt2.py check` (or your equivalent) checks three prompts: maximum absolute logit difference below 1e-3, identical argmax at every position and identical 20-token greedy output versus the reference library; it exits nonzero if any case fails, and so do `cache` and `batch`.
- [ ] Cached and uncached greedy generation produce identical tokens for three prompts.
- [ ] Batched generation of three prompts of different lengths equals one-by-one generation.
- [ ] `./gpt2 selftest gpt2.bin` passes, and C++ greedy tokens equal PyTorch's for the same prompt.
- [ ] `results/` has prefill and decode curves, batch throughput, and C++ ms per token at 1 to all threads with the bandwidth ceiling marked.
- [ ] `REPORT.md` states tokens per second for PyTorch and C++, the fraction of the ceiling reached, and the top three profile entries.
