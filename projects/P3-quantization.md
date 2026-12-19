---
id: P3
title: Inference arithmetic and a quantization study
phase: 3
weeks: [10, 13]
---

# P3 · Inference arithmetic and a quantization study

You build a calculator that predicts memory, KV capacity and decode and prefill lower bounds for
any decoder-only model on any GPU. Then you quantize: INT8 weights inside your own C++ engine,
a perplexity and KL harness for your PyTorch GPT-2, and a reproducible sweep of llama.cpp's
production formats on a real model. The phase ends with a report that predicts, measures and
evaluates, so that you can answer "which format, on which hardware, at what quality cost?" with
numbers instead of folklore.

## Spec

- `p3-quant/calc.py`: model and hardware tables, weight and KV dtypes, batch, prompt and
  context; prints parameters, weight bytes, KV bytes per token, decode and prefill lower bounds,
  the critical batch, sequences that fit, and warnings when weights or the KV cache do not fit.
  Handles mixture-of-experts models (expected experts touched at batch B).
- `p3-quant/quant.py` (or several small files): format decoding, symmetric and asymmetric
  quantization at per-tensor, per-channel and per-group granularity, int4 packing, FP8
  simulation, and the outlier and activation-aware scaling experiments.
- `p3-quant/ppl.py`: sliding-window perplexity, KL divergence and top-1 agreement against the
  original model, with fake-quantized weights (int8, int4 grouped, FP8) and KV cache. KL and
  top-1 compare the same positions under both models with ignored positions masked out, and
  are tested on a small hand-computed fixture. Embeddings are left in full precision; a tied
  output head (GPT-2) is detected by shared storage, not by module name, and a check confirms
  the input table did not change. State that tokens in the first window see less context than
  `max_len - stride`.
- Your P2 C++ engine with an INT8 weight path (per-row scales) and a GEMV benchmark.
- `p3-quant/sweep.sh`: llama.cpp quantize, bench, perplexity and KL for one model.
- `report/p3-quantization.md` with `results/` (tables, frontier chart) and reproduction steps.

Reference solutions: [exercises/solutions/p3/](../exercises/solutions/p3/). The calculator,
`quant.py`, `online_softmax.py` and `int8_gemv.cpp` are tested; `ppl.py` needs PyTorch and is
an untested draft that you verify. The llama.cpp commands were checked against the tools' help
output (build 11960) but the sweep was not run by the authors.

## Milestone 1

**Day 69 · The inference calculator.** Parameters, FLOPs, bytes, KV capacity and lower bounds
for GPT-2, Llama-3-8B, Llama-3-70B and Mixtral 8×7B on the H100, A100, L4 and your own machine,
checked against hand calculations (Days 64–67) and your Phase 2 measurements. Day 70 adds five
solved sizing problems.

## Milestone 2

**Days 76 and 82 · INT8 GEMV in your C++ engine.** Day 76: a weight-only INT8 GEMV with per-row
scales, benchmarked against FP32 across thread counts, then INT8 weights in the MLP layers of your
engine with ms per token and greedy agreement with FP32. Day 82 (a protected slot on the flex
day): the remaining linear layers (the attention projections and the output head), then ms per
token and greedy agreement for the fully INT8 engine.

## Milestone 3

**Day 83 · A llama.cpp quantization sweep.** F16, Q8_0, Q5_K_M, Q4_K_M and Q4_0 of one model:
file size, pp512 and tg128 speed, perplexity and KL divergence to F16, with predicted tg128 from
your calculator beside the measurement.

## Milestone 4

**Day 90 · The quantization report.** Predictions, kernel and engine results, the sweep, the
speed-quality frontier (Day 87), the evaluation protocol (Day 81), MoE arithmetic (Day 89), a
decision guide (Day 84), threats to validity and reproduction steps.

## Stretch goals

- Implement GPTQ for one GPT-2 layer (column-by-column rounding with error feedback using the
  calibration Hessian) and compare its output error with round-to-nearest and your AWQ toy.
- Add an int8 × int8 dot product with int32 accumulation (quantize activations per token) to the
  C++ GEMV, and compare with the weight-only version across thread counts.
- Add int4 weights with group-128 scales to the C++ engine, packing two weights per byte, and
  measure ms per token against INT8.
- Run the llama.cpp sweep on a second machine or a rented GPU and compare the frontiers.

## Rubric

| Area | 1 · Not yet | 2 · Developing | 3 · Solid | 4 · Excellent |
|---|---|---|---|---|
| Correctness | Numbers unverified | Some hand checks | Calculator, quantizers and tiled attention all tested against independent references | Tests cover edge cases (odd lengths, zero, saturation, non-dividing block sizes) |
| Understanding | Uses formats by name | Can explain scales and groups | Can predict speed and capacity effects of a format before measuring | Can explain every gap between prediction and measurement |
| Performance | Unmeasured | One timing per format | Thread sweep and llama.cpp sweep with spread reported | Bottleneck explained with profiles or counters |
| Evaluation | No quality check | Perplexity only | Perplexity, KL and agreement under identical settings | Uncertainty estimated and threats to validity addressed |
| Communication | No report | Tables without conclusions | Report with frontier and decision guide | A reader can reproduce one experiment from the report alone |

## Acceptance criteria

- [ ] `calc.py` matches hand calculations for Llama-3-8B (8.03 B parameters, 128 KiB KV per token in bf16, about 4.6 ms bf16 decode bound on an H100 at 2048 context, counting the input embedding as a one-row lookup) and warns when weights or the requested KV cache do not fit.
- [ ] Quantization code passes its round-trip and error-ordering tests, including int4 packing on an odd-length input.
- [ ] The C++ engine runs with INT8 weights, and `results/` has the FP32 versus INT8 GEMV thread sweep and ms per token.
- [ ] `results/ppl.md` compares fp32, int8, int4 (group 128), FP8 and KV-quantized variants under identical settings, with KL and top-1 agreement for every variant, and says whether the tied output head was quantized.
- [ ] The KL and top-1 code passes a fixture test where the answer is known by hand (identical logits give 0 and 100%; a masked position does not count).
- [ ] `results/llamacpp-sweep.md` has size, pp512, tg128, perplexity and KL for five formats, with exact commands and the llama.cpp version.
- [ ] `report/p3-quantization.md` includes the frontier, the decision guide, threats to validity and reproduction steps that someone has followed successfully.
