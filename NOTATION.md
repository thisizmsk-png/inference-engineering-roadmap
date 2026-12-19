# Notation and units

The math days (Phase 3 onward), the projects and the reference calculator
[`calc.py`](exercises/solutions/p3/calc.py) use the names below. Days usually write the word
("layers × width"); the symbol is the short form for your notes. Terms with a full explanation
link to the [glossary](GLOSSARY.md).

## Model shape

| Symbol | Word used in the days | Meaning | Llama-3-8B | Config field (Hugging Face) |
|---|---|---|---|---|
| L | layers | transformer blocks | 32 | `num_hidden_layers` |
| d | width, model dimension | size of each token's hidden vector | 4096 | `hidden_size` |
| H | query heads | attention heads for queries | 32 | `num_attention_heads` |
| H_kv | KV heads | heads for keys and values; smaller than H under grouped-query attention | 8 | `num_key_value_heads` |
| d_h | head dimension | d / H | 128 | `head_dim` (or derived) |
| F | MLP width | inner size of the feed-forward layer | 14,336 | `intermediate_size` |
| V | vocabulary | number of token ids | 128,256 | `vocab_size` |
| E, k | experts, active experts | mixture-of-experts: experts per layer, experts chosen per token | 1, 1 (dense) | `num_local_experts`, `num_experts_per_tok` |

## Workload

| Symbol | Meaning |
|---|---|
| B | batch: sequences decoded together in one step |
| T | prompt length in tokens (prefill) |
| S | context length: tokens already in the KV cache during decode |
| n | generated tokens, or a matrix size when the day is about matmul |
| b | bytes per stored value: 4 (fp32), 2 (bf16, fp16), 1 (fp8, int8), 0.5 (int4) |

## Three parameter counts

They are different numbers, and mixing them up is the most common error in Phase 3:

- **Resident**: every weight that must sit in memory. Sets memory needed.
- **Multiplied**: weights used in a matrix multiply per token; costs about 2 FLOPs each. The input
  embedding is a lookup, not a multiply; the output projection is a multiply.
- **Read**: weights streamed from memory in one step. Every layer once, only the experts some token
  routes to, the output projection, and just the B looked-up rows of an untied input table.

## Formulas used most

| Quantity | Formula | Notes |
|---|---|---|
| KV cache per token | 2 × L × H_kv × d_h × b | the 2 is K and V; Llama-3-8B in bf16: 128 KiB |
| Decode FLOPs per token | 2 × multiplied + 4 × L × S × d | the second term is attention's two products |
| Decode time, lower bound | max(bytes read ÷ bandwidth, FLOPs ÷ peak FLOP/s) | a bound, never a prediction |
| Throughput, upper bound | B ÷ step time | the reciprocal of a lower bound is an upper bound |
| Ops-to-byte ratio | peak FLOP/s ÷ bandwidth | see [Ops-to-byte ratio](GLOSSARY.md#ops-to-byte-ratio) |
| Arithmetic intensity | FLOPs ÷ bytes moved | see [Arithmetic intensity](GLOSSARY.md#arithmetic-intensity) |
| Expected experts touched | E × (1 − (1 − k/E)^B) | uniform independent routing; real routers are not uniform |

## Units

| Write | Means | Do not confuse with |
|---|---|---|
| GB, TB | 10⁹, 10¹² bytes (datasheets, bandwidth) | GiB, TiB = 2³⁰, 2⁴⁰ bytes (memory sizes in tools) |
| KiB, MiB | 2¹⁰, 2²⁰ bytes (KV block and cache-line arithmetic) | KB, MB = 10³, 10⁶ |
| GB/s, TB/s | bandwidth | Gb/s (bits, used for networks) |
| FLOP | an amount of work | FLOP/s, TFLOP/s: a rate |
| ms, µs | time per step or per token | s for end-to-end latency |
| tokens/s | throughput; say "per sequence" or "total" | requests/s |
| TTFT, TPOT | time to first token, time per output token | see [TTFT](GLOSSARY.md#ttft) and [TPOT](GLOSSARY.md#tpot) |
| p50, p90, p99 | percentiles over requests | the mean, which hides tails |

## Growth rates

O(f) is an upper bound on growth, Θ(f) is a tight one. Example (Day 50): generating n tokens
without a KV cache costs Θ(n²) token-passes through the linear layers and Θ(n³) attention work;
with a cache, Θ(n) and Θ(n²).

## Result labels

Every number you report carries one of these, and they are kept in separate tables:
**measured (GPU)**, **measured (CPU)** (real code or real weights timed on a CPU), **measured (CPU
backend)** (an engine's CPU backend, such as vLLM's), **estimated** (a model or bound),
**simulation** (a mock or tiny model, a simulator, or a simulated cost), **supplied** (someone else's published number, with its URL
and access date) or **not measured** (with the reason).

A number with a measured part and a simulated part carries both labels, one per part. The usual
case is a load curve from your P5 engine on the timing mock or `TinyLM`: the scheduler, queueing
and HTTP time is **measured (CPU)**, the model's service time is **simulation**, and the row says
`measured (CPU) scheduler + HTTP; simulation model time`. Such a curve supports claims about
scheduling, never about model capacity. P5, P6 and [SDE2-LEVEL.md](SDE2-LEVEL.md) use these
labels and no others.
