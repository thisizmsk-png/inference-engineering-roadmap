"""calc.py - an inference calculator: memory, FLOPs, KV cache and roofline latency bounds (stdlib, MIT).

Gives LOWER BOUNDS from first principles (Days 64-69, 89). Real systems are slower; the gap between
this bound and a measurement is the thing to explain.

Run: python3 calc.py --model llama-3-8b --hw h100-sxm --dtype bf16 --batch 1 --prompt 2048 --context 4096
     python3 calc.py --model gpt2 --hw custom --bw 100 --tflops 1 --dtype fp32
"""
import argparse

# Model configurations from the published config files (layers, model dim, heads, KV heads,
# MLP dim, vocab, gated MLP, tied embeddings, experts, active experts).
MODELS = {
    "gpt2": dict(layers=12, d=768, heads=12, kv_heads=12, ffn=3072, vocab=50257, gated=False, tied=True, experts=1, active=1),
    "llama-3-8b": dict(layers=32, d=4096, heads=32, kv_heads=8, ffn=14336, vocab=128256, gated=True, tied=False, experts=1, active=1),
    "llama-3-70b": dict(layers=80, d=8192, heads=64, kv_heads=8, ffn=28672, vocab=128256, gated=True, tied=False, experts=1, active=1),
    "mixtral-8x7b": dict(layers=32, d=4096, heads=32, kv_heads=8, ffn=14336, vocab=32000, gated=True, tied=False, experts=8, active=2),
}
# Dense (non-sparse) tensor throughput and memory bandwidth from NVIDIA datasheets.
HARDWARE = {
    "h100-sxm": dict(mem_gb=80, bw_gbs=3350, tflops={"bf16": 989, "fp16": 989, "fp8": 1979, "int8": 1979, "fp32": 67}),
    "a100-80gb-sxm": dict(mem_gb=80, bw_gbs=2039, tflops={"bf16": 312, "fp16": 312, "int8": 624, "fp32": 19.5}),
    "l4": dict(mem_gb=24, bw_gbs=300, tflops={"bf16": 121, "fp16": 121, "fp8": 242, "int8": 242, "fp32": 30}),
}
BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5}


def params(m):
    d, hd = m["d"], m["d"] // m["heads"]
    attn = d * d + 2 * d * m["kv_heads"] * hd + d * d          # Q, K, V, O projections
    mlp_one = (3 if m["gated"] else 2) * d * m["ffn"]          # gated MLPs (SwiGLU) have 3 matrices
    embed = m["vocab"] * d * (1 if m["tied"] else 2)
    total = embed + m["layers"] * (attn + m["experts"] * mlp_one)
    active = embed + m["layers"] * (attn + m["active"] * mlp_one)
    return total, active


def kv_bytes_per_token(m, kv_dtype_bytes):
    return 2 * m["layers"] * m["kv_heads"] * (m["d"] // m["heads"]) * kv_dtype_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-3-8b", choices=sorted(MODELS))
    ap.add_argument("--hw", default="h100-sxm", choices=sorted(HARDWARE) + ["custom"])
    ap.add_argument("--bw", type=float, help="custom memory bandwidth, GB/s")
    ap.add_argument("--tflops", type=float, help="custom peak TFLOP/s for the chosen dtype")
    ap.add_argument("--mem", type=float, default=16, help="custom memory, GB")
    ap.add_argument("--dtype", default="bf16", choices=sorted(BYTES))
    ap.add_argument("--kv-dtype", default=None, choices=sorted(BYTES))
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prompt", type=int, default=1024)
    ap.add_argument("--context", type=int, default=2048, help="tokens in the KV cache during decode")
    a = ap.parse_args()

    m = MODELS[a.model]
    if a.hw == "custom":
        hw = dict(mem_gb=a.mem, bw_gbs=a.bw, tflops={a.dtype: a.tflops})
    else:
        hw = HARDWARE[a.hw]
    peak = hw["tflops"].get(a.dtype) or hw["tflops"].get("bf16")
    bw = hw["bw_gbs"] * 1e9
    wb = BYTES[a.dtype]
    kvb = BYTES[a.kv_dtype or ("bf16" if a.dtype in ("int4", "int8", "fp8") else a.dtype)]

    total, active = params(m)
    weight_bytes = total * wb
    kv_tok = kv_bytes_per_token(m, kvb)
    print("model %s: %.2f B params total, %.2f B active per token" % (a.model, total / 1e9, active / 1e9))
    print("weights in %s: %.1f GB | KV cache: %.0f KiB per token" % (a.dtype, weight_bytes / 1e9, kv_tok / 1024))

    # Decode step at batch B: read all weights once plus each sequence's cache. For MoE only the
    # experts some token in the batch routes to are read. With uniform, independent top-k routing,
    # an expert is missed by one token with probability 1 - k/E, so the expected number of distinct
    # experts per layer is E * (1 - (1 - k/E) ** B) (Day 89). Real routers are not uniform.
    flops_tok = 2 * active + 2 * 2 * m["layers"] * m["d"] * a.context   # linear layers + attention (QK and PV)
    E, k = m["experts"], m["active"]
    experts_hit = E * (1 - (1 - k / E) ** a.batch) if E > 1 else 1
    if E > 1:
        print("MoE: expected %.2f of %d experts touched per layer at batch %d (worst case %d)"
              % (experts_hit, E, a.batch, min(E, k * a.batch)))
    read_params = total if m["experts"] == 1 else (total - m["layers"] * (m["experts"] - experts_hit) * (3 if m["gated"] else 2) * m["d"] * m["ffn"])
    step_bytes = read_params * wb + a.batch * a.context * kv_tok
    t_mem = step_bytes / bw
    t_cmp = a.batch * flops_tok / (peak * 1e12)
    t = max(t_mem, t_cmp)
    print("decode step, batch %d, context %d: memory %.2f ms, compute %.2f ms -> bound %.2f ms (%s-bound)" % (
        a.batch, a.context, t_mem * 1e3, t_cmp * 1e3, t * 1e3, "memory" if t_mem >= t_cmp else "compute"))
    print("  per-sequence TPOT >= %.2f ms (%.0f tok/s each), total >= %.0f tok/s" % (t * 1e3, 1 / t, a.batch / t))
    ratio = peak * 1e12 / bw
    print("ops:byte ratio %.0f FLOP/B -> critical batch for decode about %.0f (ignoring KV reads)" % (ratio, ratio * wb / 2))

    # Prefill: compute-bound for long prompts; attention adds about 2 * 2 * layers * d * T^2 / 2 FLOPs.
    p_flops = 2 * active * a.prompt + 2 * m["layers"] * m["d"] * a.prompt ** 2
    p_t = max(p_flops / (peak * 1e12), weight_bytes / bw)
    print("prefill of %d tokens: %.1f GFLOP -> TTFT >= %.1f ms (model part only)" % (a.prompt, p_flops / 1e9, p_t * 1e3))

    free = hw["mem_gb"] * 1e9 - weight_bytes
    if free <= 0:
        print("weights do not fit in %.0f GB: needs more devices or a smaller format" % hw["mem_gb"])
    else:
        toks = free / kv_tok
        print("free memory %.1f GB -> %.0f cached tokens -> %d sequences of %d tokens" % (free / 1e9, toks, toks // a.context, a.context))
        if a.batch * a.context > toks:
            print("WARNING: batch %d x context %d = %d tokens of KV cache does not fit; the decode bound above is not reachable"
                  % (a.batch, a.context, a.batch * a.context))


if __name__ == "__main__":
    main()
