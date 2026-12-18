"""calc.py - an inference calculator: memory, FLOPs, KV cache and roofline latency bounds (stdlib, MIT).

Gives LOWER BOUNDS on time (and so UPPER bounds on throughput) from first principles (Days 64-69,
89). Real systems are slower; the gap between this bound and a measurement is the thing to explain.

Run: python3 calc.py --model llama-3-8b --hw h100-sxm --dtype bf16 --batch 1 --prompt 2048 --context 2048
     python3 calc.py --model gpt2 --hw custom --bw 100 --tflops 1 --dtype fp32
     python3 calc.py --selftest

Three different parameter counts matter, and they are not the same number:
  resident    every weight that must sit in memory (sets the memory needed)
  multiplied  weights that take part in a matrix multiply per token (sets FLOPs: 2 per weight).
              The input embedding is a table LOOKUP, not a multiply; the output projection
              (vocab x d) is a multiply, whether or not it is tied to the input table.
  read        bytes streamed from memory in one step: every layer weight once, only the experts
              some token routes to (MoE), the output projection, and just B rows of an untied
              input table (tied: those rows are inside the output matrix, already read).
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


def parts(m):
    d, hd = m["d"], m["d"] // m["heads"]
    attn = d * d + 2 * d * m["kv_heads"] * hd + d * d          # Q, K, V, O projections
    mlp_one = (3 if m["gated"] else 2) * d * m["ffn"]          # gated MLPs (SwiGLU) have 3 matrices
    table = m["vocab"] * d                                     # one vocab x d matrix
    return attn, mlp_one, table


def params(m):
    """(resident total, resident active per token) - the usual headline parameter counts."""
    attn, mlp_one, table = parts(m)
    embed = table * (1 if m["tied"] else 2)
    total = embed + m["layers"] * (attn + m["experts"] * mlp_one)
    active = embed + m["layers"] * (attn + m["active"] * mlp_one)
    return total, active


def multiplied_per_token(m):
    """Weights used in matrix multiplies for one token: layers (active experts) + output projection."""
    attn, mlp_one, table = parts(m)
    return m["layers"] * (attn + m["active"] * mlp_one) + table


def expected_experts(m, tokens):
    """Distinct experts per layer touched by `tokens` tokens with uniform independent top-k routing
    (Day 89): E * (1 - (1 - k/E) ** tokens). Real routers are not uniform."""
    E, k = m["experts"], m["active"]
    return E * (1 - (1 - k / E) ** tokens) if E > 1 else 1


def read_params(m, tokens):
    """Weights streamed from memory for one forward pass over `tokens` tokens (one decode step at
    batch B has tokens = B; a prefill of T tokens has tokens = T)."""
    attn, mlp_one, table = parts(m)
    layers = m["layers"] * (attn + expected_experts(m, tokens) * mlp_one)
    input_rows = 0 if m["tied"] else min(tokens, m["vocab"]) * m["d"]
    return layers + table + input_rows


def kv_bytes_per_token(m, kv_dtype_bytes):
    return 2 * m["layers"] * m["kv_heads"] * (m["d"] // m["heads"]) * kv_dtype_bytes


def compute(model, hw, dtype="bf16", kv_dtype=None, batch=1, prompt=1024, context=2048):
    m = MODELS[model]
    peak = hw["tflops"].get(dtype) or hw["tflops"].get("bf16")
    bw = hw["bw_gbs"] * 1e9
    wb = BYTES[dtype]
    kvb = BYTES[kv_dtype or ("bf16" if dtype in ("int4", "int8", "fp8") else dtype)]
    total, active = params(m)
    r = dict(total=total, active=active, weight_bytes=total * wb, kv_tok=kv_bytes_per_token(m, kvb))
    r["mult"] = multiplied_per_token(m)

    # Decode step at batch B, every sequence at `context` cached tokens.
    flops_tok = 2 * r["mult"] + 2 * 2 * m["layers"] * m["d"] * context        # matmuls + attention (QK, PV)
    r["experts_decode"] = expected_experts(m, batch)
    r["step_bytes"] = read_params(m, batch) * wb + batch * context * r["kv_tok"]
    r["t_mem"] = r["step_bytes"] / bw
    r["t_cmp"] = batch * flops_tok / (peak * 1e12)
    r["t"] = max(r["t_mem"], r["t_cmp"])
    r["ratio"] = peak * 1e12 / bw

    # Prefill of T tokens: matmuls plus causal attention (about 2 * layers * d * T^2 FLOPs).
    r["experts_prefill"] = expected_experts(m, prompt)
    r["p_flops"] = 2 * r["mult"] * prompt + 2 * m["layers"] * m["d"] * prompt ** 2
    r["p_t"] = max(r["p_flops"] / (peak * 1e12), read_params(m, prompt) * wb / bw)
    r["free"] = hw["mem_gb"] * 1e9 - r["weight_bytes"]
    return r


def report(a, m, hw, r):
    print("model %s: %.2f B params resident, %.2f B active per token, %.2f B multiplied per token"
          % (a.model, r["total"] / 1e9, r["active"] / 1e9, r["mult"] / 1e9))
    print("weights in %s: %.1f GB | KV cache: %.0f KiB per token" % (a.dtype, r["weight_bytes"] / 1e9, r["kv_tok"] / 1024))
    if m["experts"] > 1:
        print("MoE: expected %.2f of %d experts touched per layer at decode batch %d; %.2f for a %d-token prefill"
              % (r["experts_decode"], m["experts"], a.batch, r["experts_prefill"], a.prompt))
    print("decode step, batch %d, context %d: reads %.2f GB -> memory %.2f ms, compute %.2f ms -> bound %.2f ms (%s-bound)" % (
        a.batch, a.context, r["step_bytes"] / 1e9, r["t_mem"] * 1e3, r["t_cmp"] * 1e3, r["t"] * 1e3,
        "memory" if r["t_mem"] >= r["t_cmp"] else "compute"))
    print("  per-sequence TPOT >= %.2f ms (<= %.0f tok/s each), total <= %.0f tok/s"
          % (r["t"] * 1e3, 1 / r["t"], a.batch / r["t"]))
    print("ops:byte ratio %.0f FLOP/B -> critical batch for decode about %.0f (ignoring KV reads)"
          % (r["ratio"], r["ratio"] * BYTES[a.dtype] / 2))
    print("prefill of %d tokens: %.1f GFLOP -> TTFT >= %.1f ms (model part only)" % (a.prompt, r["p_flops"] / 1e9, r["p_t"] * 1e3))
    if r["free"] <= 0:
        print("weights do not fit in %.0f GB: needs more devices or a smaller format" % hw["mem_gb"])
    else:
        toks = r["free"] / r["kv_tok"]
        print("free memory %.1f GB -> %.0f cached tokens -> %d sequences of %d tokens" % (r["free"] / 1e9, toks, toks // a.context, a.context))
        if a.batch * a.context > toks:
            print("WARNING: batch %d x context %d = %d tokens of KV cache does not fit; the decode bound above is not reachable"
                  % (a.batch, a.context, a.batch * a.context))


def selftest():
    h100 = HARDWARE["h100-sxm"]
    r = compute("llama-3-8b", h100, "bf16", batch=1, prompt=2048, context=2048)
    checks = [
        ("Llama 3 8B resident params ~8.03 B", abs(r["total"] / 1e9 - 8.03) < 0.01),
        ("input lookup excluded: multiplied = resident - 128256*4096", r["mult"] == r["total"] - 128256 * 4096),
        ("batch-1 decode at 2048 context ~4.56 ms on H100", abs(r["t"] * 1e3 - 4.56) < 0.01),
        ("KV cache 131,072 bytes per token in bf16", r["kv_tok"] == 131072),
    ]
    g = compute("gpt2", h100, "bf16")
    attn, mlp_one, table = parts(MODELS["gpt2"])
    checks.append(("tied GPT-2: output projection multiplied once, lookup free",
                   g["mult"] == 12 * (attn + mlp_one) + table))
    mx = MODELS["mixtral-8x7b"]
    checks.append(("MoE batch 1 touches 2 experts", abs(expected_experts(mx, 1) - 2) < 1e-9))
    checks.append(("MoE short prefill does not read all 8 experts", expected_experts(mx, 2) < 8 * 0.5))
    checks.append(("MoE long prefill touches almost all experts", expected_experts(mx, 2048) > 7.99))
    b8 = compute("llama-3-8b", h100, "bf16", batch=8, context=2048)
    checks.append(("throughput bound grows with batch while memory-bound", 8 / b8["t"] > 1 / r["t"]))
    ok = True
    for name, passed in checks:
        print("%-62s %s" % (name, "PASS" if passed else "FAIL"))
        ok &= passed
    print("ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1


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
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    m = MODELS[a.model]
    hw = dict(mem_gb=a.mem, bw_gbs=a.bw, tflops={a.dtype: a.tflops}) if a.hw == "custom" else HARDWARE[a.hw]
    report(a, m, hw, compute(a.model, hw, a.dtype, a.kv_dtype, a.batch, a.prompt, a.context))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
