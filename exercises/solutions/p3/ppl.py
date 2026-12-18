"""Perplexity under fake quantization (Days 73, 75, 79, 80, 81). UNTESTED: needs PyTorch
and Hugging Face transformers, which the reference Mac did not have.

    python3 ppl.py --text some_long_file.txt                 # fp32 baseline
    python3 ppl.py --text f.txt --weights int8               # per-channel int8 weights
    python3 ppl.py --text f.txt --weights int4 --group 128   # grouped int4 weights
    python3 ppl.py --text f.txt --weights fp8                # E4M3, per-channel scale
    python3 ppl.py --text f.txt --kv int8                    # quantize K and V only
    python3 ppl.py --text f.txt --sweep                      # all of the above as a table

"Fake" quantization = quantize then immediately dequantize, so the model still
runs in fp32 but sees exactly the rounding error a real int kernel would. It
measures quality, not speed.

Use the same text, the same max length and the same stride for every row of the
comparison, or the numbers are not comparable. Any plain-text file of at least
~50k tokens works (a public-domain book from Project Gutenberg, for example).
"""
import argparse
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def fake_quant_sym(t, bits, dim=-1, group=None):
    """Symmetric fake quantization. Scales are per slice along `dim`; with
    `group`, the last dim is split into chunks of `group` with one scale each."""
    qmax = 2 ** (bits - 1) - 1
    shape = t.shape
    if group:
        t = t.reshape(*shape[:-1], shape[-1] // group, group)
    amax = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / qmax
    q = torch.clamp(torch.round(t / scale), -qmax, qmax)
    return (q * scale).reshape(shape)


def fake_quant_fp8(t, dim=-1):
    """E4M3 with one scale per slice so the slice's max lands on 448 (needs
    PyTorch >= 2.1 for torch.float8_e4m3fn)."""
    amax = t.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8)
    scale = amax / 448.0
    return (t / scale).to(torch.float8_e4m3fn).to(t.dtype) * scale


@torch.no_grad()
def quantize_weights(model, bits, group=None):
    """GPT-2 uses Conv1D layers whose weight is [in, out]; nn.Linear is [out, in].
    Quantize per OUTPUT channel in both cases (that is what an int8 GEMM kernel
    with per-row scales would see)."""
    n = 0
    for name, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if w is None or w.dim() != 2 or "wte" in name or "wpe" in name:
            continue  # leave embeddings alone (lm_head is tied to wte in GPT-2)
        is_conv1d = type(mod).__name__ == "Conv1D"
        W = w.data.t() if is_conv1d else w.data          # -> [out, in]
        g = group if group and W.shape[1] % group == 0 else None
        Wq = fake_quant_fp8(W) if bits == "fp8" else fake_quant_sym(W, bits, group=g)
        w.data.copy_(Wq.t() if is_conv1d else Wq)
        n += 1
    return n


def add_kv_quant_hooks(model, bits):
    """GPT-2's c_attn produces [q | k | v] concatenated. Quantizing k and v right
    here is equivalent to storing them quantized in the KV cache: every later
    token reads the rounded values. Scale per token per head, which is what most
    KV-cache int8 schemes do."""
    cfg = model.config
    H, D = cfg.n_head, cfg.n_embd // cfg.n_head
    hooks = []

    def hook(_mod, _inp, out):
        q, k, v = out.split(cfg.n_embd, dim=-1)
        k = fake_quant_sym(k.reshape(*k.shape[:-1], H, D), bits).reshape(k.shape)
        v = fake_quant_sym(v.reshape(*v.shape[:-1], H, D), bits).reshape(v.shape)
        return torch.cat([q, k, v], dim=-1)

    for block in model.transformer.h:
        hooks.append(block.attn.c_attn.register_forward_hook(hook))
    return hooks


@torch.no_grad()
def perplexity(model, ids, max_len=1024, stride=512):
    """Sliding-window perplexity. Each window scores only the tokens it has not
    scored before, and every scored token gets at least max_len - stride tokens
    of context."""
    nll, count, prev_end = 0.0, 0, 0
    T = ids.size(1)
    for begin in range(0, T, stride):
        end = min(begin + max_len, T)
        trg_len = end - prev_end
        x = ids[:, begin:end]
        y = x.clone()
        y[:, :-trg_len] = -100
        out = model(x, labels=y)
        n = (y[:, 1:] != -100).sum().item()   # HF shifts labels by one internally
        nll += out.loss.item() * n
        count += n
        prev_end = end
        if end == T:
            break
    return math.exp(nll / count)


def run(args, weights=None, kv=None):
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(open(args.text, encoding="utf-8").read(), return_tensors="pt").input_ids[:, : args.max_tokens]
    if weights:
        bits = {"int8": 8, "int4": 4, "fp8": "fp8"}[weights]
        quantize_weights(model, bits, args.group if bits == 4 else None)
    if kv:
        add_kv_quant_hooks(model, {"int8": 8, "int4": 4}[kv])
    return perplexity(model, ids, args.max_len, args.stride), ids.size(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--text", required=True)
    ap.add_argument("--max-tokens", type=int, default=50000)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--weights", choices=["int8", "int4", "fp8"])
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--kv", choices=["int8", "int4"])
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)

    rows = ([(None, None), ("int8", None), ("fp8", None), ("int4", None), (None, "int8"), (None, "int4"), ("int8", "int8")]
            if a.sweep else [(a.weights, a.kv)])
    base = None
    print("| weights | KV | perplexity | delta vs fp32 |")
    print("|---|---|---|---|")
    for w, kv in rows:
        ppl, n = run(a, w, kv)
        base = base if base is not None else (ppl if (w, kv) == (None, None) else None)
        delta = "" if base is None else "%+.2f%%" % (100 * (ppl / base - 1))
        wl = (w or "fp32") + (" g%d" % a.group if w == "int4" else "")
        print("| %s | %s | %.3f | %s |" % (wl, kv or "fp32", ppl, delta))
    print("(%d tokens, max_len %d, stride %d)" % (n, a.max_len, a.stride))


if __name__ == "__main__":
    main()
