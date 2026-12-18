"""Perplexity under fake quantization (Days 73, 75, 79, 80, 81). UNTESTED: needs PyTorch
and Hugging Face transformers, which the reference Mac did not have.

    python3 ppl.py --text some_long_file.txt                 # fp32 baseline
    python3 ppl.py --text f.txt --weights int8               # per-channel int8 weights
    python3 ppl.py --text f.txt --weights int4 --group 128   # grouped int4 weights
    python3 ppl.py --text f.txt --weights fp8                # E4M3, per-channel scale
    python3 ppl.py --text f.txt --kv int8                    # quantize K and V only
    python3 ppl.py --text f.txt --sweep                      # all of the above as a table
    python3 ppl.py --selftest                                # KL / top-1 helper on a hand fixture

Every row also reports KL(fp32 || quantized) and top-1 agreement on the first
--compare-tokens tokens: the same positions, scored by both models, with ignored
positions masked out. Perplexity alone can hide a model that is confidently wrong
in a different way.

Embeddings are never quantized. GPT-2's output head is TIED to the input table
(they share storage), so it is excluded by storage identity, not by module name;
quantizing it would silently change the inputs too.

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


def storage_id(t):
    return t.untyped_storage().data_ptr()


@torch.no_grad()
def quantize_weights(model, bits, group=None):
    """GPT-2 uses Conv1D layers whose weight is [in, out]; nn.Linear is [out, in].
    Quantize per OUTPUT channel in both cases (that is what an int8 GEMM kernel
    with per-row scales would see). Any 2-D weight that shares storage with an
    embedding table (a tied output head) is skipped."""
    keep = {storage_id(e.weight) for e in model.modules() if isinstance(e, torch.nn.Embedding)}
    n = 0
    for _name, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if w is None or w.dim() != 2 or isinstance(mod, torch.nn.Embedding) or storage_id(w) in keep:
            continue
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
    scored before. After the first window every scored token gets at least
    max_len - stride tokens of context; tokens inside the FIRST window only see
    what precedes them in the text (token 5 has 5 tokens of context), which is
    the unavoidable exception and is the same for every row of the comparison."""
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


def kl_top1(ref_logits, logits, mask):
    """Mean KL(ref || q) in nats and top-1 agreement over positions where mask is True.
    Both logit tensors are [B, T, V] for the SAME tokens; mask is [B, T] bool."""
    p_log = torch.log_softmax(ref_logits.double(), -1)
    q_log = torch.log_softmax(logits.double(), -1)
    kl = (p_log.exp() * (p_log - q_log)).sum(-1)              # [B, T]
    agree = (ref_logits.argmax(-1) == logits.argmax(-1)).double()
    m = mask.double()
    return (kl * m).sum().item() / m.sum().item(), (agree * m).sum().item() / m.sum().item()


def selftest():
    ref = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [1.0, 1.0, 5.0]]])
    mask = torch.tensor([[True, True, False]])
    ok = True
    kl, top1 = kl_top1(ref, ref.clone(), mask)
    ok &= abs(kl) < 1e-12 and top1 == 1.0
    q = ref.clone(); q[0, 1] = torch.tensor([0.0, 0.0, 3.0])   # position 1 now prefers token 2
    q[0, 2] = torch.tensor([9.0, 0.0, 0.0])                     # masked position: must not count
    kl, top1 = kl_top1(ref, q, mask)
    p = torch.softmax(torch.tensor([0.0, 3.0, 0.0], dtype=torch.float64), 0)
    r = torch.softmax(torch.tensor([0.0, 0.0, 3.0], dtype=torch.float64), 0)
    want = (p * (p.log() - r.log())).sum().item() / 2
    ok &= abs(kl - want) < 1e-9 and top1 == 0.5
    print("kl_top1 fixture (identical -> 0/1; one flipped of two unmasked -> 0.5, masked ignored):",
          "PASS" if ok else "FAIL")
    return 0 if ok else 1


def load(args):
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    return model


@torch.no_grad()
def run(args, ids, ref_logits, weights=None, kv=None):
    model = load(args)
    if weights:
        bits = {"int8": 8, "int4": 4, "fp8": "fp8"}[weights]
        emb_before = model.get_input_embeddings().weight.clone()
        quantize_weights(model, bits, args.group if bits == 4 else None)
        assert torch.equal(emb_before, model.get_input_embeddings().weight), "input embeddings changed"
    if kv:
        add_kv_quant_hooks(model, {"int8": 8, "int4": 4}[kv])
    x = ids[:, : args.compare_tokens]
    logits = model(x).logits
    mask = torch.ones(x.shape, dtype=torch.bool)
    kl, top1 = kl_top1(ref_logits, logits, mask) if ref_logits is not None else (0.0, 1.0)
    return perplexity(model, ids, args.max_len, args.stride), kl, top1, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--text")
    ap.add_argument("--compare-tokens", type=int, default=512, help="tokens scored for KL and top-1")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=50000)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--weights", choices=["int8", "int4", "fp8"])
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--kv", choices=["int8", "int4"])
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.text:
        ap.error("--text is required unless --selftest")
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model)
    ids = tok(open(a.text, encoding="utf-8").read(), return_tensors="pt").input_ids[:, : a.max_tokens]
    a.compare_tokens = min(a.compare_tokens, a.max_len, ids.size(1))
    _, _, _, ref_logits = run(a, ids, None)   # fp32 reference logits for KL / top-1

    rows = ([(None, None), ("int8", None), ("fp8", None), ("int4", None), (None, "int8"), (None, "int4"), ("int8", "int8")]
            if a.sweep else [(a.weights, a.kv)])
    base = None
    print("| weights | KV | perplexity | delta vs fp32 | KL vs fp32 (nats) | top-1 agreement |")
    print("|---|---|---|---|---|---|")
    for w, kv in rows:
        ppl, kl, top1, _ = run(a, ids, ref_logits, w, kv)
        base = base if base is not None else (ppl if (w, kv) == (None, None) else None)
        delta = "" if base is None else "%+.2f%%" % (100 * (ppl / base - 1))
        wl = (w or "fp32") + (" g%d" % a.group if w == "int4" else "")
        print("| %s | %s | %.3f | %s | %.4f | %.1f%% |" % (wl, kv or "fp32", ppl, delta, kl, 100 * top1))
    print("(%d tokens, max_len %d, stride %d; KL and top-1 on the first %d tokens)"
          % (ids.size(1), a.max_len, a.stride, a.compare_tokens))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
