"""gpt2.py - GPT-2 small from scratch in PyTorch: forward pass, KV cache, batched generation (MIT).

Status: UNTESTED in the authoring environment (no PyTorch there). Written against the PyTorch,
safetensors and transformers documentation; verifying it is part of Days 48, 51 and 55.

Setup:  python3 -m venv .venv && . .venv/bin/activate
        pip install torch numpy safetensors huggingface_hub transformers
Run:    python gpt2.py check            # compare logits with Hugging Face transformers
        python gpt2.py cache            # cached and uncached greedy generation must agree
        python gpt2.py generate "The meaning of life is" 30
        python gpt2.py batch            # left-padded batched generation equals one-by-one
"""
import math
import sys
import time

import torch
import torch.nn.functional as F

MODEL_ID = "openai-community/gpt2"


def load_state_dict(model_id=MODEL_ID):
    """Download model.safetensors once and return float32 tensors keyed like 'h.0.attn.c_attn.weight'."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    sd = load_file(hf_hub_download(model_id, "model.safetensors"))
    # Some checkpoints prefix keys with 'transformer.'; print a few keys if loading fails.
    return {k[len("transformer."):] if k.startswith("transformer.") else k: v.float() for k, v in sd.items()}


class KVCache:
    """Preallocated keys and values: [n_layer, batch, n_head, max_len, head_dim]."""

    def __init__(self, n_layer, batch, n_head, max_len, head_dim, dtype=torch.float32):
        self.k = torch.zeros(n_layer, batch, n_head, max_len, head_dim, dtype=dtype)
        self.v = torch.zeros_like(self.k)

    def nbytes(self):
        return 2 * self.k.numel() * self.k.element_size()


class GPT2:
    def __init__(self, sd, n_layer=12, n_head=12):
        self.sd, self.n_layer, self.n_head = sd, n_layer, n_head
        self.d = sd["wte.weight"].shape[1]

    def w(self, name):
        return self.sd[name]

    def attention(self, x, l, cache, pos0, mask):
        B, T, d = x.shape
        H, hd = self.n_head, d // self.n_head
        p = "h.%d.attn." % l
        qkv = x @ self.w(p + "c_attn.weight") + self.w(p + "c_attn.bias")  # Conv1D weight is [in, out]
        q, k, v = qkv.split(d, dim=2)
        q, k, v = (t.view(B, T, H, hd).transpose(1, 2) for t in (q, k, v))  # [B, H, T, hd]
        if cache is not None:  # write this chunk's K/V, then attend over everything so far
            cache.k[l, :, :, pos0:pos0 + T] = k
            cache.v[l, :, :, pos0:pos0 + T] = v
            k, v = cache.k[l, :, :, :pos0 + T], cache.v[l, :, :, :pos0 + T]
        S = k.shape[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)  # [B, H, T, S]
        neg = torch.finfo(scores.dtype).min  # a large negative number, not -inf: avoids NaN rows
        causal = torch.ones(T, S, dtype=torch.bool).tril(diagonal=pos0)  # query i sees keys <= pos0+i
        scores = scores.masked_fill(~causal, neg)
        if mask is not None:  # mask: [B, >=S] bool, True for real tokens, False for padding
            scores = scores.masked_fill(~mask[:, None, None, :S], neg)
        y = F.softmax(scores, dim=-1) @ v  # [B, H, T, hd]
        y = y.transpose(1, 2).reshape(B, T, d)
        return y @ self.w(p + "c_proj.weight") + self.w(p + "c_proj.bias")

    def block(self, x, l, cache, pos0, mask):
        p = "h.%d." % l
        h = F.layer_norm(x, (self.d,), self.w(p + "ln_1.weight"), self.w(p + "ln_1.bias"), 1e-5)
        x = x + self.attention(h, l, cache, pos0, mask)
        h = F.layer_norm(x, (self.d,), self.w(p + "ln_2.weight"), self.w(p + "ln_2.bias"), 1e-5)
        h = F.gelu(h @ self.w(p + "mlp.c_fc.weight") + self.w(p + "mlp.c_fc.bias"), approximate="tanh")
        return x + h @ self.w(p + "mlp.c_proj.weight") + self.w(p + "mlp.c_proj.bias")

    @torch.inference_mode()
    def forward(self, idx, cache=None, pos0=0, mask=None, positions=None):
        """idx: [B, T] token ids starting at absolute position pos0. Returns logits [B, T, vocab]."""
        B, T = idx.shape
        if positions is None:
            positions = torch.arange(pos0, pos0 + T).expand(B, T)
        x = self.w("wte.weight")[idx] + self.w("wpe.weight")[positions]
        for l in range(self.n_layer):
            x = self.block(x, l, cache, pos0, mask)
        x = F.layer_norm(x, (self.d,), self.w("ln_f.weight"), self.w("ln_f.bias"), 1e-5)
        return x @ self.w("wte.weight").T  # tied output head

    def new_cache(self, batch, max_len):
        return KVCache(self.n_layer, batch, self.n_head, max_len, self.d // self.n_head)


def generate(model, ids, n, use_cache=True):
    """Greedy decoding of n tokens after the prompt `ids` (a list of ints)."""
    out = list(ids)
    if not use_cache:  # recompute the whole sequence every step: O(n^2) work
        x = torch.tensor([out])
        for _ in range(n):
            nxt = model.forward(x)[0, -1].argmax().item()
            out.append(nxt)
            x = torch.tensor([out])
        return out
    cache = model.new_cache(1, len(ids) + n)
    logits = model.forward(torch.tensor([ids]), cache, 0)  # prefill: the whole prompt at once
    pos = len(ids)
    for i in range(n):  # decode: one token per step
        nxt = logits[0, -1].argmax().item()
        out.append(nxt)
        if i == n - 1:
            break
        logits = model.forward(torch.tensor([[nxt]]), cache, pos)
        pos += 1
    return out


def generate_batch(model, prompts, n, pad_id=50256):
    """Left-pad prompts to equal length, then decode all of them together."""
    B, L = len(prompts), max(len(p) for p in prompts)
    ids = torch.full((B, L), pad_id)
    mask = torch.zeros(B, L + n, dtype=torch.bool)
    for b, p in enumerate(prompts):
        ids[b, L - len(p):] = torch.tensor(p)
        mask[b, L - len(p):] = True
    mask[:, L:] = True  # generated tokens are always real
    positions = (mask.long().cumsum(1) - 1).clamp(min=0)  # padding must not shift positions
    cache = model.new_cache(B, L + n)
    logits = model.forward(ids, cache, 0, mask, positions[:, :L])
    outs = [[] for _ in range(B)]
    for i in range(n):
        nxt = logits[:, -1].argmax(-1, keepdim=True)  # [B, 1]
        for b in range(B):
            outs[b].append(nxt[b, 0].item())
        if i == n - 1:
            break
        logits = model.forward(nxt, cache, L + i, mask, positions[:, L + i:L + i + 1])
    return outs


def main():
    from transformers import GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained(MODEL_ID)
    model = GPT2(load_state_dict())
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        from transformers import GPT2LMHeadModel

        hf = GPT2LMHeadModel.from_pretrained(MODEL_ID).eval()
        ids = tok("Inference engineering is the craft of", return_tensors="pt").input_ids
        with torch.inference_mode():
            ref = hf(ids).logits
        ours = model.forward(ids)
        diff = (ours - ref).abs().max().item()
        print("max |ours - hf| = %.2e  (expect < 1e-3 in float32)" % diff)
        print("same argmax at every position:", bool((ours.argmax(-1) == ref.argmax(-1)).all()))
    elif mode == "cache":
        ids = tok("The quick brown fox").input_ids
        t0 = time.perf_counter(); a = generate(model, ids, 40, use_cache=False); t1 = time.perf_counter()
        b = generate(model, ids, 40, use_cache=True); t2 = time.perf_counter()
        print("identical tokens:", a == b, "| no cache %.2f s, cache %.2f s" % (t1 - t0, t2 - t1))
    elif mode == "generate":
        text, n = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 30
        print(tok.decode(generate(model, tok(text).input_ids, n)))
    elif mode == "batch":
        texts = ["Hello", "The capital of France is", "In 1969, the first person to walk on the moon"]
        prompts = [tok(t).input_ids for t in texts]
        batched = generate_batch(model, prompts, 15)
        single = [generate(model, p, 15)[len(p):] for p in prompts]
        print("batched == one-by-one:", batched == single)
        for t, o in zip(texts, batched):
            print(repr(t), "->", repr(tok.decode(o)))


if __name__ == "__main__":
    main()
