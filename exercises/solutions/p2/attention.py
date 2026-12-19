"""attention.py - causal scaled dot-product attention by hand vs PyTorch's fused version (MIT).

Status: UNTESTED in the authoring environment (no PyTorch there); verifying it is Day 41.
Run: python attention.py
"""
import math

import torch
import torch.nn.functional as F


def attention(q, k, v, causal=True):
    """q, k, v: [batch, heads, seq, head_dim]. Returns [batch, heads, seq, head_dim]."""
    T, S = q.shape[-2], k.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # [B, H, T, S]
    if causal:
        mask = torch.ones(T, S, dtype=torch.bool).tril(diagonal=S - T)
        scores = scores.masked_fill(~mask, float("-inf"))
    return F.softmax(scores, dim=-1) @ v


if __name__ == "__main__":
    torch.manual_seed(0)
    B, H, T, D = 2, 12, 64, 64
    q, k, v = (torch.randn(B, H, T, D) for _ in range(3))
    ours = attention(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    print("max abs diff:", (ours - ref).abs().max().item())
    ok = torch.allclose(ours, ref, atol=1e-5)
    print("allclose(atol=1e-5):", ok)
    if not ok:
        raise SystemExit("FAIL: attention() differs from F.scaled_dot_product_attention")
    # FLOPs of the two matmuls: QK^T and PV, each 2*B*H*T*T*D
    print("attention matmul FLOPs: %.1f MFLOP" % (2 * 2 * B * H * T * T * D / 1e6))
