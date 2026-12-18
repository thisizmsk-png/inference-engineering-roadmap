"""Phase 4 Triton kernels: vector add (Day 97), fused softmax (Day 104), autotuned matmul
(Day 111) and a flash-attention forward pass (Day 118). UNTESTED: written without a GPU or
Triton install.

    python3 triton_kernels.py              # tests and benchmarks on a CUDA GPU
    TRITON_INTERPRET=1 python3 triton_kernels.py --cpu   # correctness only, Triton's CPU interpreter

The interpreter runs the same kernel code with NumPy on the CPU. It is slow and says nothing
about speed, but it catches indexing and masking bugs before you pay for GPU time. Under the
interpreter the matmul skips autotuning and runs one fixed configuration: the autotuner times
every config with the GPU driver's benchmark, which a CPU-only machine does not have.
"""
import argparse
import math
import os

import torch
import triton
import triton.language as tl


def interpreting():
    return os.environ.get("TRITON_INTERPRET") == "1"


# ---------------------------------------------------------------- vector add (Day 97)
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # One program per BLOCK elements; the mask covers the last, partial block.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)


def vector_add(x, y, BLOCK=1024):
    out = torch.empty_like(x)
    n = x.numel()
    add_kernel[(triton.cdiv(n, BLOCK),)](x, y, out, n, BLOCK=BLOCK)
    return out


# ---------------------------------------------------------------- softmax
@triton.jit
def softmax_kernel(x_ptr, y_ptr, stride_x, stride_y, n_cols, BLOCK: tl.constexpr):
    # One program per row; the whole row fits in one block of registers, so the row is read
    # from memory once and written once (the minimum possible traffic).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=-float("inf")).to(tl.float32)
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(y_ptr + row * stride_y + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


def softmax(x):
    rows, cols = x.shape
    BLOCK = triton.next_power_of_2(cols)
    warps = 4 if BLOCK <= 2048 else 8 if BLOCK <= 8192 else 16
    y = torch.empty_like(x)
    softmax_kernel[(rows,)](x, y, x.stride(0), y.stride(0), cols, BLOCK=BLOCK, num_warps=warps)
    return y


# ---------------------------------------------------------------- matmul
def _mm_configs():
    cfgs = []
    for bm, bn, bk, warps, stages in [(128, 128, 32, 8, 3), (128, 64, 32, 4, 4), (64, 128, 32, 4, 4),
                                      (64, 64, 32, 4, 4), (128, 256, 64, 8, 3), (32, 64, 32, 2, 5)]:
        cfgs.append(triton.Config({"BM": bm, "BN": bn, "BK": bk, "GROUP": 8}, num_warps=warps, num_stages=stages))
    return cfgs


@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, s_am, s_ak, s_bk, s_bn, s_cm, s_cn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    # Grouped ordering: consecutive programs cover a GROUP-tall band of output tiles, so the
    # A rows and B columns they share are still in L2 when the neighbours need them.
    pid = tl.program_id(0)
    num_m, num_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    per_group = GROUP * num_n
    first_m = (pid // per_group) * GROUP
    gsz = min(num_m - first_m, GROUP)
    pid_m = first_m + (pid % per_group) % gsz
    pid_n = (pid % per_group) // gsz

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = a_ptr + rm[:, None] * s_am + rk[None, :] * s_ak
    b = b_ptr + rk[:, None] * s_bk + rn[None, :] * s_bn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        at = tl.load(a, mask=(rm[:, None] < M) & (rk[None, :] + k0 < K), other=0.0)
        bt = tl.load(b, mask=(rk[:, None] + k0 < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(at, bt)  # tensor cores for fp16/bf16 inputs, fp32 accumulation
        a += BK * s_ak
        b += BK * s_bk
    c = c_ptr + rm[:, None] * s_cm + rn[None, :] * s_cn
    tl.store(c, acc.to(c_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


# The same kernel, wrapped: on a GPU the autotuner benchmarks every config once per (M, N, K).
matmul_kernel_tuned = triton.autotune(configs=_mm_configs(), key=["M", "N", "K"])(matmul_kernel)
INTERPRET_CONFIG = dict(BM=32, BN=32, BK=32, GROUP=8)  # one small fixed config, no benchmarking


def matmul(a, b):
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    args = (a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1))
    if interpreting():
        cfg = INTERPRET_CONFIG
        matmul_kernel[(triton.cdiv(M, cfg["BM"]) * triton.cdiv(N, cfg["BN"]),)](*args, **cfg)
    else:
        grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
        matmul_kernel_tuned[grid](*args)
    return c


# ---------------------------------------------------------------- flash attention forward
@triton.jit
def attn_fwd_kernel(Q, K, V, O, s_bh, s_t, T, scale,
                    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, CAUSAL: tl.constexpr):
    # Inputs are [batch*heads, T, D], contiguous in the last dim. One program handles BM queries
    # of one (batch, head); it streams K and V in blocks of BN with the online softmax (Day 86).
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = bh * s_bh
    q = tl.load(Q + base + offs_m[:, None] * s_t + offs_d[None, :], mask=offs_m[:, None] < T, other=0.0)

    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    hi = T
    if CAUSAL:
        hi = tl.minimum((pid_m + 1) * BM, T)  # later key blocks are fully masked: skip them
    for start in range(0, hi, BN):
        n = start + offs_n
        k = tl.load(K + base + n[None, :] * s_t + offs_d[:, None], mask=n[None, :] < T, other=0.0)  # [D, BN]
        s = tl.dot(q, k) * scale
        valid = n[None, :] < T
        if CAUSAL:
            valid = valid & (offs_m[:, None] >= n[None, :])
        s = tl.where(valid, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + n[:, None] * s_t + offs_d[None, :], mask=n[:, None] < T, other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new
    acc = acc / l_i[:, None]  # padded query rows (offs_m >= T) may hold NaN; they are not stored
    tl.store(O + base + offs_m[:, None] * s_t + offs_d[None, :], acc.to(O.dtype.element_ty), mask=offs_m[:, None] < T)


def flash_attention(q, k, v, causal=False, BM=64, BN=64):
    """q, k, v: [batch, heads, T, D] with D a power of two >= 16."""
    B, H, T, D = q.shape
    q, k, v = (t.reshape(B * H, T, D).contiguous() for t in (q, k, v))
    o = torch.empty_like(q)
    grid = (triton.cdiv(T, BM), B * H)
    attn_fwd_kernel[grid](q, k, v, o, q.stride(0), q.stride(1), T, 1.0 / math.sqrt(D),
                          BM=BM, BN=BN, D=D, CAUSAL=causal)
    return o.reshape(B, H, T, D)


# ---------------------------------------------------------------- tests and benchmarks
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="small shapes for TRITON_INTERPRET=1")
    a = ap.parse_args()
    dev = "cpu" if a.cpu else "cuda"
    if a.cpu and not interpreting():
        ap.error("--cpu needs TRITON_INTERPRET=1 in the environment")
    torch.manual_seed(0)

    xs = torch.randn(1000 if a.cpu else 1 << 24, device=dev)  # 1000: not a multiple of BLOCK
    ys = torch.randn_like(xs)
    torch.testing.assert_close(vector_add(xs, ys), xs + ys, atol=0, rtol=0)
    print("vector add: PASS (a partial last block)")

    x = torch.randn(64 if a.cpu else 4096, 1000 if a.cpu else 4096, device=dev)
    torch.testing.assert_close(softmax(x), torch.softmax(x, dim=-1), atol=1e-6, rtol=1e-5)
    print("softmax: PASS (including a non-power-of-two width)" if a.cpu else "softmax: PASS")

    dt = torch.float32 if a.cpu else torch.float16
    n = 96 if a.cpu else 4096
    A = torch.randn(n, n + 13, device=dev, dtype=dt)
    B_ = torch.randn(n + 13, n - 7, device=dev, dtype=dt)
    torch.testing.assert_close(matmul(A, B_), A @ B_, atol=1e-1 if dt == torch.float16 else 1e-3, rtol=1e-2)
    print("matmul: PASS (shapes that do not divide the tiles)")

    T = 100 if a.cpu else 2048
    q, k, v = (torch.randn(2, 4, T, 64, device=dev, dtype=dt) for _ in range(3))
    for causal in (False, True):
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
        torch.testing.assert_close(flash_attention(q, k, v, causal), ref, atol=2e-2, rtol=2e-2)
    print("flash attention (causal and not): PASS")

    if a.cpu:
        return
    from triton.testing import do_bench
    ms = do_bench(lambda: softmax(x))
    print("softmax 4096x4096 fp32: %.3f ms, %.0f GB/s (minimum traffic)" % (ms, 2 * x.numel() * 4 / ms / 1e6))
    ms_t = do_bench(lambda: torch.softmax(x, -1))
    print("torch.softmax:          %.3f ms" % ms_t)
    for size in (1024, 2048, 4096, 8192):
        A = torch.randn(size, size, device=dev, dtype=torch.float16)
        Bm = torch.randn(size, size, device=dev, dtype=torch.float16)
        t1, t2 = do_bench(lambda: matmul(A, Bm)), do_bench(lambda: A @ Bm)
        print("matmul %5d fp16: triton %.1f TFLOP/s, cuBLAS %.1f TFLOP/s" % (size, 2 * size ** 3 / t1 / 1e9, 2 * size ** 3 / t2 / 1e9))
    for T in (512, 2048, 8192):
        q, k, v = (torch.randn(4, 32, T, 64, device=dev, dtype=torch.float16) for _ in range(3))
        t1 = do_bench(lambda: flash_attention(q, k, v, True))
        t2 = do_bench(lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True))
        print("causal attention T=%5d: triton %.3f ms, torch SDPA %.3f ms" % (T, t1, t2))


if __name__ == "__main__":
    main()
