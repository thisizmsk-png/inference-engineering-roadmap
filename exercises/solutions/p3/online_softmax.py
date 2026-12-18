"""Online softmax and tiled attention on the CPU (Days 85-86). Standard library only.

Run:  python3 online_softmax.py

1. safe softmax (two passes over the data: max, then sum)
2. online softmax (one pass: running max m and running sum l, rescaled when m grows)
3. tiled attention: process K/V in blocks of size B, never materialise the full
   score row. This is the structure FlashAttention runs on a GPU, with the
   tiles held in on-chip memory.
"""
import math
import random


def softmax_naive(x):
    e = [math.exp(v) for v in x]          # overflows for large inputs
    s = sum(e)
    return [v / s for v in e]


def softmax_safe(x):
    m = max(x)                            # pass 1
    e = [math.exp(v - m) for v in x]      # pass 2
    s = sum(e)
    return [v / s for v in e]


def online_max_sum(x):
    """One pass. Returns (m, l) with l = sum(exp(x_i - m))."""
    m, l = -math.inf, 0.0
    for v in x:
        m_new = max(m, v)
        l = l * math.exp(m - m_new) + math.exp(v - m_new)   # rescale old sum
        m = m_new
    return m, l


def softmax_online(x):
    m, l = online_max_sum(x)
    return [math.exp(v - m) / l for v in x]


def merge(a, b):
    """Combine two partial (m, l) states. This is associative, which is what
    lets different threads or thread blocks reduce their pieces independently."""
    (ma, la), (mb, lb) = a, b
    m = max(ma, mb)
    return m, la * math.exp(ma - m) + lb * math.exp(mb - m)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def attention_naive(Q, K, V, causal=False):
    d = len(Q[0])
    out = []
    for i, q in enumerate(Q):
        n = i + 1 if causal else len(K)
        s = [dot(q, K[j]) / math.sqrt(d) for j in range(n)]   # full score row
        p = softmax_safe(s)
        out.append([sum(p[j] * V[j][c] for j in range(n)) for c in range(len(V[0]))])
    return out


def attention_tiled(Q, K, V, block=16, causal=False):
    """For each query: stream K/V in blocks, keep only (m, l, acc[dv]).

    acc is the un-normalised output. When the running max grows from m to m_new,
    everything accumulated so far was weighted by exp(s - m), so it is rescaled by
    exp(m - m_new) before the new block is added. Divide by l once at the end.
    """
    d, dv = len(Q[0]), len(V[0])
    out = []
    for i, q in enumerate(Q):
        n = i + 1 if causal else len(K)
        m, l, acc = -math.inf, 0.0, [0.0] * dv
        for j0 in range(0, n, block):
            j1 = min(j0 + block, n)
            s = [dot(q, K[j]) / math.sqrt(d) for j in range(j0, j1)]  # block of scores
            m_new = max(m, max(s))
            alpha = math.exp(m - m_new)
            p = [math.exp(v - m_new) for v in s]
            l = l * alpha + sum(p)
            acc = [a * alpha for a in acc]
            for t, j in enumerate(range(j0, j1)):
                vj = V[j]
                for c in range(dv):
                    acc[c] += p[t] * vj[c]
            m = m_new
        out.append([a / l for a in acc])
    return out


def max_abs_diff(A, B):
    return max(abs(a - b) for ra, rb in zip(A, B) for a, b in zip(ra, rb))


def main():
    rng = random.Random(0)
    x = [rng.gauss(0, 3) for _ in range(1000)]
    ref = softmax_safe(x)
    on = softmax_online(x)
    print("online vs safe softmax max diff: %.2e" % max(abs(a - b) for a, b in zip(ref, on)))
    assert max(abs(a - b) for a, b in zip(ref, on)) < 1e-12

    big = [1000.0, 1001.0, 999.0]
    try:
        softmax_naive(big)
        print("naive softmax on [1000,1001,999]: no overflow (unexpected)")
    except OverflowError:
        print("naive softmax on [1000,1001,999]: OverflowError; safe gives %s"
              % ["%.4f" % v for v in softmax_safe(big)])

    # merging partial states in any split gives the same answer
    parts = [x[:300], x[300:301], x[301:]]
    st = online_max_sum(parts[0])
    for p in parts[1:]:
        st = merge(st, online_max_sum(p))
    full = online_max_sum(x)
    assert abs(st[0] - full[0]) < 1e-12 and abs(st[1] - full[1]) / full[1] < 1e-12
    print("merge of 3 uneven chunks matches single pass: m=%.4f l=%.6f" % st)

    T, d = 100, 32
    Q = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(T)]
    K = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(T)]
    V = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(T)]
    for causal in (False, True):
        a = attention_naive(Q, K, V, causal)
        for B in (1, 7, 16, 64, 128):
            diff = max_abs_diff(a, attention_tiled(Q, K, V, B, causal))
            assert diff < 1e-12, (causal, B, diff)
        print("tiled attention (causal=%s) matches naive for block sizes 1,7,16,64,128" % causal)

    # memory: naive holds a T-long score row per query (T*T if done as a matrix);
    # tiled holds B scores + dv accumulators per query.
    for T_ in (2048, 32768):
        print("T=%5d: full score matrix %.1f MiB in fp32 vs per-query tile state (B=64, dv=128) %.2f KiB"
              % (T_, T_ * T_ * 4 / 2 ** 20, (64 + 128 + 2) * 4 / 1024))
    print("all self-tests passed")


if __name__ == "__main__":
    main()
