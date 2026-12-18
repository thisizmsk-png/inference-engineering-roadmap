"""Decode attention with split-K ("flash-decoding") and paged KV (Days 117, 122). Stdlib only.

Run:  python3 split_k_attention.py

Decode has ONE query per sequence and head, so a kernel that gives each (sequence, head)
one thread block launches only batch x heads blocks: 1 x 32 = 32 blocks on a 132-SM H100
leaves most of the GPU idle. Split-K also splits the context into S chunks, computes a
partial (m, l, acc) per chunk in parallel, then merges them with the online-softmax rule.

The second half stores the KV cache in fixed-size blocks drawn from a shared pool and
reads it through a per-sequence block table, the layout PagedAttention uses.
"""
import math
import random


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def attend_naive(q, K, V):
    s = [dot(q, k) / math.sqrt(len(q)) for k in K]
    m = max(s)
    p = [math.exp(v - m) for v in s]
    l = sum(p)
    return [sum(p[j] * V[j][c] for j in range(len(K))) / l for c in range(len(V[0]))]


def partial(q, K, V, lo, hi):
    """What one thread block computes for keys lo..hi-1: un-normalised output."""
    s = [dot(q, K[j]) / math.sqrt(len(q)) for j in range(lo, hi)]
    m = max(s)
    p = [math.exp(v - m) for v in s]
    acc = [sum(p[t] * V[lo + t][c] for t in range(hi - lo)) for c in range(len(V[0]))]
    return m, sum(p), acc


def combine(parts):
    """The reduction kernel: rescale every partial to the global max and add."""
    M = max(m for m, _, _ in parts)
    L = sum(l * math.exp(m - M) for m, l, _ in parts)
    dv = len(parts[0][2])
    out = [0.0] * dv
    for m, _, acc in parts:
        w = math.exp(m - M)
        for c in range(dv):
            out[c] += acc[c] * w
    return [o / L for o in out]


def attend_split_k(q, K, V, splits):
    T = len(K)
    bounds = [(T * i // splits, T * (i + 1) // splits) for i in range(splits)]
    return combine([partial(q, K, V, lo, hi) for lo, hi in bounds if hi > lo])


# ---------------------------------------------------------------- paged KV
class PagedKV:
    """A pool of fixed-size blocks; each sequence owns a list of block ids."""

    def __init__(self, num_blocks, block_size, dim):
        self.bs = block_size
        self.k = [[[0.0] * dim for _ in range(block_size)] for _ in range(num_blocks)]
        self.v = [[[0.0] * dim for _ in range(block_size)] for _ in range(num_blocks)]
        self.free = list(range(num_blocks))
        random.Random(0).shuffle(self.free)   # blocks are NOT contiguous on purpose
        self.table = {}
        self.length = {}

    def append(self, seq, k, v):
        n = self.length.get(seq, 0)
        t = self.table.setdefault(seq, [])
        if n % self.bs == 0:
            t.append(self.free.pop())          # allocate a new block only when needed
        blk, off = t[n // self.bs], n % self.bs
        self.k[blk][off], self.v[blk][off] = k, v
        self.length[seq] = n + 1

    def gather(self, seq):
        """What the kernel does through the block table: logical token i lives in
        block table[i // bs] at offset i % bs."""
        n, t = self.length[seq], self.table[seq]
        K = [self.k[t[i // self.bs]][i % self.bs] for i in range(n)]
        V = [self.v[t[i // self.bs]][i % self.bs] for i in range(n)]
        return K, V


def main():
    rng = random.Random(1)
    d, T = 64, 1000
    q = [rng.gauss(0, 1) for _ in range(d)]
    K = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(T)]
    V = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(T)]
    ref = attend_naive(q, K, V)
    for S in (1, 2, 3, 8, 16, 1000):
        out = attend_split_k(q, K, V, S)
        diff = max(abs(a - b) for a, b in zip(ref, out))
        assert diff < 1e-12, (S, diff)
    print("split-K decode attention matches naive for 1, 2, 3, 8, 16 and 1000 splits")

    sms = 132
    for batch, heads in ((1, 32), (8, 32), (64, 32)):
        blocks = batch * heads
        need = max(1, math.ceil(2 * sms / blocks))   # aim for >= 2 blocks per SM
        print("batch %2d x %d heads = %4d blocks on %d SMs -> %4.0f%% of SMs busy; split-K with S=%d gives %d blocks"
              % (batch, heads, blocks, sms, 100 * min(1, blocks / sms), need, blocks * need))

    kv = PagedKV(num_blocks=200, block_size=16, dim=d)
    lens = {"a": 37, "b": 300, "c": 16}
    data = {}
    for s, n in lens.items():
        data[s] = ([[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)],
                   [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)])
    # interleave appends, the way a continuous-batching engine grows many sequences at once
    for i in range(max(lens.values())):
        for s, n in lens.items():
            if i < n:
                kv.append(s, data[s][0][i], data[s][1][i])
    for s in lens:
        Kp, Vp = kv.gather(s)
        assert Kp == data[s][0] and Vp == data[s][1]
        a = attend_split_k(q, Kp, Vp, 4)
        b = attend_naive(q, *data[s])
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-12
        print("seq %s: %3d tokens in blocks %s%s" % (s, lens[s], kv.table[s][:6], " ..." if len(kv.table[s]) > 6 else ""))
    used = sum(len(t) for t in kv.table.values())
    waste = used * kv.bs - sum(lens.values())
    print("paged: %d blocks hold %d tokens, %d slots unused (< one block per sequence)"
          % (used, sum(lens.values()), waste))
    print("contiguous preallocation to max length 2048 would reserve %d slots for the same tokens"
          % (2048 * len(lens)))
    assert waste < kv.bs * len(lens)
    print("all self-tests passed")


if __name__ == "__main__":
    main()
