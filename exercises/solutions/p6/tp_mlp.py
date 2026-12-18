"""Tensor-parallel MLP by hand (Day 156). Stdlib only.

Run:  python3 tp_mlp.py

A transformer MLP computes  y = gelu(x @ W1) @ W2  with x: [T, d], W1: [d, h], W2: [h, d].
Megatron-style tensor parallelism over P workers:
  W1 is split by COLUMNS: worker i holds W1[:, cols_i], so it owns complete hidden units
     and can apply gelu locally (gelu is element-wise).
  W2 is split by ROWS:    worker i holds W2[rows_i, :] for the same hidden units, so its
     product is a partial sum of y.
  One all-reduce (here: a sum through Pipes) combines the partial outputs.
Each worker is a separate process that receives only its own weight shards.

Checks:
  1. P = 2 and P = 4 match the unsplit MLP to 1e-9.
  2. Splitting W1 by ROWS instead and applying gelu to the partial sums is wrong
     (the exercise): gelu(a) + gelu(b) != gelu(a + b).
  3. Communication per token: P - 1 partial outputs of d floats are summed, i.e. one
     all-reduce of T x d values per MLP.
"""
import math
import random
from multiprocessing import Pipe, Process


def gelu(v):
    # tanh approximation, as in GPT-2
    return 0.5 * v * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * v ** 3)))


def matmul(a, b):
    bt = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def mlp(x, w1, w2):
    hidden = [[gelu(v) for v in row] for row in matmul(x, w1)]
    return matmul(hidden, w2)


def worker(conn, w1_shard, w2_shard):
    """Receive activations, return this worker's partial output. None stops the worker."""
    while True:
        x = conn.recv()
        if x is None:
            break
        conn.send(mlp(x, w1_shard, w2_shard))
    conn.close()


def split_ranges(n, parts):
    base, extra = divmod(n, parts)
    out, start = [], 0
    for p in range(parts):
        size = base + (1 if p < extra else 0)
        out.append((start, start + size))
        start += size
    return out


def tp_forward(x, w1, w2, n_workers):
    h = len(w1[0])
    procs, conns = [], []
    for lo, hi in split_ranges(h, n_workers):
        w1_shard = [row[lo:hi] for row in w1]       # column split
        w2_shard = w2[lo:hi]                        # row split
        parent, child = Pipe()
        p = Process(target=worker, args=(child, w1_shard, w2_shard))
        p.start()
        procs.append(p)
        conns.append(parent)
    for c in conns:
        c.send(x)                                   # broadcast the input
    partials = [c.recv() for c in conns]
    # The all-reduce: element-wise sum of the partial outputs.
    y = [[sum(vals) for vals in zip(*rows)] for rows in zip(*partials)]
    for c in conns:
        c.send(None)
    for p in procs:
        p.join()
    return y, sum(len(r) * len(r[0]) for r in partials[1:])


def max_abs_diff(a, b):
    return max(abs(u - v) for ra, rb in zip(a, b) for u, v in zip(ra, rb))


def main():
    rng = random.Random(0)
    T, d, h = 3, 16, 64
    x = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(T)]
    w1 = [[rng.gauss(0, 0.2) for _ in range(h)] for _ in range(d)]
    w2 = [[rng.gauss(0, 0.2) for _ in range(d)] for _ in range(h)]
    ref = mlp(x, w1, w2)
    ok = True

    for p in (2, 4):
        y, floats_summed = tp_forward(x, w1, w2, p)
        err = max_abs_diff(y, ref)
        good = err < 1e-9
        ok &= good
        print("P=%d  max |TP - reference| = %.2e  %s   (partials summed: %d floats = (P-1) x T x d)"
              % (p, err, "PASS" if good else "FAIL", floats_summed))

    # Exercise: split W1 by rows (the d dimension) instead. Each worker gets partial
    # pre-activations; applying gelu before summing them is wrong.
    half = d // 2
    a = matmul([r[:half] for r in x], w1[:half])
    b = matmul([r[half:] for r in x], w1[half:])
    wrong_hidden = [[gelu(u) + gelu(v) for u, v in zip(ra, rb)] for ra, rb in zip(a, b)]
    right_hidden = [[gelu(u + v) for u, v in zip(ra, rb)] for ra, rb in zip(a, b)]
    gap = max_abs_diff(matmul(wrong_hidden, w2), ref)
    fixed = max_abs_diff(matmul(right_hidden, w2), ref)
    row_ok = gap > 1e-3 and fixed < 1e-9
    ok &= row_ok
    print("Row-split W1, gelu before the sum: error %.3f (wrong, as expected); "
          "with an all-reduce before gelu: %.2e  %s" % (gap, fixed, "PASS" if row_ok else "FAIL"))

    print("\nPer token and per MLP, Megatron TP sums one d-sized vector across P workers;"
          "\na transformer layer needs two such all-reduces (attention output and MLP output).")
    print("\nALL PASS" if ok else "\nFAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
