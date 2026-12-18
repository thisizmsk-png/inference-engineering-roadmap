"""Ring all-reduce simulator (Day 155). Stdlib only.

Run:  python3 ring_allreduce.py

N simulated workers each hold a vector of floats split into N chunks.
  reduce-scatter: N-1 steps; in step s, worker i sends chunk (i - s) mod N to worker i+1,
                  which adds it to its own copy. Afterwards worker i holds the full sum of
                  chunk (i + 1) mod N.
  all-gather:     N-1 steps; each worker forwards the finished chunk it received last,
                  and the receiver overwrites its copy.
All sends within a step happen "at the same time": a step reads every worker's buffers
before any worker writes.

Checks: the result equals the element-wise sum on every worker, and the bytes each worker
sends equal 2 (N-1)/N x the buffer size. Then the Day 155 exercise: a 32 MiB all-reduce on
8 GPUs at an assumed 300 GB/s per GPU, ring against "everyone sends to worker 0".
"""
import random

BYTES_PER_VALUE = 2  # fp16, for the traffic count


def chunk_bounds(n_values, n_workers):
    """Split [0, n_values) into n_workers contiguous chunks whose sizes differ by at most 1."""
    base, extra = divmod(n_values, n_workers)
    bounds, start = [], 0
    for c in range(n_workers):
        size = base + (1 if c < extra else 0)
        bounds.append((start, start + size))
        start += size
    return bounds


def ring_allreduce(vectors):
    """Return (per-worker results, values sent per worker)."""
    n = len(vectors)
    buf = [list(v) for v in vectors]
    if n == 1:
        return buf, [0]
    bounds = chunk_bounds(len(vectors[0]), n)
    sent = [0] * n

    # Reduce-scatter.
    for step in range(n - 1):
        msgs = []
        for i in range(n):
            c = (i - step) % n
            lo, hi = bounds[c]
            msgs.append(((i + 1) % n, c, buf[i][lo:hi]))
            sent[i] += hi - lo
        for dst, c, data in msgs:
            lo, _ = bounds[c]
            for k, x in enumerate(data):
                buf[dst][lo + k] += x

    # All-gather: worker i now owns the reduced chunk (i + 1) mod n.
    for step in range(n - 1):
        msgs = []
        for i in range(n):
            c = (i + 1 - step) % n
            lo, hi = bounds[c]
            msgs.append(((i + 1) % n, c, buf[i][lo:hi]))
            sent[i] += hi - lo
        for dst, c, data in msgs:
            lo, _ = bounds[c]
            buf[dst][lo:lo + len(data)] = data
    return buf, sent


def check(n_workers, n_values, rng):
    vecs = [[rng.uniform(-1, 1) for _ in range(n_values)] for _ in range(n_workers)]
    want = [sum(col) for col in zip(*vecs)]
    got, sent = ring_allreduce(vecs)
    ok = all(abs(g - w) < 1e-9 for r in got for g, w in zip(r, want))
    expected = 2 * (n_workers - 1) * n_values / n_workers
    # With uneven chunks a worker may send up to 2 (N-1) values more or less than the ideal.
    traffic_ok = all(abs(s - expected) <= 2 * (n_workers - 1) for s in sent)
    return ok, traffic_ok, sent, expected


def main():
    rng = random.Random(0)
    all_ok = True
    print("N  values  result  traffic  sent/worker (values)  2(N-1)/N x size")
    for n in range(2, 9):
        for n_values in (n * 64, n * 64 + 3):
            ok, tok, sent, exp = check(n, n_values, rng)
            all_ok &= ok and tok
            print("%d  %6d  %-6s  %-7s  %-20s  %.1f" % (
                n, n_values, "PASS" if ok else "FAIL", "PASS" if tok else "FAIL",
                "%d..%d" % (min(sent), max(sent)), exp))

    # Day 155 exercise.
    size = 4096 * 4096 * BYTES_PER_VALUE          # 32 MiB of fp16
    n, bw = 8, 300e9                              # 8 GPUs, 300 GB/s per GPU (assumed)
    ring_bytes = 2 * (n - 1) / n * size           # sent (and received) per GPU
    ring_t = ring_bytes / bw
    # Naive: worker 0 receives N-1 buffers, then sends the sum to N-1 workers,
    # all through its own link.
    naive_t = 2 * (n - 1) * size / bw
    print("\nExercise: 32 MiB fp16 all-reduce on %d GPUs at %.0f GB/s per GPU" % (n, bw / 1e9))
    print("  ring : %.1f MB per GPU -> %.3f ms" % (ring_bytes / 1e6, ring_t * 1e3))
    print("  naive: %.1f MB through worker 0 -> %.3f ms (%.1fx slower)" % (
        2 * (n - 1) * size / 1e6, naive_t * 1e3, naive_t / ring_t))
    for n2 in (2, 4, 8, 16, 64):
        print("  N=%2d  ring %.3f ms   naive %.3f ms" % (
            n2, 2 * (n2 - 1) / n2 * size / bw * 1e3, 2 * (n2 - 1) * size / bw * 1e3))
    print("\nALL PASS" if all_ok else "\nFAILURES")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
