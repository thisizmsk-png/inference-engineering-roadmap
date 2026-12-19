"""rope.py - rotary position embeddings on plain Python lists (stdlib, MIT).

Checks RoPE's key property: the dot product of a rotated query at position m and a rotated
key at position n depends only on the offset m - n, not on m and n themselves.
Run: python3 rope.py
"""
import math
import random


def rope(x, pos, base=10000.0):
    """Rotate consecutive pairs (x[2i], x[2i+1]) by angle pos * base^(-2i/d)."""
    d = len(x)
    out = list(x)
    for i in range(0, d, 2):
        theta = pos * base ** (-i / d)
        c, s = math.cos(theta), math.sin(theta)
        out[i] = x[i] * c - x[i + 1] * s
        out[i + 1] = x[i] * s + x[i + 1] * c
    return out


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


if __name__ == "__main__":
    random.seed(0)
    d = 64
    q = [random.gauss(0, 1) for _ in range(d)]
    k = [random.gauss(0, 1) for _ in range(d)]
    dots = []
    for m, n in [(5, 2), (105, 102), (1005, 1002)]:   # same offset 3, different absolute positions
        dots.append(dot(rope(q, m), rope(k, n)))
        print("m=%4d n=%4d  q.k = %.10f" % (m, n, dots[-1]))
    norm_ok = abs(math.sqrt(dot(q, q)) - math.sqrt(dot(rope(q, 77), rope(q, 77)))) < 1e-9
    print("norm preserved:", norm_ok)
    assert max(dots) - min(dots) < 1e-9, "q.k changed with absolute position"
    assert norm_ok, "rotation changed the vector norm"
    assert abs(dot(rope(q, 5), rope(k, 2)) - dot(rope(q, 6), rope(k, 2))) > 1e-6, "offset should matter"
    print("rope: all checks passed")
