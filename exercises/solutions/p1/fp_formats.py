"""fp_formats.py - float32 / float16 / bfloat16 rounding and accumulation error (stdlib only, MIT).

Python floats are float64. We emulate narrower formats by rounding through struct:
  float32: struct 'f'    float16: struct 'e'    bfloat16: top 16 bits of float32, round-to-nearest-even
Run: python3 fp_formats.py
"""
import math
import random
import struct


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f16(x):
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError:  # struct refuses values beyond float16's range
        return math.copysign(math.inf, x)


def bf16(x):
    (bits,) = struct.unpack("<I", struct.pack("<f", x))
    lsb = (bits >> 16) & 1                      # round to nearest, ties to even
    bits = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def show_rounding():
    print("value         float32          float16          bfloat16")
    for v in [0.1, 1 / 3, 3.14159265, 1000.1, 65504.0, 70000.0, 1e-8]:
        print("%-12g  %-15.9g  %-15.9g  %-15.9g" % (v, f32(v), f16(v), bf16(v)))


def accumulate(xs, rnd):
    s = 0.0
    for x in xs:
        s = rnd(s + rnd(x))
    return s


def pairwise(xs, rnd):
    if len(xs) <= 8:
        return accumulate(xs, rnd)
    m = len(xs) // 2
    return rnd(pairwise(xs[:m], rnd) + pairwise(xs[m:], rnd))


def kahan(xs, rnd):
    s, c = 0.0, 0.0
    for x in xs:
        y = rnd(rnd(x) - c)
        t = rnd(s + y)
        c = rnd(rnd(t - s) - y)
        s = t
    return s


def show_accumulation(n=200_000):
    random.seed(0)
    xs = [random.uniform(0, 1) for _ in range(n)]
    exact = math.fsum(xs)
    print("\nsum of %d uniform(0,1) values, exact %.6f" % (n, exact))
    for name, rnd in [("float32", f32), ("bfloat16", bf16)]:
        for how, fn in [("sequential", accumulate), ("pairwise", pairwise), ("kahan", kahan)]:
            s = fn(xs, rnd)
            print("  %-8s %-10s -> %14.4f  rel.err %.2e" % (name, how, s, abs(s - exact) / exact))


if __name__ == "__main__":
    show_rounding()
    show_accumulation()
