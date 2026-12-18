"""Phase 3 quantization toolkit (Days 71-80). Python 3 standard library only.

Run:  python3 quant.py            # runs every demo and self-test
      python3 quant.py formats    # one section: formats | int8 | int4 | outliers | fp8 | awq

Everything here is deliberately slow and explicit. The goal is to see each
rounding decision, not to be fast.
"""
import math
import random
import struct
import sys

# ---------------------------------------------------------------- formats
def fp32_bits(x):
    return struct.unpack(">I", struct.pack(">f", x))[0]


def decode_fp32(x):
    b = fp32_bits(x)
    return b >> 31, (b >> 23) & 0xFF, b & 0x7FFFFF


def to_bf16(x):
    """Round-to-nearest-even fp32 -> bf16 (keep the top 16 bits)."""
    b = fp32_bits(x)
    lsb = (b >> 16) & 1
    b = (b + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", b))[0]


def to_fp16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def minifloat_values(exp_bits, man_bits, bias, ieee_inf=True, fn_variant=False):
    """Enumerate every finite non-negative value of a small float format.

    fn_variant=True models E4M3 as used for FP8 training/inference: no
    infinities, and only the all-ones exponent + all-ones mantissa pattern is NaN.
    """
    vals = []
    max_e = (1 << exp_bits) - 1
    for e in range(max_e + 1):
        for m in range(1 << man_bits):
            if e == max_e:
                if ieee_inf:
                    continue  # inf / NaN patterns
                if fn_variant and m == (1 << man_bits) - 1:
                    continue  # the single NaN pattern
            if e == 0:
                v = (m / (1 << man_bits)) * 2.0 ** (1 - bias)  # subnormal
            else:
                v = (1 + m / (1 << man_bits)) * 2.0 ** (e - bias)
            vals.append(v)
    return sorted(set(vals))


E4M3 = minifloat_values(4, 3, 7, ieee_inf=False, fn_variant=True)
E5M2 = minifloat_values(5, 2, 15, ieee_inf=True)


def round_to_grid(x, grid):
    """Round |x| to the nearest representable value (ties go to the even mantissa
    in hardware; here ties go to the smaller value, close enough for a demo).
    Values beyond the max saturate, which is what FP8 casts in practice do."""
    s = -1.0 if x < 0 else 1.0
    a = abs(x)
    if a >= grid[-1]:
        return s * grid[-1]
    lo, hi = 0, len(grid) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if grid[mid] <= a:
            lo = mid
        else:
            hi = mid
    return s * (grid[lo] if a - grid[lo] <= grid[hi] - a else grid[hi])


def demo_formats():
    print("== number formats ==")
    for x in (1.0, -2.5, 0.1, 3.14159265):
        s, e, m = decode_fp32(x)
        print("fp32 %-11r sign=%d exp=%3d (2^%+d) mantissa=0x%06x  fp16=%r  bf16=%r"
              % (x, s, e, e - 127, m, to_fp16(x), to_bf16(x)))
    print("fp16 max %.0f, bf16 max %.3e (same exponent range as fp32)" % (65504.0, to_bf16(3.3895313892515355e38)))
    print("E4M3: %d finite non-negative values, max %g, smallest subnormal %g"
          % (len(E4M3), E4M3[-1], E4M3[1]))
    print("E5M2: %d finite non-negative values, max %g, smallest subnormal %g"
          % (len(E5M2), E5M2[-1], E5M2[1]))
    assert E4M3[-1] == 448.0 and E5M2[-1] == 57344.0
    assert to_bf16(1.0 + 2 ** -9) == 1.0  # bf16 has 7 explicit mantissa bits
    # relative step near 1.0 tells you the precision of each format
    for name, grid in (("E4M3", E4M3), ("E5M2", E5M2)):
        i = grid.index(1.0)
        print("%s step just above 1.0 = %g" % (name, grid[i + 1] - 1.0))


# ---------------------------------------------------------------- int quant
def qparams_sym(values, bits):
    qmax = (1 << (bits - 1)) - 1          # 127 for int8, 7 for int4
    amax = max(abs(v) for v in values) or 1.0
    return amax / qmax, 0, -qmax, qmax    # scale, zero point, qmin, qmax


def qparams_asym(values, bits):
    qmin, qmax = 0, (1 << bits) - 1       # 0..255 or 0..15
    lo, hi = min(min(values), 0.0), max(max(values), 0.0)  # range must contain 0
    scale = (hi - lo) / (qmax - qmin) or 1.0
    zp = int(round(qmin - lo / scale))
    return scale, zp, qmin, qmax


def quantize(values, scale, zp, qmin, qmax):
    return [max(qmin, min(qmax, int(round(v / scale)) + zp)) for v in values]


def dequantize(q, scale, zp):
    return [(x - zp) * scale for x in q]


def fake_quant(values, bits, symmetric=True):
    p = (qparams_sym if symmetric else qparams_asym)(values, bits)
    return dequantize(quantize(values, *p), p[0], p[1])


def rmse(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def quant_matrix(W, bits, granularity, group=128, symmetric=True):
    """granularity: 'tensor' | 'channel' (one scale per output row) | 'group'."""
    if granularity == "tensor":
        flat = [v for row in W for v in row]
        f = fake_quant(flat, bits, symmetric)
        n = len(W[0])
        return [f[i * n:(i + 1) * n] for i in range(len(W))], 1
    if granularity == "channel":
        return [fake_quant(row, bits, symmetric) for row in W], len(W)
    out, nscales = [], 0
    for row in W:
        r = []
        for j in range(0, len(row), group):
            r += fake_quant(row[j:j + group], bits, symmetric)
            nscales += 1
        out.append(r)
    return out, nscales


def make_weights(rows, cols, seed=0, row_spread=True):
    """Gaussian weights whose rows have different magnitudes, like real layers."""
    rng = random.Random(seed)
    W = []
    for _ in range(rows):
        s = rng.choice([0.01, 0.02, 0.05, 0.2]) if row_spread else 0.02
        W.append([rng.gauss(0, s) for _ in range(cols)])
    return W


def demo_int8():
    print("== int8 / int4 granularity ==")
    W = make_weights(64, 512)
    flat = [v for r in W for v in r]
    for bits in (8, 4):
        for g in ("tensor", "channel", "group"):
            Q, ns = quant_matrix(W, bits, g)
            e = rmse(flat, [v for r in Q for v in r])
            print("int%d %-7s scales=%-4d rmse=%.2e" % (bits, g, ns, e))
    # asymmetric wins on one-sided data, e.g. post-ReLU activations
    rng = random.Random(1)
    acts = [abs(rng.gauss(0, 1)) for _ in range(4096)]
    print("one-sided activations int8: symmetric rmse=%.2e asymmetric rmse=%.2e"
          % (rmse(acts, fake_quant(acts, 8, True)), rmse(acts, fake_quant(acts, 8, False))))
    # zero must be exactly representable (padding, ReLU zeros)
    s, zp, lo, hi = qparams_asym([-0.3, 2.0], 8)
    assert dequantize(quantize([0.0], s, zp, lo, hi), s, zp)[0] == 0.0
    # self-test: finer granularity never loses on this data
    errs = [rmse(flat, [v for r in quant_matrix(W, 4, g)[0] for v in r]) for g in ("tensor", "channel", "group")]
    assert errs[0] > errs[1] >= errs[2] * 0.99, errs


# ---------------------------------------------------------------- int4 packing
def pack_int4(q):
    """Pack signed int4 values (-8..7) two per byte, low nibble first."""
    if len(q) % 2:
        q = q + [0]
    out = bytearray()
    for i in range(0, len(q), 2):
        lo, hi = q[i] & 0xF, q[i + 1] & 0xF
        out.append(lo | (hi << 4))
    return bytes(out)


def unpack_int4(b, n):
    q = []
    for byte in b:
        for nib in (byte & 0xF, byte >> 4):
            q.append(nib - 16 if nib >= 8 else nib)  # sign-extend 4 bits
    return q[:n]


def demo_int4():
    print("== int4 packing ==")
    rng = random.Random(2)
    q = [rng.randint(-8, 7) for _ in range(1001)]
    b = pack_int4(q)
    assert unpack_int4(b, len(q)) == q
    print("packed %d int4 values into %d bytes, round trip OK" % (len(q), len(b)))
    for g in (32, 64, 128):
        bits = 4 + 16 / g   # one fp16 scale per group
        print("group %3d with fp16 scale: %.3f bits/weight -> 8B model %.2f GB"
              % (g, bits, 8.03e9 * bits / 8 / 1e9))


# ---------------------------------------------------------------- outliers
def matvec(W, x):
    return [sum(w * v for w, v in zip(row, x)) for row in W]


def demo_outliers():
    print("== activation outliers (why per-tensor int8 activations break) ==")
    rng = random.Random(3)
    d = 256
    W = [[rng.gauss(0, 0.05) for _ in range(d)] for _ in range(64)]
    x = [rng.gauss(0, 1) for _ in range(d)]
    ref_clean = matvec(W, x)
    xo = list(x)
    for c in (7, 99):           # two outlier channels, ~60x the rest
        xo[c] = 60.0
    ref_out = matvec(W, xo)

    # Absolute error: the outliers stretch the scale ~20x, so every ordinary
    # channel is rounded ~20x more coarsely. (Relative-to-output error hides this
    # because the outliers also inflate the output norm.)
    sc_clean = max(abs(v) for v in x) / 127
    sc_out = max(abs(v) for v in xo) / 127
    e_clean = rmse(ref_clean, matvec(W, fake_quant(x, 8)))
    e_out = rmse(ref_out, matvec(W, fake_quant(xo, 8)))
    print("int8 per-tensor activation scale: clean %.4f  with outliers %.4f (%.0fx)"
          % (sc_clean, sc_out, sc_out / sc_clean))
    print("absolute output rmse: clean %.2e  with outliers %.2e (%.0fx worse)"
          % (e_clean, e_out, e_out / e_clean))

    # mixed precision (LLM.int8 idea): keep outlier channels in high precision
    keep = {i for i, v in enumerate(xo) if abs(v) > 6.0}
    xq = fake_quant([0.0 if i in keep else v for i, v in enumerate(xo)], 8)
    xmix = [xo[i] if i in keep else xq[i] for i in range(d)]
    e_mix = rmse(ref_out, matvec(W, xmix))
    print("decomposed: %d outlier channels kept in fp, rest int8 -> rmse %.2e" % (len(keep), e_mix))

    # smoothing (SmoothQuant idea): divide activation channel j by s_j, multiply
    # weight column j by s_j. The product is unchanged; the activation range shrinks.
    alpha = 0.5
    s = []
    for j in range(d):
        amax = abs(xo[j]) or 1e-6
        wmax = max(abs(W[i][j]) for i in range(len(W))) or 1e-6
        s.append(amax ** alpha / wmax ** (1 - alpha))
    xs = [xo[j] / s[j] for j in range(d)]
    Ws = [[W[i][j] * s[j] for j in range(d)] for i in range(len(W))]
    assert max(abs(a - b) for a, b in zip(matvec(Ws, xs), ref_out)) < 1e-9
    y = matvec([fake_quant(r, 8) for r in Ws], fake_quant(xs, 8))
    e_s = rmse(ref_out, y)
    y0 = matvec([fake_quant(r, 8) for r in W], fake_quant(xo, 8))
    e_0 = rmse(ref_out, y0)
    print("W8A8 (per-row weights, per-tensor acts) with outliers: plain rmse %.2e  smoothed (alpha=0.5) %.2e"
          % (e_0, e_s))
    assert e_out > 3 * e_clean and e_mix < e_out and e_s < e_0


# ---------------------------------------------------------------- fp8
def fp8_quant(values, grid, scale=None):
    """Per-tensor scaled FP8: pick scale so amax lands on the format max."""
    if scale is None:
        scale = (max(abs(v) for v in values) or 1.0) / grid[-1]
    return [round_to_grid(v / scale, grid) * scale for v in values]


def demo_fp8():
    print("== fp8 simulation ==")
    rng = random.Random(4)
    w = [rng.gauss(0, 0.02) for _ in range(8192)]
    for name, f in (("int8 sym", lambda v: fake_quant(v, 8)),
                    ("fp8 E4M3", lambda v: fp8_quant(v, E4M3)),
                    ("fp8 E5M2", lambda v: fp8_quant(v, E5M2))):
        print("gaussian weights %-9s rmse=%.2e" % (name, rmse(w, f(w))))
    # heavy-tailed data: floating point keeps relative precision for small values
    t = [rng.gauss(0, 0.02) * (50 if rng.random() < 0.001 else 1) for _ in range(8192)]
    small = [i for i, v in enumerate(t) if abs(v) < 0.01]
    for name, f in (("int8 sym", lambda v: fake_quant(v, 8)), ("fp8 E4M3", lambda v: fp8_quant(v, E4M3))):
        q = f(t)
        rel = sum(abs(q[i] - t[i]) / abs(t[i]) for i in small if t[i]) / len(small)
        print("heavy-tailed %-9s mean relative error on small values=%.1f%%" % (name, 100 * rel))
    # unscaled cast: tiny weights fall into E4M3's subnormals or flush to zero
    zeros = sum(1 for v in fp8_quant(w, E4M3, scale=1.0) if v == 0.0)
    print("casting N(0,0.02) weights to E4M3 with no scale: %d/%d became zero" % (zeros, len(w)))
    assert round_to_grid(500.0, E4M3) == 448.0  # saturates


# ---------------------------------------------------------------- activation-aware scaling
def demo_awq():
    """The AWQ idea on a toy layer: a few input channels carry large activations
    ("salient"), so rounding error in their weight columns hurts the output most.
    Scale those weight columns UP by s_j before int4 rounding (and the inputs down
    by s_j, so the float product is unchanged). Search one exponent alpha with
    s_j = mean|x_j| ** alpha on calibration data. alpha = 0 is plain round-to-nearest."""
    print("== activation-aware weight scaling (AWQ idea), int4 per-row ==")
    rng = random.Random(5)
    d_in, d_out, n_cal = 128, 32, 64
    W = [[rng.gauss(0, 0.05) for _ in range(d_in)] for _ in range(d_out)]
    salient = set(rng.sample(range(d_in), 4))
    X = [[rng.gauss(0, 1) * (20.0 if j in salient else 1.0) for j in range(d_in)] for _ in range(n_cal)]
    ref = [matvec(W, x) for x in X]
    mag = [sum(abs(x[j]) for x in X) / n_cal for j in range(d_in)]

    def err(alpha):
        s = [m ** alpha for m in mag]
        Wq = [fake_quant([w * s[j] for j, w in enumerate(row)], 4) for row in W]
        Wd = [[w / s[j] for j, w in enumerate(row)] for row in Wq]   # fold 1/s back
        return sum(rmse(r, matvec(Wd, x)) for r, x in zip(ref, X)) / n_cal

    results = [(a / 10, err(a / 10)) for a in range(0, 11)]
    for a, e in results:
        print("alpha=%.1f output rmse=%.4f%s" % (a, e, "   <- round-to-nearest" if a == 0 else ""))
    best = min(results, key=lambda t: t[1])
    print("best alpha %.1f: %.1fx lower error than round-to-nearest" % (best[0], results[0][1] / best[1]))
    assert best[1] < results[0][1]


SECTIONS = {"formats": demo_formats, "int8": demo_int8, "int4": demo_int4,
            "outliers": demo_outliers, "fp8": demo_fp8, "awq": demo_awq}

if __name__ == "__main__":
    names = sys.argv[1:] or list(SECTIONS)
    for n in names:
        SECTIONS[n]()
        print()
    print("all self-tests passed")
