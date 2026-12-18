"""Speculative sampling and decoding (Days 158, 162, 163). Stdlib only.

Run:  python3 spec_sampling.py

Part 1  The acceptance rule for one drafted token: accept x ~ q with probability
        min(1, p(x)/q(x)); otherwise resample from max(0, p - q), normalized. A chi-squared
        test checks that the output is distributed as p.
Part 2  A full draft-then-verify loop with toy "models": the target and the draft are
        functions from the context to a distribution over a small vocabulary.
          a. greedy speculative output equals greedy target output, token for token;
          b. sampled speculative decoding of 2-token continuations matches the target's
             joint distribution (chi-squared);
          c. with context-free models the acceptance rate is alpha = sum_x min(p, q), and the
             measured tokens per target step match (1 - alpha^(k+1)) / (1 - alpha).
Part 3  The Day 158 table and exercise: expected tokens per step for several alpha and k,
        and the best k when a draft token costs 5% of a target step.

The chi-squared critical value uses the Wilson-Hilferty approximation at a 0.1%
significance level, so a correct implementation fails with probability about 1/1000
per test (the seeds below are fixed).
"""
import math
import random

VOCAB = 6


def normalize(w):
    s = sum(w)
    return [v / s for v in w]


def sample(dist, rng):
    r, acc = rng.random(), 0.0
    for i, pr in enumerate(dist):
        acc += pr
        if r < acc:
            return i
    return len(dist) - 1


def accept_or_resample(x, p, q, rng):
    """Return (token, accepted)."""
    if rng.random() < min(1.0, p[x] / q[x]):
        return x, True
    residual = [max(0.0, pi - qi) for pi, qi in zip(p, q)]
    return sample(normalize(residual), rng), False


def chi2_critical(df, z=3.090):  # z for a one-sided 0.1% tail
    return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3


def chi2_test(counts, probs):
    n = sum(counts)
    stat, df = 0.0, -1
    for c, pr in zip(counts, probs):
        e = n * pr
        if e > 0:
            stat += (c - e) ** 2 / e
            df += 1
    return stat, chi2_critical(df)


# ---- toy models -------------------------------------------------------------
def target_model(ctx):
    """A context-dependent distribution (deterministic function of the last token)."""
    last = ctx[-1] if ctx else 0
    return normalize([1 + ((last * 3 + i * 5) % 7) for i in range(VOCAB)])


def draft_model(ctx):
    """A cheaper, imperfect model: the target blended with uniform noise and shifted."""
    t = target_model(ctx)
    shifted = t[1:] + t[:1]
    return normalize([0.6 * a + 0.25 * b + 0.15 / VOCAB for a, b in zip(t, shifted)])


def argmax(v):
    return max(range(len(v)), key=v.__getitem__)


def generate_target(ctx, n, rng, greedy):
    out = list(ctx)
    for _ in range(n):
        p = target_model(out)
        out.append(argmax(p) if greedy else sample(p, rng))
    return out[len(ctx):]


def generate_speculative(ctx, n, k, rng, greedy, target=target_model, draft=draft_model):
    """Draft k tokens, verify them in one (simulated) target pass. Returns (tokens, steps)."""
    out, steps = list(ctx), 0
    while len(out) - len(ctx) < n:
        drafted, qs, tmp = [], [], list(out)
        for _ in range(k):
            q = draft(tmp)
            x = argmax(q) if greedy else sample(q, rng)
            drafted.append(x)
            qs.append(q)
            tmp.append(x)
        steps += 1  # one target forward pass scores all k+1 positions
        ps = [target(out + drafted[:i]) for i in range(k + 1)]
        n_acc = 0
        for i, x in enumerate(drafted):
            if greedy:
                ok = x == argmax(ps[i])
                tok = x if ok else argmax(ps[i])
            else:
                tok, ok = accept_or_resample(x, ps[i], qs[i], rng)
            out.append(tok)
            if not ok:
                break
            n_acc += 1
        if n_acc == k:  # every draft accepted: the target's extra position gives a bonus token
            p = ps[k]
            out.append(argmax(p) if greedy else sample(p, rng))
    return out[len(ctx):len(ctx) + n], steps


def expected_tokens(alpha, k):
    return float(k + 1) if alpha == 1 else (1 - alpha ** (k + 1)) / (1 - alpha)


def main():
    ok = True

    print("Part 1: one-token acceptance rule")
    rng = random.Random(1)
    p = normalize([5, 1, 3, 0.5, 2, 4])
    q = normalize([1, 4, 2, 3, 1, 1])
    counts = [0] * VOCAB
    for _ in range(200_000):
        tok, _ = accept_or_resample(sample(q, rng), p, q, rng)
        counts[tok] += 1
    stat, crit = chi2_test(counts, p)
    good = stat < crit
    ok &= good
    print("  chi2 = %.2f, critical (0.1%%) = %.2f  %s" % (stat, crit, "PASS" if good else "FAIL"))
    print("  alpha = sum min(p, q) = %.3f" % sum(min(a, b) for a, b in zip(p, q)))

    print("\nPart 2a: greedy speculative == greedy target")
    rng = random.Random(2)
    g_ok = True
    for ctx in ([0], [3], [1, 4, 2]):
        want = generate_target(ctx, 40, rng, greedy=True)
        for k in (1, 2, 4, 8):
            got, steps = generate_speculative(ctx, 40, k, rng, greedy=True)
            g_ok &= got == want
    ok &= g_ok
    print("  3 prompts x k in {1,2,4,8}, 40 tokens: %s" % ("PASS" if g_ok else "FAIL"))

    print("\nPart 2b: sampled speculative decoding matches the target's 2-token distribution")
    rng = random.Random(3)
    ctx = [2]
    joint = []
    for a in range(VOCAB):
        pa = target_model(ctx)[a]
        pb = target_model(ctx + [a])
        joint += [pa * pbb for pbb in pb]
    for k in (1, 3):
        counts = [0] * (VOCAB * VOCAB)
        for _ in range(60_000):
            toks, _ = generate_speculative(ctx, 2, k, rng, greedy=False)
            counts[toks[0] * VOCAB + toks[1]] += 1
        stat, crit = chi2_test(counts, joint)
        good = stat < crit
        ok &= good
        print("  k=%d  chi2 = %.1f, critical = %.1f  %s" % (k, stat, crit, "PASS" if good else "FAIL"))

    print("\nPart 2c: measured tokens per target step against (1 - a^(k+1)) / (1 - a)")
    rng = random.Random(4)
    pt, pd = normalize([5, 1, 3, 0.5, 2, 4]), normalize([4, 1.5, 2.5, 1, 2, 3])
    alpha = sum(min(a, b) for a, b in zip(pt, pd))
    for k in (1, 2, 4, 8):
        n = 30_000
        _, steps = generate_speculative([0], n, k, rng, greedy=False,
                                        target=lambda c: pt, draft=lambda c: pd)
        measured, predicted = n / steps, expected_tokens(alpha, k)
        good = abs(measured - predicted) / predicted < 0.03
        ok &= good
        print("  alpha=%.3f k=%d  measured %.3f  predicted %.3f  %s" % (
            alpha, k, measured, predicted, "PASS" if good else "FAIL"))

    print("\nPart 3: expected tokens per target step")
    print("  alpha  " + "  ".join("k=%d " % k for k in (1, 2, 4, 8)))
    for a in (0.5, 0.7, 0.9):
        print("  %.1f    " % a + "  ".join("%.2f" % expected_tokens(a, k) for k in (1, 2, 4, 8)))
    print("\n  Exercise: draft cost 5% of a target step per token, speedup = E / (1 + 0.05 k)")
    for a in (0.6, 0.85):
        best = max(range(1, 21), key=lambda k: expected_tokens(a, k) / (1 + 0.05 * k))
        print("  alpha=%.2f  best k=%d  speedup %.2fx" % (
            a, best, expected_tokens(a, best) / (1 + 0.05 * best)))

    print("\nALL PASS" if ok else "\nFAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
