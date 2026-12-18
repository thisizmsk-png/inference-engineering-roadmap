"""sampling.py - greedy, temperature, top-k and top-p (nucleus) sampling over logits (stdlib, MIT).

Run: python3 sampling.py   (prints empirical token frequencies for each strategy)
"""
import math
import random
from collections import Counter


def softmax(logits, temperature=1.0):
    z = [l / temperature for l in logits]
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def greedy(logits):
    return max(range(len(logits)), key=lambda i: logits[i])


def sample(logits, temperature=1.0, top_k=0, top_p=1.0, rng=random):
    if temperature == 0:
        return greedy(logits)
    probs = softmax(logits, temperature)
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    if top_k > 0:
        order = order[:top_k]                       # keep the k most likely tokens
    if top_p < 1.0:
        kept, cum = [], 0.0
        for i in order:                             # smallest prefix with mass >= top_p
            kept.append(i)
            cum += probs[i]
            if cum >= top_p:
                break
        order = kept
    total = sum(probs[i] for i in order)            # renormalize over the kept tokens
    r, acc = rng.random() * total, 0.0
    for i in order:
        acc += probs[i]
        if r < acc:
            return i
    return order[-1]


if __name__ == "__main__":
    rng = random.Random(0)
    logits = [3.0, 2.5, 2.0, 0.5, 0.0, -1.0]
    print("probs at T=1:", [round(p, 3) for p in softmax(logits)])
    for name, kw in [("greedy (T=0)", dict(temperature=0)), ("T=1", {}), ("T=0.5", dict(temperature=0.5)),
                     ("T=2", dict(temperature=2.0)), ("top-k=2", dict(top_k=2)), ("top-p=0.8", dict(top_p=0.8))]:
        c = Counter(sample(logits, rng=rng, **kw) for _ in range(20000))
        print("%-13s" % name, {t: round(c[t] / 20000, 3) for t in sorted(c)})
