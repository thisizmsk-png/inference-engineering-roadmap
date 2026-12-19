"""backend.py - the model interface behind the P5 engine, with two stdlib backends (MIT).

    python3 backend.py --selftest

The engine never calls a model directly. Every decode step it reads the sequence's context back
through the block table (BlockManager.read_kv) and hands it to a backend:

    backend.logits(context) -> list[float]   one score per vocabulary entry, for the next token
    backend.next_token(context) -> int       greedy choice (argmax over logits)

Speculative decoding (Phase 6) adds one method that a real target gets from a single forward pass:

    backend.verify(context, draft_tokens) -> list of k+1 logit rows
        row i scores the token after context + draft_tokens[:i]; row k is the bonus token

Cost is simulated, not measured. The Python runtime of these classes says nothing about a real
model's cost: TinyLM.draft() is in fact slower to run here than its target, because it evaluates
two logit functions and blends them. Each TinyLM therefore carries a simulated step time,
`sim_step_ms`, and `sim_cost_ms(positions)` prices one forward pass. The draft defaults to a
tenth of the target's step time. Report anything computed from these as "simulation", never as a
measured speedup.

Two backends ship here:

  MockBackend   the original mock: a hash of the last four tokens. No logits; fast. Its step
                time comes from the engine's cost model, not from this code.
  TinyLM        a deterministic "language model" with real logits over a small vocabulary.
                Each logit depends on the whole context (a running hash of every token), so a
                stale or wrong KV block changes the output, exactly as it would with a real
                model. It also gives probabilities and seeded sampling, which is what Phase 6's
                speculative decoding and sampling tests need from a backend.

A GPT-2 adapter (Days 132 and 140) implements the same two methods with real weights; nothing
else in the engine changes. TinyLM is the stand-in that makes every engine test meaningful on a
laptop, and `TinyLM.draft()` gives a "draft" model, cheaper by simulated cost, that agrees with it
most of the time.
"""
import argparse
import math
import random
import zlib

STOP_TOKEN = 0


class MockBackend:
    name = "mock"

    def logits(self, context):
        raise NotImplementedError("the mock has no logits; use TinyLM")

    def next_token(self, context):
        return zlib.crc32(str(context[-4:]).encode()) % 50000 + 1   # never STOP_TOKEN by accident


class TinyLM:
    """Deterministic logits over `vocab` tokens. Token 0 is reserved for STOP and is never
    chosen; ids 1..vocab-1 are real tokens. Inputs may be any non-negative ints."""
    name = "tiny"

    def __init__(self, vocab=257, seed=0, mix=None, sim_step_ms=20.0):
        self.vocab, self.seed, self.mix = vocab, seed, mix   # mix = (other TinyLM, weight)
        self.sim_step_ms = sim_step_ms                       # simulated, see the module docstring

    def _state(self, context):
        h = self.seed & 0xFFFFFFFF
        for t in context:                     # depends on every token, in order
            h = zlib.crc32(t.to_bytes(8, "little"), h)
        return h

    def logits(self, context):
        h = self._state(context)
        last = context[-1] if context else 0
        out = [-1e9]                          # STOP is never produced by the model itself
        for v in range(1, self.vocab):
            u = zlib.crc32(v.to_bytes(4, "little"), h) / 0xFFFFFFFF          # in [0, 1]
            out.append(4.0 * u + (1.5 if (last + v) % 7 == 0 else 0.0))   # some structure
        if self.mix:
            other, w = self.mix
            out = [(1 - w) * a + w * b for a, b in zip(out, other.logits(context))]
        return out

    def probs(self, context, temperature=1.0):
        z = [x / temperature for x in self.logits(context)]
        m = max(z)
        e = [math.exp(x - m) for x in z]
        s = sum(e)
        return [x / s for x in e]

    def next_token(self, context):
        lg = self.logits(context)
        return max(range(1, self.vocab), key=lambda v: lg[v])

    def sample(self, context, rng, temperature=1.0):
        p = self.probs(context, temperature)
        r, acc = rng.random(), 0.0
        for v, pv in enumerate(p):
            acc += pv
            if r < acc:
                return v
        return self.vocab - 1

    def verify(self, context, draft_tokens):
        """The target's side of speculative decoding: k+1 rows of logits, as one forward pass
        over context + draft_tokens would give. Row i scores the token after
        context + draft_tokens[:i], so row k scores the bonus token after a fully accepted draft."""
        seq = list(context)
        rows = [self.logits(seq)]
        for t in draft_tokens:
            seq.append(t)
            rows.append(self.logits(seq))
        return rows

    def sim_cost_ms(self, positions=1):
        """Simulated time of one forward pass over `positions` new positions. Decode is memory
        bound: the weights are read once whatever the position count, so each extra position
        adds only a small compute term (5% of a step here, an assumption you can change)."""
        return self.sim_step_ms * (1 + 0.05 * (positions - 1))

    def draft(self, weight=0.3, seed=1, cost_ratio=0.1):
        """A different model that agrees with this one often: its logits are this model's,
        blended with an unrelated TinyLM's. Use it as the draft in speculative decoding. It is
        cheaper only by simulated cost (cost_ratio x this model's step time), not in runtime."""
        return TinyLM(self.vocab, self.seed, mix=(TinyLM(self.vocab, seed), weight),
                      sim_step_ms=self.sim_step_ms * cost_ratio)


BACKENDS = {"mock": MockBackend, "tiny": TinyLM}


def selftest():
    lm = TinyLM()
    ctx = [5, 17, 300, 42]
    checks = [
        ("deterministic", lm.logits(ctx) == TinyLM().logits(list(ctx))),
        ("greedy is argmax and never STOP", lm.next_token(ctx) == max(range(1, 257), key=lambda v: lm.logits(ctx)[v])),
        ("whole context matters, not just the tail", lm.next_token([1] + ctx) != lm.next_token([2] + ctx)
         or lm.logits([1] + ctx) != lm.logits([2] + ctx)),
        ("probabilities sum to 1, STOP has ~0", abs(sum(lm.probs(ctx)) - 1) < 1e-9 and lm.probs(ctx)[0] < 1e-12),
    ]
    rng, n, hits = random.Random(0), 4000, 0
    p = lm.probs(ctx)
    top = max(range(257), key=lambda v: p[v])
    for _ in range(n):
        hits += lm.sample(ctx, rng) == top
    checks.append(("sampling frequency matches probability", abs(hits / n - p[top]) < 4 * math.sqrt(p[top] / n) + 1e-3))
    d = lm.draft()
    agree, seq = 0, [3, 9]
    for _ in range(200):
        t = lm.next_token(seq)
        agree += d.next_token(seq) == t
        seq.append(t)
    checks.append(("draft agrees with target often but not always (%d/200)" % agree, 100 < agree < 200))
    rows = lm.verify(ctx, [7, 8, 9])
    checks.append(("verify returns k+1 rows, row i = logits(context + draft[:i])",
                   len(rows) == 4 and all(rows[i] == lm.logits(ctx + [7, 8, 9][:i]) for i in range(4))))
    argmax = lambda row: max(range(1, len(row)), key=lambda v: row[v])

    def speculative_step(seq, k):            # the loop from Day 160, on verify()
        draft, s = [], list(seq)
        for _ in range(k):
            s.append(d.next_token(s))
            draft.append(s[-1])
        rows = lm.verify(seq, draft)
        out = []
        for i, tok in enumerate(draft):
            out.append(argmax(rows[i]))
            if out[-1] != tok:
                return out
        return out + [argmax(rows[k])]
    spec, base = [3, 9], [3, 9]
    while len(spec) < 60:
        spec += speculative_step(spec, 4)
    while len(base) < len(spec):
        base.append(lm.next_token(base))
    checks.append(("greedy speculative output equals greedy target output", spec == base))
    checks.append(("simulated cost: draft < target, verify(k=4) < 5 steps",
                   d.sim_cost_ms() < lm.sim_cost_ms() and lm.sim_cost_ms(5) < 5 * lm.sim_cost_ms()))
    ok = True
    for name, passed in checks:
        print("%-62s %s" % (name, "PASS" if passed else "FAIL"))
        ok &= passed
    print("ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    raise SystemExit(selftest() if a.selftest else 0)
