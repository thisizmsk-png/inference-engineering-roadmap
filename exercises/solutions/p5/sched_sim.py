"""Queueing and batching simulators (Days 129, 131, 134). Stdlib only.

Run:  python3 sched_sim.py

Part 1: an M/M/1 queue simulated and compared with theory (W = 1/(mu - lambda)) and
        Little's law (L = lambda * W).
Part 2: an LLM engine simulated under Poisson arrivals with three batching policies:
  static      wait until B requests are queued, run them until ALL finish
  dynamic     whenever idle, take up to B queued requests, run them until all finish
  continuous  every iteration, admit queued requests into free slots and retire finished
              ones (iteration-level scheduling, as in Orca and vLLM)
Step cost model (from Phase 3): a decode iteration costs t0 + t1 * batch, and prefill
costs tp per prompt token. Numbers are illustrative, not from any specific GPU.
"""
import heapq
import random


# ---------------------------------------------------------------- M/M/1
def mm1(lam, mu, n=200_000, seed=0):
    rng = random.Random(seed)
    t = free_at = 0.0
    total_w = 0.0
    for _ in range(n):
        t += rng.expovariate(lam)
        start = max(t, free_at)
        free_at = start + rng.expovariate(mu)
        total_w += free_at - t                    # time in system
    W = total_w / n
    return W, lam * W                             # mean time in system, Little's L


def part1():
    print("== M/M/1, service rate mu = 1 per second ==")
    for rho in (0.5, 0.8, 0.9, 0.95):
        W, L = mm1(rho, 1.0)
        theory = 1 / (1.0 - rho)
        print("utilization %.2f: simulated W = %6.2f s, theory 1/(mu-lambda) = %6.2f s, L = lambda*W = %5.2f"
              % (rho, W, theory, L))
        assert abs(W - theory) / theory < 0.15


# ---------------------------------------------------------------- LLM batching
T0, T1, TP = 0.010, 0.0002, 0.00005          # s per iteration, s per sequence, s per prompt token


def make_requests(rate, n, seed):
    rng = random.Random(seed)
    t, reqs = 0.0, []
    for i in range(n):
        t += rng.expovariate(rate)
        reqs.append(dict(id=i, arrive=t, prompt=rng.randint(50, 500), out=rng.randint(10, 400)))
    return reqs


def simulate(policy, reqs, B=32):
    """Returns per-request (ttft, e2e) lists and the makespan."""
    pending = list(reqs)                      # sorted by arrival
    queue, running = [], []                   # running: dicts with 'left'
    t, i, done = 0.0, 0, []
    while i < len(pending) or queue or running:
        while i < len(pending) and pending[i]["arrive"] <= t:
            queue.append(pending[i]); i += 1
        if not running and not queue:
            t = pending[i]["arrive"]
            continue
        admit = []
        if policy == "continuous":
            while queue and len(running) + len(admit) < B:
                admit.append(queue.pop(0))
        elif not running:
            if policy == "dynamic" or len(queue) >= B or i == len(pending):
                admit, queue = queue[:B], queue[B:]
            else:                              # static: wait for a full batch
                t = pending[i]["arrive"]
                continue
        step = 0.0
        if admit:
            step += TP * sum(r["prompt"] for r in admit)   # prefill joins this iteration
            for r in admit:
                r["left"] = r["out"]
            running += admit
        step += T0 + T1 * len(running)
        t += step
        for r in running:
            if r["left"] > 0:
                if r["left"] == r["out"]:
                    r["first"] = t             # the first token comes out of this iteration
                r["left"] -= 1
                if r["left"] == 0:
                    r["end"] = t
                    done.append(r)
        if policy == "continuous":
            running = [r for r in running if r["left"] > 0]   # slot freed immediately
        elif all(r["left"] == 0 for r in running):
            running = []                       # static/dynamic: finished requests keep their
                                               # (padded) slot until the whole batch is done
    ttft = sorted(r["first"] - r["arrive"] for r in done)
    e2e = sorted(r["end"] - r["arrive"] for r in done)
    return ttft, e2e, t


def pct(xs, p):
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def part2():
    print("== batching policies, B = 32, step = %.0f ms + %.1f ms per sequence ==" % (T0 * 1e3, T1 * 1e3))
    print("%-10s %5s | %9s %9s | %9s %9s | %8s" % ("policy", "rate", "TTFT p50", "TTFT p99", "E2E p50", "E2E p99", "tok/s"))
    results = {}
    for rate in (2, 6, 10):
        reqs0 = make_requests(rate, 1500, seed=rate)
        for policy in ("static", "dynamic", "continuous"):
            reqs = [dict(r) for r in reqs0]
            ttft, e2e, span = simulate(policy, reqs)
            toks = sum(r["out"] for r in reqs) / span
            results[(policy, rate)] = (pct(ttft, 50), pct(e2e, 99), toks)
            print("%-10s %5d | %8.2fs %8.2fs | %8.2fs %8.2fs | %8.0f"
                  % (policy, rate, pct(ttft, 50), pct(ttft, 99), pct(e2e, 50), pct(e2e, 99), toks))
    for rate in (6, 10):
        assert results[("continuous", rate)][1] < results[("dynamic", rate)][1]
        assert results[("continuous", rate)][0] < results[("static", rate)][0]


if __name__ == "__main__":
    part1()
    print()
    part2()
    print("all self-tests passed")
