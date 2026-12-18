"""Load generator for streaming LLM servers (Days 128, 146). Python 3 standard library only.

    python3 loadgen.py --url http://127.0.0.1:8000 --rate 20 -n 200          # open loop, Poisson
    python3 loadgen.py --url http://127.0.0.1:8000 --concurrency 16 -n 200   # closed loop
    python3 loadgen.py --selftest      # starts engine.py in-process and checks its behaviour

Open loop: requests arrive on a Poisson schedule whether or not earlier ones finished, like real
users. Closed loop: a fixed number of clients each send the next request only after the last
one finished, so a slow server silently receives less load ("coordinated omission"). Use open
loop to measure latency under a given arrival rate.

Reports TTFT, TPOT (mean time between streamed tokens after the first), end-to-end latency
percentiles, throughput, and goodput: requests per second that met the SLO.
"""
import argparse
import asyncio
import json
import random
import time
from urllib.parse import urlparse


async def one_request(host, port, prompt, max_tokens, extra=None, close_after=None, api="native", model=None):
    """POST /generate (native) or /v1/completions (OpenAI-style, used by vLLM and llama.cpp's
    server) and read the SSE stream. Returns a result dict. In OpenAI mode a "token" is one
    streamed chunk, which servers usually send per generated token."""
    t0 = time.monotonic()
    reader, writer = await asyncio.open_connection(host, port)
    payload = dict(prompt=prompt, max_tokens=max_tokens, **(extra or {}))
    path = b"/generate"
    if api == "openai":
        path = b"/v1/completions"
        payload.update(stream=True, ignore_eos=True)   # ignore_eos: fixed output lengths (vLLM, llama.cpp)
        if model:
            payload["model"] = model
    body = json.dumps(payload).encode()
    writer.write(b"POST " + path + b" HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                 b"Connection: close\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    await writer.drain()
    status = int((await reader.readline()).split()[1])
    while (await reader.readline()) not in (b"\r\n", b""):
        pass
    times, tokens = [], []
    if status == 200:
        while True:
            line = await reader.readline()
            if not line:
                break
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            times.append(time.monotonic())
            tokens.append(int(payload) if api == "native" else json.loads(payload)["choices"][0].get("text", ""))
            if close_after is not None and len(tokens) >= close_after:
                break                                        # simulate a user who goes away
    writer.close()
    end = time.monotonic()
    r = dict(status=status, tokens=tokens, e2e=end - t0)
    if times:
        r["ttft"] = times[0] - t0
        r["tpot"] = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 0.0
    return r


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")


def summarize(results, wall, slo_ttft, slo_tpot):
    ok = [r for r in results if r["status"] == 200 and "ttft" in r]
    print("requests %d, ok %d, rejected (429) %d, wall %.2f s"
          % (len(results), len(ok), sum(r["status"] == 429 for r in results), wall))
    for key in ("ttft", "tpot", "e2e"):
        xs = [r[key] for r in ok]
        print("  %-4s p50 %7.1f ms  p90 %7.1f ms  p99 %7.1f ms" % (key.upper(), 1e3 * pct(xs, 50), 1e3 * pct(xs, 90), 1e3 * pct(xs, 99)))
    toks = sum(len(r["tokens"]) for r in ok)
    good = [r for r in ok if r["ttft"] <= slo_ttft and r["tpot"] <= slo_tpot]
    print("  throughput %.1f req/s, %.0f tok/s; goodput %.1f req/s (TTFT <= %.0f ms and TPOT <= %.0f ms)"
          % (len(ok) / wall, toks / wall, len(good) / wall, slo_ttft * 1e3, slo_tpot * 1e3))
    return ok


async def run_load(host, port, n, rate=None, concurrency=None, seed=0, prompt_words=(20, 200), out=(16, 128),
                   api="native", model=None):
    rng = random.Random(seed)
    jobs = [(" ".join("w%d" % rng.randint(0, 999) for _ in range(rng.randint(*prompt_words))),
             rng.randint(*out)) for _ in range(n)]
    t0 = time.monotonic()
    if rate:                                                  # open loop
        tasks, t = [], 0.0
        for p, m in jobs:
            t += rng.expovariate(rate)
            delay = t - (time.monotonic() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.ensure_future(one_request(host, port, p, m, api=api, model=model)))
        results = await asyncio.gather(*tasks)
    else:                                                     # closed loop
        queue = list(jobs)
        results = []

        async def client():
            while queue:
                p, m = queue.pop()
                results.append(await one_request(host, port, p, m, api=api, model=model))
        await asyncio.gather(*[client() for _ in range(concurrency)])
    return results, time.monotonic() - t0


async def selftest():
    import engine as eng
    port = 18765

    async def fresh(**kw):
        e, server, task = await eng.serve(port, **kw)
        return e, server, task

    async def stop(server, task):
        server.close()
        await server.wait_closed()
        task.cancel()

    # 1. streaming, max_tokens, determinism, batch invariance
    e, server, task = await fresh()
    alone = await one_request("127.0.0.1", port, "the quick brown fox", 12)
    assert alone["status"] == 200 and len(alone["tokens"]) == 12
    batch = await asyncio.gather(*[one_request("127.0.0.1", port, "the quick brown fox", 12) for _ in range(8)],
                                 *[one_request("127.0.0.1", port, "other prompt %d" % i, 30) for i in range(8)])
    assert all(b["tokens"] == alone["tokens"] for b in batch[:8]), "output depends on batch"
    print("streaming, max_tokens and batch invariance: PASS")

    # 2. stop condition
    r = await one_request("127.0.0.1", port, "stop early please", 50, extra=dict(stop_after=5))
    assert len(r["tokens"]) == 5
    print("stop token ends the stream after 5 tokens: PASS")

    # 3. prefix cache: a long shared prompt is prefilled once
    shared = " ".join("sys%d" % i for i in range(256))
    before = e.m["prefix_cache_hit_tokens_total"]
    await one_request("127.0.0.1", port, shared + " q0", 4)
    await asyncio.gather(*[one_request("127.0.0.1", port, shared + " q%d" % i, 4) for i in range(1, 5)])
    hits = e.m["prefix_cache_hit_tokens_total"] - before
    assert hits >= 4 * 240, hits
    print("prefix cache: %d prompt tokens served from cache: PASS" % hits)

    # 4. cancellation frees the request
    before = e.m["requests_cancelled_total"]
    await one_request("127.0.0.1", port, "a long answer", 2000, close_after=3)
    for _ in range(200):
        if e.m["requests_cancelled_total"] > before:
            break
        await asyncio.sleep(0.01)
    assert e.m["requests_cancelled_total"] == before + 1 and not e.running
    print("client disconnect cancels the request and frees its blocks: PASS")
    await stop(server, task)

    # 5. preemption under KV pressure keeps outputs identical
    e, server, task = await fresh(num_blocks=24, block_size=16)
    ref = await one_request("127.0.0.1", port, "pressure test prompt", 100)
    rs = await asyncio.gather(*[one_request("127.0.0.1", port, "pressure test prompt", 100) for _ in range(4)])
    assert e.m["preemptions_total"] > 0, "expected preemptions"
    assert all(r["tokens"] == ref["tokens"] for r in rs)
    print("preemption (%d times) with recompute keeps outputs identical: PASS" % e.m["preemptions_total"])
    await stop(server, task)

    # 6. backpressure: a tiny queue rejects excess load with 429
    e, server, task = await fresh(max_batch=2, max_queue=4)
    rs = await asyncio.gather(*[one_request("127.0.0.1", port, "x", 50) for _ in range(20)])
    rejected = sum(r["status"] == 429 for r in rs)
    assert rejected > 0 and all(len(r["tokens"]) == 50 for r in rs if r["status"] == 200)
    print("backpressure: %d of 20 requests rejected with 429, the rest completed: PASS" % rejected)
    await stop(server, task)

    # 7. the OpenAI-style endpoint streams the same tokens
    e, server, task = await fresh()
    r = await one_request("127.0.0.1", port, "the quick brown fox", 12, api="openai")
    assert r["status"] == 200 and r["tokens"] == ["t%d " % t for t in alone["tokens"]]
    print("OpenAI-style /v1/completions streaming: PASS")

    # 8. open-loop load at two rates: latency rises with load
    for rate in (10, 40):
        print("-- open loop, %d req/s --" % rate)
        results, wall = await run_load("127.0.0.1", port, 120, rate=rate, seed=rate)
        summarize(results, wall, slo_ttft=0.2, slo_tpot=0.05)
    await stop(server, task)
    print("all self-tests passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--rate", type=float, help="open loop: Poisson arrivals per second")
    ap.add_argument("--concurrency", type=int, help="closed loop: number of clients")
    ap.add_argument("--slo-ttft-ms", type=float, default=500)
    ap.add_argument("--slo-tpot-ms", type=float, default=50)
    ap.add_argument("--api", choices=["native", "openai"], default="native")
    ap.add_argument("--model", help="model name to send in OpenAI mode (vLLM requires it)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        asyncio.run(selftest())
        return
    u = urlparse(a.url)
    if not (a.rate or a.concurrency):
        ap.error("give --rate (open loop) or --concurrency (closed loop)")
    results, wall = asyncio.run(run_load(u.hostname, u.port or 80, a.n, a.rate, a.concurrency, api=a.api, model=a.model))
    summarize(results, wall, a.slo_ttft_ms / 1e3, a.slo_tpot_ms / 1e3)


if __name__ == "__main__":
    main()
