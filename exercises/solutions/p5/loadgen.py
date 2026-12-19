"""Load generator for streaming LLM servers (Days 128, 146, 149-151). Python 3 standard library only.

    python3 loadgen.py --url http://127.0.0.1:8000 --rate 20 -n 200          # open loop, Poisson
    python3 loadgen.py --url http://127.0.0.1:8000 --concurrency 16 -n 200   # closed loop
    python3 loadgen.py --url http://127.0.0.1:8000 --api openai --model M --token-ids \\
        --input-len 512 --output-len 128 --seed 1 --save-workload w.jsonl --rate 4 -n 300
    python3 loadgen.py --url ... --workload w.jsonl --rate 4      # replay the SAME requests
    python3 loadgen.py --selftest      # starts engine.py in-process and checks its behaviour

Open loop: requests arrive on a Poisson schedule whether or not earlier ones finished, like real
users. Closed loop: a fixed number of clients each send the next request only after the last
one finished, so a slow server silently receives less load ("coordinated omission"). Use open
loop to measure latency under a given arrival rate.

Workload: by default prompts are 20-200 words and outputs 16-128 tokens (seeded). For engine
comparisons use --input-len/--output-len for fixed lengths and --token-ids, which sends the
prompt as a list of token ids so its length is exact in tokens on every OpenAI-style server
(text prompts are re-tokenized differently by each server). --save-workload writes the exact
requests to JSONL and --workload replays them, so every engine sees identical requests.

Counting: in OpenAI mode the client asks for usage in the stream and counts output tokens from
the server's `usage.completion_tokens`; if a server does not send usage it falls back to
counting non-empty chunks and says so. A request counts as successful only if the stream ends
with `data: [DONE]`; a stream that stops early is reported as truncated. HTTP chunked transfer
encoding and SSE events split or combined across reads are handled.

Reports TTFT (to the first non-empty chunk), TPOT ((last - first chunk) / (tokens - 1)),
the mean gap between chunks (separately: some servers send several tokens per chunk),
end-to-end latency percentiles, throughput and goodput: requests per second that met the SLO.
"""
import argparse
import asyncio
import json
import random
import time
from urllib.parse import urlparse


# ---------------------------------------------------------------- protocol pieces (pure, tested)
def parse_head(head):
    """Status code and lower-cased headers from an HTTP response head."""
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for l in lines[1:]:
        if ":" in l:
            k, v = l.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status, headers


class ChunkedDecoder:
    """Incremental decoder for HTTP/1.1 `Transfer-Encoding: chunked` bodies."""

    def __init__(self):
        self.buf = b""
        self.state = "size"       # "size", "data" or "crlf"
        self.need = 0             # bytes left in the current chunk
        self.finished = False

    def feed(self, data):
        self.buf += data
        out = []
        while not self.finished:
            if self.state == "size":
                i = self.buf.find(b"\r\n")
                if i < 0:
                    break
                size = int(self.buf[:i].split(b";")[0].strip() or b"0", 16)
                self.buf = self.buf[i + 2:]
                if size == 0:
                    self.finished = True
                else:
                    self.need, self.state = size, "data"
            elif self.state == "data":
                if not self.buf:
                    break
                take = self.buf[:self.need]
                out.append(take)
                self.buf = self.buf[len(take):]
                self.need -= len(take)
                if self.need == 0:
                    self.state = "crlf"
            else:                                        # the CRLF after each chunk's data
                if len(self.buf) < 2:
                    break
                self.buf, self.state = self.buf[2:], "size"
        return b"".join(out)


class SSEParser:
    """Incremental Server-Sent Events parser: yields (event_type, data) per complete event."""

    def __init__(self):
        self.buf = ""

    def feed(self, data):
        self.buf += data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
        self.buf = self.buf.replace("\r\n", "\n").replace("\r", "\n")
        events = []
        while "\n\n" in self.buf:
            block, self.buf = self.buf.split("\n\n", 1)
            etype, datas = "message", []
            for line in block.split("\n"):
                if not line or line.startswith(":"):
                    continue                             # comment / keep-alive
                field, _, value = line.partition(":")
                value = value[1:] if value.startswith(" ") else value
                if field == "event":
                    etype = value
                elif field == "data":
                    datas.append(value)
            if datas:
                events.append((etype, "\n".join(datas)))
        return events


def interpret(events, api, state):
    """Apply parsed events to a result `state`; returns True when the stream is finished."""
    for etype, data in events:
        now = time.monotonic()
        if etype == "error":
            state["error"] = data
            return True
        if data.strip() == "[DONE]":
            state["done"] = True
            return True
        if api == "native":
            text = data.strip()
        else:
            try:
                obj = json.loads(data)
            except ValueError:
                state["error"] = "bad JSON chunk: %r" % data[:60]
                return True
            if obj.get("error"):
                state["error"] = str(obj["error"])
                return True
            usage = obj.get("usage")
            if usage and usage.get("completion_tokens") is not None:
                state["usage"] = int(usage["completion_tokens"])
            choices = obj.get("choices") or []
            text = choices[0].get("text", "") if choices else ""
        if text:                                         # empty chunks (role, usage) are not tokens
            state["times"].append(now)
            state["tokens"].append(int(text) if api == "native" else text)
    return False


# ---------------------------------------------------------------- one request
async def one_request(host, port, prompt, max_tokens, extra=None, close_after=None, api="native", model=None):
    """POST /generate (native) or /v1/completions (OpenAI-style, used by vLLM and llama.cpp's
    server) and read the SSE stream. Returns a result dict with ok, tokens, n_out, ttft, tpot."""
    t0 = time.monotonic()
    reader, writer = await asyncio.open_connection(host, port)
    payload = dict(prompt=prompt, max_tokens=max_tokens, **(extra or {}))
    path = b"/generate"
    if api == "openai":
        path = b"/v1/completions"
        payload.update(stream=True, ignore_eos=True, stream_options={"include_usage": True})
        if model:
            payload["model"] = model
    body = json.dumps(payload).encode()
    writer.write(b"POST " + path + b" HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                 b"Connection: close\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    await writer.drain()
    state = dict(times=[], tokens=[], done=False, error=None, usage=None, stopped=False)
    try:
        status, headers = parse_head(await reader.readuntil(b"\r\n\r\n"))
    except (asyncio.IncompleteReadError, ValueError, IndexError):
        status, headers = 0, {}
        state["error"] = "bad or missing HTTP response head"
    if status == 200:
        dechunk = ChunkedDecoder() if headers.get("transfer-encoding", "").lower() == "chunked" else None
        sse = SSEParser()
        while True:
            data = await reader.read(65536)
            if not data:
                break
            if dechunk:
                data = dechunk.feed(data)
            if interpret(sse.feed(data), api, state):
                break
            if close_after is not None and len(state["tokens"]) >= close_after:
                state["stopped"] = True                  # simulate a user who goes away
                break
    elif status:
        state["error"] = "HTTP %d" % status
    writer.close()
    end = time.monotonic()
    if status == 200 and not state["done"] and not state["stopped"] and not state["error"]:
        state["error"] = "stream ended without [DONE] (truncated)"
    n_out = state["usage"] if state["usage"] is not None else len(state["tokens"])
    r = dict(status=status, ok=status == 200 and state["done"] and not state["error"],
             error=state["error"], tokens=state["tokens"], chunks=len(state["times"]), n_out=n_out,
             counted_by="usage" if state["usage"] is not None else "chunks", e2e=end - t0)
    times = state["times"]
    if times:
        r["ttft"] = times[0] - t0
        r["tpot"] = (times[-1] - times[0]) / (n_out - 1) if n_out > 1 else 0.0
        r["chunk_gap"] = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 0.0
    return r


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")


def summarize(results, wall, slo_ttft, slo_tpot):
    ok = [r for r in results if r["ok"] and "ttft" in r]
    failed = [r for r in results if r["status"] == 200 and not r["ok"]]
    print("requests %d, ok %d, rejected (429) %d, other HTTP errors %d, failed or truncated streams %d, wall %.2f s"
          % (len(results), len(ok), sum(r["status"] == 429 for r in results),
             sum(r["status"] not in (200, 429) for r in results), len(failed), wall))
    for key in ("ttft", "tpot", "chunk_gap", "e2e"):
        xs = [r[key] for r in ok if key in r]
        print("  %-9s p50 %7.1f ms  p90 %7.1f ms  p99 %7.1f ms" % (key.upper(), 1e3 * pct(xs, 50), 1e3 * pct(xs, 90), 1e3 * pct(xs, 99)))
    toks = sum(r["n_out"] for r in ok)
    by = sorted({r["counted_by"] for r in ok}) or ["-"]
    good = [r for r in ok if r["ttft"] <= slo_ttft and r["tpot"] <= slo_tpot]
    print("  throughput %.1f req/s, %.0f output tok/s (counted by %s); goodput %.1f req/s (TTFT <= %.0f ms and TPOT <= %.0f ms)"
          % (len(ok) / wall, toks / wall, "/".join(by), len(good) / wall, slo_ttft * 1e3, slo_tpot * 1e3))
    return ok


# ---------------------------------------------------------------- workloads
def make_workload(n, seed=0, input_len=None, output_len=None, prompt_words=(20, 200), out=(16, 128),
                  token_ids=False, vocab=(1000, 30000)):
    """A list of {"prompt", "max_tokens"} jobs, reproducible from the seed."""
    rng = random.Random(seed)
    jobs = []
    for _ in range(n):
        k = input_len or rng.randint(*prompt_words)
        m = output_len or rng.randint(*out)
        if token_ids:
            prompt = [rng.randint(*vocab) for _ in range(k)]
        else:
            prompt = " ".join("w%d" % rng.randint(0, 999) for _ in range(k))
        jobs.append(dict(prompt=prompt, max_tokens=m))
    return jobs


def save_workload(jobs, path):
    with open(path, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")


def load_workload(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


async def run_load(host, port, n=None, rate=None, concurrency=None, seed=0, api="native", model=None, jobs=None, **wl):
    jobs = jobs if jobs is not None else make_workload(n, seed=seed, **wl)
    rng = random.Random(seed + 1)                             # arrival times, independent of lengths
    t0 = time.monotonic()
    if rate:                                                  # open loop
        tasks, t = [], 0.0
        for j in jobs:
            t += rng.expovariate(rate)
            delay = t - (time.monotonic() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.ensure_future(one_request(host, port, j["prompt"], j["max_tokens"], api=api, model=model)))
        results = await asyncio.gather(*tasks)
    else:                                                     # closed loop
        queue = list(reversed(jobs))
        results = []

        async def client():
            while queue:
                j = queue.pop()
                results.append(await one_request(host, port, j["prompt"], j["max_tokens"], api=api, model=model))
        await asyncio.gather(*[client() for _ in range(concurrency)])
    return results, time.monotonic() - t0


# ---------------------------------------------------------------- self-test against engine.py
async def selftest():
    import engine as eng
    port = None

    async def fresh(**kw):
        # port 0: the OS picks a free port, so parallel or repeated runs never hit EADDRINUSE
        nonlocal port
        e, server, task = await eng.serve(0, **kw)
        port = server.sockets[0].getsockname()[1]
        return e, server, task

    async def stop(server, task):
        server.close()
        await server.wait_closed()
        task.cancel()

    # 1. streaming, max_tokens, determinism, batch invariance
    e, server, task = await fresh()
    alone = await one_request("127.0.0.1", port, "the quick brown fox", 12)
    assert alone["ok"] and len(alone["tokens"]) == 12
    batch = await asyncio.gather(*[one_request("127.0.0.1", port, "the quick brown fox", 12) for _ in range(8)],
                                 *[one_request("127.0.0.1", port, "other prompt %d" % i, 30) for i in range(8)])
    assert all(b["tokens"] == alone["tokens"] for b in batch[:8]), "output depends on batch"
    print("streaming, max_tokens and batch invariance: PASS")

    # 2. stop condition
    r = await one_request("127.0.0.1", port, "stop early please", 50, extra=dict(stop_after=5))
    assert r["ok"] and len(r["tokens"]) == 5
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

    # 5. a request that can never fit is rejected with 400 before streaming
    r = await one_request("127.0.0.1", port, "x", 10 ** 6)
    assert r["status"] == 400 and not r["ok"], r
    print("oversize request rejected with 400: PASS")
    await stop(server, task)

    # 6. preemption under KV pressure keeps outputs identical
    e, server, task = await fresh(num_blocks=24, block_size=16)
    ref = await one_request("127.0.0.1", port, "pressure test prompt", 100)
    rs = await asyncio.gather(*[one_request("127.0.0.1", port, "pressure test prompt", 100) for _ in range(4)])
    assert e.m["preemptions_total"] > 0, "expected preemptions"
    assert all(r["ok"] and r["tokens"] == ref["tokens"] for r in rs)
    print("preemption (%d times) with recompute keeps outputs identical: PASS" % e.m["preemptions_total"])
    await stop(server, task)

    # 7. backpressure: a tiny queue rejects excess load with 429
    e, server, task = await fresh(max_batch=2, max_queue=4)
    rs = await asyncio.gather(*[one_request("127.0.0.1", port, "x", 50) for _ in range(20)])
    rejected = sum(r["status"] == 429 for r in rs)
    assert rejected > 0 and all(r["ok"] and len(r["tokens"]) == 50 for r in rs if r["status"] == 200)
    print("backpressure: %d of 20 requests rejected with 429, the rest completed: PASS" % rejected)
    await stop(server, task)

    # 8. the OpenAI-style endpoint streams the same tokens and reports usage
    e, server, task = await fresh()
    r = await one_request("127.0.0.1", port, "the quick brown fox", 12, api="openai")
    assert r["ok"] and r["tokens"] == ["t%d " % t for t in alone["tokens"]], r
    assert r["counted_by"] == "usage" and r["n_out"] == 12, r
    print("OpenAI-style /v1/completions streaming with usage: PASS")

    # 9. fixed-length, seeded workloads replay identically
    a = make_workload(5, seed=7, input_len=32, output_len=8)
    b = make_workload(5, seed=7, input_len=32, output_len=8)
    assert a == b and all(len(j["prompt"].split()) == 32 and j["max_tokens"] == 8 for j in a)
    print("seeded fixed-length workload is reproducible: PASS")

    # 10. open-loop load at two rates: latency rises with load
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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input-len", type=int, help="fixed prompt length (words, or token ids with --token-ids)")
    ap.add_argument("--output-len", type=int, help="fixed max_tokens (with ignore_eos in OpenAI mode)")
    ap.add_argument("--token-ids", action="store_true", help="send prompts as token-id lists (OpenAI mode)")
    ap.add_argument("--save-workload", help="write the generated requests to this JSONL file")
    ap.add_argument("--workload", help="replay requests from this JSONL file")
    ap.add_argument("--slo-ttft-ms", type=float, default=500)
    ap.add_argument("--slo-tpot-ms", type=float, default=50)
    ap.add_argument("--api", choices=["native", "openai"], default="native")
    ap.add_argument("--model", help="model name to send in OpenAI mode (vLLM requires it)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        asyncio.run(selftest())
        return
    if a.token_ids and a.api != "openai":
        ap.error("--token-ids needs --api openai")
    jobs = load_workload(a.workload) if a.workload else make_workload(
        a.n, seed=a.seed, input_len=a.input_len, output_len=a.output_len, token_ids=a.token_ids)
    if a.save_workload:
        save_workload(jobs, a.save_workload)
    u = urlparse(a.url)
    if not (a.rate or a.concurrency):
        ap.error("give --rate (open loop) or --concurrency (closed loop)")
    results, wall = asyncio.run(run_load(u.hostname, u.port or 80, rate=a.rate, concurrency=a.concurrency,
                                         seed=a.seed, api=a.api, model=a.model, jobs=jobs))
    summarize(results, wall, a.slo_ttft_ms / 1e3, a.slo_tpot_ms / 1e3)


if __name__ == "__main__":
    main()
