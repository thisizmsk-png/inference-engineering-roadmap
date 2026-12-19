"""A toy LLM serving engine (P5 reference). Python 3 standard library only.

    python3 engine.py --port 8000              # then: python3 loadgen.py --url http://127.0.0.1:8000
    curl -N -d '{"prompt": "hello world", "max_tokens": 8}' http://127.0.0.1:8000/generate

The model sits behind the backend interface in backend.py (logits(context), next_token(context)).
The default backend is a mock hash; `--backend tiny` uses TinyLM, a deterministic model with real
logits over the whole context. Either way each iteration sleeps for the time a real GPU step would
take (T0 + T1 * batch for decode, TP per prefill token). Everything else is real serving logic:

- HTTP/1.1 with Server-Sent Events streaming (Day 130); POST /generate, and POST /v1/completions
  with OpenAI-style chunks so the same client can drive vLLM and llama.cpp's server (Day 151)
- continuous batching: requests join and leave the running batch every iteration (Day 135)
- paged KV cache via BlockManager, with preemption by recompute when blocks run out (Day 139)
- prefix caching: prompt blocks already in cache skip prefill (Day 141); a block is published
  to the cache only after the iteration that computes its KV, and the mock model reads its
  context back through the block table, so a bad cache entry changes the output
- admission control: a request whose prompt plus max_tokens can never fit in the KV pool is
  rejected with 400 before streaming starts, and an unexpected allocation failure fails only
  that request (Day 139)
- chunked prefill: at most PREFILL_CHUNK prompt tokens per iteration, so long prompts do not
  stall everyone else's decode (Day 142)
- stop conditions: max_tokens and a stop token (Day 143)
- metrics at /metrics in Prometheus text format (Day 144)
- cancellation when the client disconnects, and backpressure: 429 when the queue is full (Day 145)
"""
import argparse
import asyncio
import json
import time
import zlib

from backend import BACKENDS, MockBackend
from block_manager import BlockManager, KVError, OutOfBlocks

T0, T1, TP = 0.008, 0.0003, 0.00002     # seconds: per iteration, per running sequence, per prefill token
STOP_TOKEN = 0


def tokenize(text):
    return [zlib.crc32(w.encode()) % 50000 + 1 for w in text.split()] or [1]


def mock_next_token(seq_tokens):
    return MockBackend().next_token(seq_tokens)   # kept for older callers


class Request:
    _next = 0

    def __init__(self, prompt, max_tokens, stop_after=None, tenant=None):
        Request._next += 1
        self.id = Request._next
        if isinstance(prompt, list):        # token ids (OpenAI-style), used for exact lengths
            self.prompt = [int(t) % 50000 + 1 for t in prompt] or [1]
        else:
            self.prompt = tokenize(prompt)
        self.max_tokens = max_tokens
        self.tenant = tenant                # prefix-cache namespace; set it from the authenticated
                                            # caller, never from the request body
        self.stop_after = stop_after        # test hook: emit STOP_TOKEN after this many tokens
        self.out = []
        self.prefilled = 0                  # context tokens whose KV exists
        self.target = 0                     # context tokens that need KV before decoding
        self.queue = asyncio.Queue()        # tokens to stream; None = finished
        self.cancelled = False
        self.error = None                   # set when the engine fails this request
        self.arrived = time.monotonic()
        self.first_token_at = None


class Engine:
    def __init__(self, num_blocks=2048, block_size=16, max_batch=64, max_queue=256, prefill_chunk=512,
                 backend=None):
        self.backend = backend or MockBackend()
        self.bm = BlockManager(num_blocks, block_size)
        self.max_batch, self.max_queue, self.chunk = max_batch, max_queue, prefill_chunk
        self.waiting, self.running = [], []
        self.wake = asyncio.Event()
        self.m = dict(requests_total=0, requests_rejected_total=0, requests_cancelled_total=0,
                      requests_finished_total=0, requests_failed_total=0, requests_invalid_total=0,
                      preemptions_total=0, tokens_generated_total=0,
                      prefill_tokens_total=0, prefix_cache_hit_tokens_total=0, iterations_total=0)
        self.ttft_sum = 0.0

    # ------------------------------------------------------------ admission
    def check(self, req):
        """Return None if the request can ever be served, else the reason it cannot."""
        if req.max_tokens < 1:
            return "max_tokens must be at least 1"
        need = self.bm.blocks_for(len(req.prompt) + req.max_tokens)
        if need > self.bm.num_blocks:
            return "prompt plus max_tokens needs %d KV blocks; the engine has %d" % (need, self.bm.num_blocks)
        return None

    def submit(self, req):
        """'ok', 'invalid' (never servable, HTTP 400) or 'full' (queue full, HTTP 429)."""
        req.error = self.check(req)
        if req.error:
            self.m["requests_invalid_total"] += 1
            return "invalid"
        if len(self.waiting) >= self.max_queue:
            self.m["requests_rejected_total"] += 1
            return "full"
        self.m["requests_total"] += 1
        self.waiting.append(req)
        self.wake.set()
        return "ok"

    def _fail(self, req, reason):
        """Fail one request without stopping the loop: free its blocks and tell its client."""
        req.error = reason
        if req in self.waiting:
            self.waiting.remove(req)
        self._finish(req, cancelled=False, failed=True)

    def _finish(self, req, cancelled=False, failed=False):
        if req in self.running:
            self.running.remove(req)
        if req.id in self.bm.tables:
            self.bm.free_sequence(req.id)
        key = "requests_failed_total" if failed else (
            "requests_cancelled_total" if cancelled else "requests_finished_total")
        self.m[key] += 1
        req.queue.put_nowait(None)

    def _preempt(self):
        """Free the most recently admitted sequence and put it back at the front of the queue.
        Its generated tokens are kept; on re-admission the KV for prompt + output so far is
        recomputed (prefilled again)."""
        victim = self.running.pop()
        self.bm.free_sequence(victim.id)
        victim.prefilled = 0
        self.waiting.insert(0, victim)
        self.m["preemptions_total"] += 1

    # ------------------------------------------------------------ the loop
    async def run(self):
        while True:
            if not self.waiting and not self.running:
                self.wake.clear()
                await self.wake.wait()
            # drop cancelled requests
            for r in [r for r in self.running + self.waiting if r.cancelled]:
                if r in self.waiting:
                    self.waiting.remove(r)
                    self.m["requests_cancelled_total"] += 1
                else:
                    self._finish(r, cancelled=True)
            # admit while there is batch room and KV memory
            while self.waiting and len(self.running) < self.max_batch:
                r = self.waiting[0]
                ctx = r.prompt + r.out            # r.out is non-empty only after a preemption
                try:
                    hit = self.bm.add_sequence(r.id, ctx, namespace=r.tenant)
                except OutOfBlocks:
                    if not self.running:          # nothing to wait for: it can never fit
                        self._fail(r, "does not fit in the KV cache")
                        continue
                    break
                self.waiting.pop(0)
                r.target = len(ctx)
                r.prefilled = min(hit, r.target - 1)  # always compute the last position's logits
                self.m["prefix_cache_hit_tokens_total"] += hit
                self.running.append(r)
            if not self.running:
                await asyncio.sleep(0.001)
                continue
            # one iteration: a chunk of prefill plus one decode token for every prefilled sequence
            # (KV for these positions is written after the sleep, when the iteration is done)
            budget, prefill_tokens = self.chunk, 0
            for r in self.running:
                need = r.target - r.prefilled
                if need > 0 and budget > 0:
                    take = min(need, budget)
                    r.prefilled += take
                    budget -= take
                    prefill_tokens += take
            decoding = [r for r in self.running if r.prefilled == r.target]
            await asyncio.sleep(T0 + T1 * len(decoding) + TP * prefill_tokens)
            self.m["iterations_total"] += 1
            self.m["prefill_tokens_total"] += prefill_tokens
            for r in self.running:                   # the iteration finished: its KV now exists
                self.bm.computed(r.id, r.prefilled)
            now = time.monotonic()
            for r in list(decoding):
                if r not in self.running:
                    continue                         # preempted earlier in this loop
                try:
                    ctx = self.bm.read_kv(r.id, r.target)   # what attention would read
                except KVError as e:
                    self._fail(r, str(e))
                    continue
                tok = self.backend.next_token(ctx)
                if r.stop_after is not None and len(r.out) >= r.stop_after:
                    tok = STOP_TOKEN
                while True:
                    try:
                        self.bm.append_token(r.id, tok)
                        break
                    except OutOfBlocks:
                        if len(self.running) == 1:   # alone and still no room: fail only this one
                            self._fail(r, "does not fit in the KV cache")
                            break
                        self._preempt()
                        if r not in self.running:
                            break
                if r not in self.running:
                    continue
                if tok == STOP_TOKEN:
                    self._finish(r)
                    continue
                r.out.append(tok)
                if r.first_token_at is None:
                    r.first_token_at = now
                    self.ttft_sum += now - r.arrived
                self.m["tokens_generated_total"] += 1
                r.target += 1                        # the new token's KV now exists too
                r.prefilled += 1
                self.bm.computed(r.id, r.prefilled)
                r.queue.put_nowait(tok)
                if len(r.out) >= r.max_tokens:
                    self._finish(r)

    def metrics_text(self):
        lines = ["# TYPE engine_%s counter\nengine_%s %d" % (k, k, v) for k, v in self.m.items()]
        lines.append("engine_queue_depth %d" % len(self.waiting))
        lines.append("engine_running %d" % len(self.running))
        lines.append("engine_kv_blocks_free %d" % self.bm.num_free())
        done = self.m["requests_finished_total"] or 1
        lines.append("engine_ttft_seconds_mean %.6f" % (self.ttft_sum / done))
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- HTTP
async def handle(engine, reader, writer):
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError):
        writer.close()
        return
    lines = head.decode("latin-1").split("\r\n")
    method, path, _ = lines[0].split(" ", 2)
    headers = {l.split(":", 1)[0].lower(): l.split(":", 1)[1].strip() for l in lines[1:] if ":" in l}
    body = await reader.readexactly(int(headers.get("content-length", 0)))

    def respond(code, text, ctype="text/plain"):
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 429: "Too Many Requests"}[code]
        data = text.encode()
        writer.write(b"HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"
                     % (code, reason.encode(), ctype.encode(), len(data)) + data)

    if method == "GET" and path == "/metrics":
        respond(200, engine.metrics_text())
    elif method == "GET" and path == "/health":
        respond(200, "ok\n")
    elif method == "POST" and path in ("/generate", "/v1/completions"):
        openai = path == "/v1/completions"
        try:
            req_json = json.loads(body or b"{}")
            req = Request(req_json.get("prompt", ""), int(req_json.get("max_tokens", 16)), req_json.get("stop_after"))
        except (ValueError, TypeError):
            respond(400, "bad json\n")
            req = None
        status = engine.submit(req) if req is not None else None
        if status == "invalid":
            respond(400, json.dumps({"error": req.error}) + "\n", "application/json")
        elif status == "full":
            respond(429, "queue full, retry later\n")
        elif status == "ok":
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                         b"Connection: close\r\n\r\n")
            try:
                while True:
                    tok = await req.queue.get()
                    if tok is None and req.error:
                        writer.write(b"event: error\ndata: " + json.dumps({"error": req.error}).encode() + b"\n\n")
                        await writer.drain()
                        break                        # no [DONE]: the client must see a failure
                    if tok is None:
                        if openai and (req_json.get("stream_options") or {}).get("include_usage"):
                            usage = {"prompt_tokens": len(req.prompt), "completion_tokens": len(req.out),
                                     "total_tokens": len(req.prompt) + len(req.out)}
                            writer.write(b"data: " + json.dumps({"object": "text_completion", "choices": [],
                                                                 "usage": usage}).encode() + b"\n\n")
                        writer.write(b"data: [DONE]\n\n")
                        await writer.drain()
                        break
                    if openai:   # OpenAI-style completion chunk so standard clients can drive the engine
                        chunk = {"object": "text_completion", "choices": [{"index": 0, "text": "t%d " % tok}]}
                        writer.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    else:
                        writer.write(b"data: %d\n\n" % tok)
                    await writer.drain()            # raises if the client went away
            except (ConnectionError, asyncio.CancelledError):
                req.cancelled = True
                engine.wake.set()
    else:
        respond(404, "not found\n")
    try:
        await writer.drain()
        writer.close()
    except ConnectionError:
        pass


async def serve(port, **kw):
    engine = Engine(**kw)
    server = await asyncio.start_server(lambda r, w: handle(engine, r, w), "127.0.0.1", port)
    loop_task = asyncio.ensure_future(engine.run())
    return engine, server, loop_task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--max-queue", type=int, default=256)
    ap.add_argument("--backend", default="mock", choices=sorted(BACKENDS))
    a = ap.parse_args()

    async def go():
        _, server, task = await serve(a.port, num_blocks=a.num_blocks, max_batch=a.max_batch, max_queue=a.max_queue,
                                      backend=BACKENDS[a.backend]())
        print("serving on http://127.0.0.1:%d (POST /generate, GET /metrics)" % a.port)
        async with server:
            await asyncio.gather(server.serve_forever(), task)

    asyncio.run(go())


if __name__ == "__main__":
    main()
