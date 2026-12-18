"""Scheduler and KV-cache tests for engine.py (red-team fixes). Stdlib only.

Run:  python3 -m unittest test_engine -v      (from this directory)

Each test runs the engine loop in-process with a tiny KV pool and checks that the loop
survives, that blocks are not leaked and that a control request still finishes in time.
"""
import asyncio
import json
import unittest

import engine as E
from block_manager import BlockManager, OutOfBlocks

TIMEOUT = 5.0


def words(n, base="w"):
    return " ".join("%s%d" % (base, i) for i in range(n))


async def collect(req):
    """All streamed tokens of a request; raises on timeout."""
    out = []
    while True:
        tok = await asyncio.wait_for(req.queue.get(), TIMEOUT)
        if tok is None:
            return out
        out.append(tok)


class EngineTest(unittest.IsolatedAsyncioTestCase):
    async def start(self, **kw):
        eng = E.Engine(**kw)
        task = asyncio.ensure_future(eng.run())
        self.addAsyncCleanup(self._stop, task)
        return eng, task

    @staticmethod
    async def _stop(task):
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def run_one(self, eng, prompt, max_tokens):
        req = E.Request(prompt, max_tokens)
        self.assertEqual(eng.submit(req), "ok")
        return req, await collect(req)

    async def reference(self, prompt, max_tokens):
        """Output of the same request on a fresh engine with prefix caching off."""
        eng, _ = await self.start(num_blocks=256, block_size=4)
        eng.bm = BlockManager(256, 4, enable_prefix_cache=False)
        return (await self.run_one(eng, prompt, max_tokens))[1]

    # ---------------------------------------------------------------- finding 1
    async def test_red_team_reproduction_one_block(self):
        eng, task = await self.start(num_blocks=1, block_size=4)
        five = E.Request(words(5), 1)                 # 5 prompt tokens > 4 slots
        four = E.Request(words(4), 1)                 # 4 + 1 output = 5 > 4 slots
        self.assertEqual(eng.submit(five), "invalid")
        self.assertEqual(eng.submit(four), "invalid")
        self.assertIn("KV blocks", four.error)
        _, out = await self.run_one(eng, "hello", 1)  # control
        self.assertEqual(len(out), 1)
        self.assertFalse(task.done())
        self.assertEqual(eng.bm.num_free(), 1)

    async def test_capacity_boundaries(self):
        eng, task = await self.start(num_blocks=2, block_size=4)   # 8 positions
        _, out = await self.run_one(eng, words(4), 4)             # exactly 8: accepted
        self.assertEqual(len(out), 4)
        self.assertEqual(eng.submit(E.Request(words(4), 5)), "invalid")   # 9: rejected
        self.assertEqual(eng.submit(E.Request(words(3), 0)), "invalid")   # nothing to generate
        _, out = await self.run_one(eng, "control", 2)
        self.assertEqual(len(out), 2)
        self.assertFalse(task.done())
        self.assertEqual(eng.bm.num_free(), 2)

    async def test_http_rejects_oversize_before_streaming(self):
        eng = E.Engine(num_blocks=1, block_size=4)
        server = await asyncio.start_server(lambda r, w: E.handle(eng, r, w), "127.0.0.1", 0)
        self.addAsyncCleanup(self._close, server)
        port = server.sockets[0].getsockname()[1]
        body = json.dumps({"prompt": words(5), "max_tokens": 1}).encode()
        r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(b"POST /generate HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        await w.drain()
        resp = await asyncio.wait_for(r.read(), TIMEOUT)
        w.close()
        self.assertTrue(resp.startswith(b"HTTP/1.1 400"), resp[:40])
        self.assertIn(b"KV blocks", resp)

    @staticmethod
    async def _close(server):
        server.close()
        await server.wait_closed()

    async def test_unexpected_allocation_failure_is_isolated(self):
        eng, task = await self.start(num_blocks=8, block_size=4)
        victim = E.Request(words(3), 4)
        real_append = eng.bm.append_token

        def flaky(sid, tok):
            if sid == victim.id:
                raise OutOfBlocks()                   # e.g. an accounting bug elsewhere
            return real_append(sid, tok)

        eng.bm.append_token = flaky
        self.assertEqual(eng.submit(victim), "ok")
        out = await collect(victim)
        self.assertEqual(out, [])
        self.assertIn("does not fit", victim.error)
        self.assertEqual(eng.m["requests_failed_total"], 1)
        eng.bm.append_token = real_append
        _, out = await self.run_one(eng, "control", 3)
        self.assertEqual(len(out), 3)
        self.assertFalse(task.done())
        self.assertEqual(eng.bm.num_free(), 8)        # the victim's blocks were freed

    # ---------------------------------------------------------------- finding 3
    async def test_concurrent_identical_prompts_do_not_share_uncomputed_kv(self):
        prompt = words(8)
        want = await self.reference(prompt, 6)
        eng, _ = await self.start(num_blocks=64, block_size=4, prefill_chunk=1)
        a, b = E.Request(prompt, 6), E.Request(prompt, 6)
        self.assertEqual(eng.submit(a), "ok")
        self.assertEqual(eng.submit(b), "ok")
        out_a, out_b = await asyncio.gather(collect(a), collect(b))
        self.assertEqual(out_a, want)
        self.assertEqual(out_b, want)
        self.assertEqual(eng.m["prefix_cache_hit_tokens_total"], 0)   # neither could reuse the other
        eng.bm.check_invariants()
        _, out_c = await self.run_one(eng, prompt, 6)                  # now the KV exists
        self.assertEqual(out_c, want)
        self.assertEqual(eng.m["prefix_cache_hit_tokens_total"], 8)

    async def test_cancel_mid_prefill_publishes_only_computed_blocks(self):
        prompt = words(12)
        want = await self.reference(prompt, 4)
        eng, _ = await self.start(num_blocks=64, block_size=4, prefill_chunk=1)
        req = E.Request(prompt, 4)
        self.assertEqual(eng.submit(req), "ok")
        for _ in range(200):                          # wait until part of the prompt is done
            if eng.bm.done.get(req.id, 0) >= 6:
                break
            await asyncio.sleep(0.005)
        self.assertLess(eng.bm.done[req.id], 12)
        req.cancelled = True
        eng.wake.set()
        self.assertEqual(await collect(req), [])
        eng.bm.check_invariants()
        self.assertLessEqual(len(eng.bm.cached), 2)   # at most the fully computed blocks
        retry, out = await self.run_one(eng, prompt, 4)
        self.assertEqual(out, want)                   # reused KV gave the same answer
        eng.bm.check_invariants()


if __name__ == "__main__":
    unittest.main()
