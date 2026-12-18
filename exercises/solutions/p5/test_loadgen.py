"""Protocol tests for loadgen.py (red-team fixes). Stdlib only.

Run:  python3 -m unittest test_loadgen -v      (from this directory)
"""
import asyncio
import json
import unittest

import loadgen as L


def chunk(obj_or_text):
    data = obj_or_text if isinstance(obj_or_text, str) else json.dumps(obj_or_text)
    return "data: %s\n\n" % data


def text_chunk(t):
    return chunk({"choices": [{"index": 0, "text": t}]})


class ParserTest(unittest.TestCase):
    def test_combined_events_in_one_read(self):
        events = L.SSEParser().feed((text_chunk("a") + text_chunk("b") + chunk("[DONE]")).encode())
        self.assertEqual([d for _, d in events][-1], "[DONE]")
        self.assertEqual(len(events), 3)

    def test_event_split_across_reads(self):
        p = L.SSEParser()
        raw = text_chunk("hello").encode()
        self.assertEqual(p.feed(raw[:7]), [])
        self.assertEqual(p.feed(raw[7:-1]), [])
        events = p.feed(raw[-1:])
        self.assertEqual(json.loads(events[0][1])["choices"][0]["text"], "hello")

    def test_crlf_comments_and_event_types(self):
        raw = b": keep-alive\r\n\r\nevent: error\r\ndata: {\"error\": \"x\"}\r\n\r\n"
        self.assertEqual(L.SSEParser().feed(raw), [("error", '{"error": "x"}')])

    def test_utf8_character_split_across_reads(self):
        raw = ("data: " + json.dumps({"choices": [{"text": "€"}]}, ensure_ascii=False) + "\n\n").encode()
        p = L.SSEParser()
        cut = raw.index("€".encode()) + 1
        # the parser decodes per read, so a split multi-byte character must not break the event
        events = p.feed(raw[:cut]) + p.feed(raw[cut:])
        self.assertEqual(len(events), 1)

    def test_empty_chunks_are_not_tokens_and_usage_counts(self):
        st = dict(times=[], tokens=[], done=False, error=None, usage=None)
        events = L.SSEParser().feed((text_chunk("") + text_chunk("a") + text_chunk("bc")
                                     + chunk({"choices": [], "usage": {"completion_tokens": 3}})
                                     + chunk("[DONE]")).encode())
        self.assertTrue(L.interpret(events, "openai", st))
        self.assertEqual(st["tokens"], ["a", "bc"])
        self.assertEqual(st["usage"], 3)
        self.assertTrue(st["done"])

    def test_chunked_transfer_encoding(self):
        body = text_chunk("x") + chunk("[DONE]")
        raw = b"".join(b"%x\r\n%s\r\n" % (len(p), p) for p in (body[:5].encode(), body[5:].encode())) + b"0\r\n\r\n"
        for split in range(1, len(raw)):
            d = L.ChunkedDecoder()
            self.assertEqual(d.feed(raw[:split]) + d.feed(raw[split:]), body.encode(), split)
            self.assertTrue(d.finished)


class FakeServerTest(unittest.IsolatedAsyncioTestCase):
    async def serve(self, payload, chunked=False, pause=0.0):
        async def handler(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            head += b"Transfer-Encoding: chunked\r\n\r\n" if chunked else b"\r\n"
            writer.write(head)
            for part in payload:
                data = part.encode()
                writer.write(b"%x\r\n%s\r\n" % (len(data), data) if chunked else data)
                await writer.drain()
                await asyncio.sleep(pause)
            if chunked:
                writer.write(b"0\r\n\r\n")
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        self.addAsyncCleanup(self._close, server)
        return server.sockets[0].getsockname()[1]

    @staticmethod
    async def _close(server):
        server.close()
        await server.wait_closed()

    async def test_truncated_stream_is_a_failure(self):
        port = await self.serve([text_chunk("a"), text_chunk("b")])    # no [DONE]
        r = await L.one_request("127.0.0.1", port, "p", 4, api="openai")
        self.assertFalse(r["ok"])
        self.assertIn("truncated", r["error"])

    async def test_complete_stream_split_and_chunked(self):
        body = text_chunk("a") + text_chunk("") + text_chunk("b") + chunk(
            {"choices": [], "usage": {"completion_tokens": 2}}) + chunk("[DONE]")
        parts = [body[i:i + 9] for i in range(0, len(body), 9)]        # events split everywhere
        port = await self.serve(parts, chunked=True, pause=0.001)
        r = await L.one_request("127.0.0.1", port, "p", 2, api="openai")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["tokens"], ["a", "b"])
        self.assertEqual((r["n_out"], r["counted_by"], r["chunks"]), (2, "usage", 2))

    async def test_error_event_is_a_failure(self):
        port = await self.serve(['event: error\ndata: {"error": "kv"}\n\n'])
        r = await L.one_request("127.0.0.1", port, "p", 2)
        self.assertFalse(r["ok"])
        self.assertIn("kv", r["error"])


if __name__ == "__main__":
    unittest.main()
