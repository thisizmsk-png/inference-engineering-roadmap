"""async_server.py - why a server must never block its event loop (stdlib asyncio, MIT).

A TCP server answers each request after a simulated 50 ms "model call". With `await
asyncio.sleep` the event loop serves other connections while one waits; with a blocking
`time.sleep` every request waits for all earlier ones. 100 concurrent clients show the gap.
Run: python3 async_server.py
"""
import asyncio
import time

DELAY = 0.05


async def handle(reader, writer, blocking):
    data = await reader.readline()
    if blocking:
        time.sleep(DELAY)            # blocks the whole event loop
    else:
        await asyncio.sleep(DELAY)   # yields to other connections while waiting
    writer.write(data.upper())
    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def client(port, i):
    t0 = time.perf_counter()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"hello %d\n" % i)
    await writer.drain()
    await reader.readline()
    writer.close()
    await writer.wait_closed()
    return time.perf_counter() - t0


async def trial(blocking, n=100):
    server = await asyncio.start_server(lambda r, w: handle(r, w, blocking), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    t0 = time.perf_counter()
    lat = sorted(await asyncio.gather(*(client(port, i) for i in range(n))))
    total = time.perf_counter() - t0
    server.close()
    await server.wait_closed()
    print("%-9s %d clients: total %.2f s, p50 %.0f ms, p99 %.0f ms" % (
        "blocking" if blocking else "async", n, total, 1e3 * lat[n // 2], 1e3 * lat[int(n * 0.99) - 1]))
    return total


if __name__ == "__main__":
    t_async = asyncio.run(trial(blocking=False))
    t_block = asyncio.run(trial(blocking=True))
    # Blocking serialises the 100 sleeps (>= 5 s); async overlaps them. A 2x margin survives a busy CI box.
    assert t_block >= 100 * DELAY * 0.9, "blocking run finished too fast: were the sleeps overlapped?"
    assert t_async < t_block / 2, "async server was not faster than the blocking one"
    print("async_server: all checks passed")
