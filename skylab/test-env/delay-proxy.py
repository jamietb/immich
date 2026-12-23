#!/usr/bin/env python3
"""The test server as a phone on a network sees it: further away, and through a thinner line.

    python3 delay-proxy.py [--listen 2291] [--target 2283] [--delay-ms 60] [--kbps 0]

Listens on the loopback address only and forwards every connection, unchanged, to the
disposable test server on the same machine. Every piece of data is held back for
`--delay-ms` in each direction, so that a request and its answer take twice that longer (and
a new connection one round more, as it does on a network). With `--kbps` the answers also
come no faster than that many kilobits a second in all, as on a slow line.

A server on the same Mac answers in a few milliseconds whatever it is asked. What a search
costs a person is the number of times the app has to wait for an answer before it can ask
the next thing, and how much has to come down the line; this makes both count.

    SKYLAB_E2E_VIA=http://127.0.0.1:2291 flutter test test/skylab/e2e/relevance_quality_test.dart

Nothing is stored and nothing is logged.
"""

import argparse
import asyncio
import time


class Line:
    """What all connections share: the answers come down one line."""

    def __init__(self, bytes_per_second: float):
        self.rate = bytes_per_second
        self.free_at = 0.0

    def book(self, size: int, not_before: float) -> float:
        """When a piece of `size` bytes that is ready at `not_before` has come through."""
        if self.rate <= 0:
            return not_before
        start = max(not_before, self.free_at)
        self.free_at = start + size / self.rate
        return self.free_at


async def carry(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, delay: float, line: Line | None) -> None:
    held: asyncio.Queue = asyncio.Queue()

    async def take() -> None:
        try:
            # Small pieces, so that a thin line lets several answers through side by side.
            while data := await reader.read(4096):
                held.put_nowait((time.monotonic() + delay, data))
        except (ConnectionError, asyncio.CancelledError):
            pass
        held.put_nowait(None)

    taking = asyncio.ensure_future(take())
    try:
        while (piece := await held.get()) is not None:
            due, data = piece
            if line is not None:
                due = line.book(len(data), due)
            wait = due - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        taking.cancel()
        writer.close()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--listen", type=int, default=2291)
    parser.add_argument("--target", type=int, default=2283)
    parser.add_argument("--delay-ms", type=float, default=60, help="held back in each direction (a round trip is twice this)")
    parser.add_argument("--kbps", type=float, default=0, help="kilobits a second for the answers, all connections together; 0: no limit")
    args = parser.parse_args()
    delay = args.delay_ms / 1000
    line = Line(args.kbps * 1000 / 8) if args.kbps > 0 else None

    async def connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            # The handshake of a connection is a round trip of its own.
            await asyncio.sleep(2 * delay)
            up_reader, up_writer = await asyncio.open_connection("127.0.0.1", args.target)
        except OSError:
            writer.close()
            return
        await asyncio.gather(carry(reader, up_writer, delay, None), carry(up_reader, writer, delay, line))

    server = await asyncio.start_server(connection, "127.0.0.1", args.listen)
    print(f"127.0.0.1:{args.listen} -> 127.0.0.1:{args.target}, {args.delay_ms:g} ms each way"
          + (f", answers at {args.kbps:g} kbit/s" if line else ""), flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
