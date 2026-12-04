#!/usr/bin/env python3
"""Counts the HTTP requests an app sends to the test server.

    python3 count-proxy.py [--listen 2290] [--target 2283]

Listens on the loopback address only and forwards everything, unchanged, to the
disposable test server on the same machine. Point the app at
http://127.0.0.1:2290 instead of http://127.0.0.1:2283 and ask

    GET /__count          requests since the last call, by method and path
    GET /__count?keep=1   the same, without starting a new count

IDs in paths are replaced by ":id" and query strings are dropped, so that the
counts group by kind of request. Nothing is stored and nothing is logged.
Used by the performance probe (mobile/integration_test/skylab/perf_ui_test.dart).
"""

import argparse
import asyncio
import json
import re
from collections import Counter

ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
counts: Counter = Counter()


async def pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()


async def read_head(reader: asyncio.StreamReader) -> bytes:
    try:
        return await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
        return b""


async def forward_exactly(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, length: int) -> None:
    while length > 0:
        data = await reader.read(min(65536, length))
        if not data:
            raise ConnectionError("client closed inside a body")
        writer.write(data)
        length -= len(data)
    await writer.drain()


async def forward_chunked(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while True:
        line = await reader.readline()
        writer.write(line)
        size = int(line.split(b";")[0].strip() or b"0", 16)
        if size == 0:
            # Trailers, then the empty line that ends the body.
            while (trailer := await reader.readline()) not in (b"\r\n", b""):
                writer.write(trailer)
            writer.write(b"\r\n")
            await writer.drain()
            return
        await forward_exactly(reader, writer, size + 2)


async def handle(client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter, target: int) -> None:
    upstream_writer = None
    back = None
    try:
        while head := await read_head(client_reader):
            lines = head.decode("latin-1").split("\r\n")
            method, _, rest = lines[0].partition(" ")
            path = rest.rsplit(" ", 1)[0]
            headers = {}
            for line in lines[1:]:
                name, _, value = line.partition(":")
                headers[name.strip().lower()] = value.strip()

            if path.startswith("/__count"):
                body = json.dumps({"total": sum(counts.values()), "requests": dict(sorted(counts.items()))}).encode()
                if "keep=1" not in path:
                    counts.clear()
                client_writer.write(
                    b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\n"
                    + f"content-length: {len(body)}\r\n\r\n".encode()
                    + body
                )
                await client_writer.drain()
                return

            counts[f"{method} {ID.sub(':id', path.split('?')[0])}"] += 1
            if upstream_writer is None:
                upstream_reader, upstream_writer = await asyncio.open_connection("127.0.0.1", target)
                back = asyncio.create_task(pump(upstream_reader, client_writer))
            upstream_writer.write(head)

            if "upgrade" in headers.get("connection", "").lower():
                # A WebSocket from here on: no more requests to read on this connection.
                await pump(client_reader, upstream_writer)
                return
            if "chunked" in headers.get("transfer-encoding", "").lower():
                await forward_chunked(client_reader, upstream_writer)
            else:
                await forward_exactly(client_reader, upstream_writer, int(headers.get("content-length", "0")))
    except (ConnectionError, ValueError, OSError):
        pass
    finally:
        if upstream_writer is not None:
            upstream_writer.close()
        if back is not None:
            # Let the answer that is under way finish, then close.
            try:
                await asyncio.wait_for(back, timeout=30)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                back.cancel()
        client_writer.close()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--listen", type=int, default=2290)
    parser.add_argument("--target", type=int, default=2283)
    args = parser.parse_args()
    server = await asyncio.start_server(
        lambda reader, writer: handle(reader, writer, args.target), "127.0.0.1", args.listen, limit=1 << 20
    )
    print(f"counting requests on http://127.0.0.1:{args.listen} -> http://127.0.0.1:{args.target}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
