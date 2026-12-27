#!/usr/bin/env python3
"""Lets a simulator test change the large library on the test server (SL-006).

    python3 big-control.py [--listen 2292]

A test running in the simulator cannot run `big-library.py` itself. This listens on the loopback
address only and does it for the test:

    GET /grow?tier=150k&amount=2000      new assets taken in the last hours
    GET /touch?tier=150k&amount=3000     that many assets change
    GET /remove?tier=150k&amount=500     that many are deleted on the server

and answers with what the account's main timeline must hold afterwards: {"timeline": 131638}.
Pass its address to the probe as SKYLAB_BIG_CONTROL=http://127.0.0.1:2292.
"""

import argparse
import json
import pathlib
import subprocess
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = pathlib.Path(__file__).resolve().parent
COMMANDS = ("grow", "touch", "remove")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - the name http.server asks for
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        command = url.path.strip("/")
        tier = query.get("tier", [""])[0]
        amount = query.get("amount", ["1000"])[0]
        if command not in COMMANDS or not tier.replace("k", "").isdigit() or not amount.isdigit():
            self.send_error(400, "grow, touch or remove, with tier and amount")
            return
        done = subprocess.run([sys.executable, str(HERE / "big-library.py"), command, tier, amount], capture_output=True, text=True)
        if done.returncode != 0:
            self.send_error(500, (done.stderr or done.stdout)[-300:].replace("\n", " "))
            return
        defines = json.loads((HERE / ".state" / f"big-{tier}-defines.json").read_text())
        body = json.dumps({"timeline": int(defines["SKYLAB_BIG_TIMELINE_COUNT"]), "said": done.stdout.strip()}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_) -> None:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--listen", type=int, default=2292)
    port = parser.parse_args().listen
    print(f"changing the large library on request at http://127.0.0.1:{port}", flush=True)
    try:
        HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
