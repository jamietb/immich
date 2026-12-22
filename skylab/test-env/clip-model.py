#!/usr/bin/env python3
"""Make the test server search with another CLIP model, and embed everything again.

Usage:  python3 clip-model.py [MODEL]        without MODEL: the one of common.CLIP_MODEL

For measuring search relevance with more than one model (docs/skylab/search-relevance.md): a
relevance rule that only works with the model it was tuned on is no rule. Embedding the test
library again takes about ten minutes; no other test should run meanwhile. Run it once more
without an argument afterwards, so that the test server is back on the model the other tests
are written for.
"""

from __future__ import annotations

import subprocess
import sys
import time

from common import CLIP_MODEL, DOCKER_CONTEXT, SERVER_CONTAINER, Api, load_manifest


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else CLIP_MODEL
    manifest = load_manifest()
    admin = Api(manifest["server"]["url"], api_key=manifest["users"]["owner"]["apiKey"])
    config = admin.get("/admin/config")
    before = config["machineLearning"]["clip"]["modelName"]
    if before != model:
        config["machineLearning"]["clip"]["modelName"] = model
        admin.put("/admin/config", config)
    print(f">> CLIP model: {before} -> {model}; embedding everything again")
    # The server rebuilds its vector table when the model changes. A job started while it does
    # fails on a deadlock and leaves the table empty, so: let it finish first.
    time.sleep(10 if before != model else 0)
    admin.put("/jobs/smartSearch", {"command": "start", "force": True})

    total = sum(1 for _ in manifest.get("relevance", {}).get("assets", []))
    riley = Api(manifest["server"]["url"], api_key=manifest["users"]["riley"]["apiKey"]) if total else None
    deadline = time.time() + 60 * 60
    quiet = 0
    while time.time() < deadline:
        time.sleep(5)
        stats = {q["name"]: q["statistics"] for q in admin.get("/queues")}["smartSearch"]
        pending = stats["active"] + stats["waiting"] + stats["delayed"]
        quiet = quiet + 1 if pending == 0 else 0
        if quiet >= 3:
            break
        if int(time.time()) % 60 < 5:
            print(f"   smartSearch pending: {pending}")
    else:
        raise SystemExit("!! timed out")

    if before != model:
        # Another model means vectors of another size. The server's database connections keep
        # the plans they prepared for the old table, and a search by picture then fails with
        # "cached plan must not change result type" (HTTP 500) until they are opened anew.
        # Seen on 22 December 2026 with Immich v4.0.1; a restart of the server clears it.
        print("   restarting the server, so that its database connections forget the old vector size")
        subprocess.run(["docker", "--context", DOCKER_CONTEXT, "restart", SERVER_CONTAINER], check=True,
                       stdout=subprocess.DEVNULL)
        for _ in range(120):
            time.sleep(2)
            try:
                if admin.get("/server/ping").get("res") == "pong":
                    break
            except Exception:  # noqa: BLE001 - the server is on its way up
                pass
        else:
            raise SystemExit("!! the server did not come back")

    if riley is not None:
        found, cursor = 0, None
        while True:
            body = {"query": "a photograph", "size": 1000, "filter": {"visibility": {"eq": "timeline"}}}
            if cursor:
                body["cursor"] = cursor
            page = riley.post("/search/smart", body)["assets"]
            found += len(page["items"])
            cursor = page.get("nextCursor")
            if not cursor:
                break
        print(f"   smart search reaches {found} of the {total} labelled assets")
        if found != total:
            raise SystemExit("!! not everything was embedded")
    if "relevance" in manifest:
        import json

        from common import MANIFEST_PATH

        manifest["relevance"]["clipModel"] = model
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=1))
    print(f">> the test server searches with {model}")


if __name__ == "__main__":
    main()
