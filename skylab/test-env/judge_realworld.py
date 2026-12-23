#!/usr/bin/env python3
"""Writes the answers of the test searches, for the app's own engine to be measured with.

Usage:  python3 -I judge_realworld.py        (after seed_relevance.py and seed_realworld.py)

Writes .state/realworld-judged.json: for every labelled account its assets, and for every test
search of it which of those assets are what was searched for ("yes"), which might be
("maybe": neither right nor wrong), and by leaving out, which are not. The searches and the
rule that judges a picture are in realworld_queries.py.

mobile/test/skylab/e2e/relevance_quality_test.dart reads the file and runs every search
through the app's relevance engine against the test server. Nothing in the file is a secret
of anything but the disposable test server.
"""

from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # also when Python is started with -I

from common import STATE_DIR, Api, load_manifest  # noqa: E402
from realworld_queries import COCO_AS_VOC, COCO_QUERIES, MADE_QUERIES, VOC_QUERIES, Query  # noqa: E402

REALWORLD = STATE_DIR / "realworld.json"
TARGET = STATE_DIR / "realworld-judged.json"


def main() -> None:
    manifest = load_manifest()
    real = json.loads(REALWORLD.read_text())
    admin = Api(manifest["server"]["url"], api_key=manifest["users"]["owner"]["apiKey"])
    riley = manifest["relevance"]

    accounts: dict[str, dict] = {}
    assets: dict[str, list[dict]] = {}
    for key, account in real["accounts"].items():
        accounts[key] = {"id": account["id"], "apiKey": account["apiKey"], "email": account["email"]}
        assets[key] = real["assets"][key]
    accounts["riley"] = {
        "id": manifest["users"]["riley"]["id"],
        "apiKey": manifest["users"]["riley"]["apiKey"],
        "email": manifest["users"]["riley"]["email"],
    }
    assets["riley"] = [
        {"id": a["id"], "kind": a["kind"], "made": None, "labels": {a["category"]: 1.0}, "captions": [], "durationMs": a["durationMs"]}
        for a in riley["assets"]
    ]
    riley_queries = [
        Query(q["text"], "validation", tuple(q["relevant"]), kind="thing" if q["relevant"] else "nothing")
        for q in riley["queries"]
    ]
    queries = {
        "morgan": COCO_QUERIES,
        "nico": COCO_QUERIES + MADE_QUERIES,
        "toni": COCO_QUERIES,
        "val": VOC_QUERIES,
        "riley": riley_queries,
    }

    searches = []
    for key, items in assets.items():
        for query in queries[key]:
            verdicts = [query.judge(asset) for asset in items]
            searches.append({
                "account": key, "text": query.text, "half": query.half, "kind": query.kind,
                "yes": [n for n, v in enumerate(verdicts) if v == "yes"],
                "maybe": [n for n, v in enumerate(verdicts) if v == "maybe"],
            })  # fmt: skip

    # The searches of morgan that Pascal VOC can answer too (its twenty kinds of object), for
    # a search of a partner's library: val shares with morgan.
    voc_names = {q.labels: q for q in VOC_QUERIES if q.labels}
    for query in COCO_QUERIES:
        as_voc = tuple(COCO_AS_VOC.get(label, label) for label in query.labels)
        if not query.labels or query.words or query.also or as_voc not in voc_names:
            continue
        verdicts = [voc_names[as_voc].judge(asset) for asset in assets["val"]]
        searches.append({
            "account": "morgan", "of": "val", "text": query.text, "half": "validation", "kind": query.kind,
            "yes": [n for n, v in enumerate(verdicts) if v == "yes"],
            "maybe": [n for n, v in enumerate(verdicts) if v == "maybe"],
        })  # fmt: skip

    try:
        model = admin.get("/admin/config")["machineLearning"]["clip"]["modelName"]
    except Exception:  # noqa: BLE001
        model = real.get("clipModel")
    TARGET.write_text(json.dumps({
        "server": manifest["server"]["url"],
        "clipModel": model,
        "accounts": {
            key: {
                **accounts[key],
                "assetIds": [a["id"] for a in assets[key]],
                "videos": [n for n, a in enumerate(assets[key]) if a["kind"] == "video"],
                # Bursts: for each scene that was photographed nine times, where its copies are.
                "bursts": [
                    [n for n, a in enumerate(assets[key]) if a.get("made") == "burst" and a.get("of") == scene]
                    for scene in sorted({a["of"] for a in assets[key] if a.get("made") == "burst"})
                ],
            }
            for key in assets
        },
        # Whose library the server also searches for an account.
        "partners": {"morgan": ["val"]},
        "albums": real.get("albums", []),
        "searches": searches,
    }))  # fmt: skip
    print(f">> wrote {TARGET}: {len(searches)} searches of {len(assets)} accounts ({model})")


if __name__ == "__main__":
    main()
