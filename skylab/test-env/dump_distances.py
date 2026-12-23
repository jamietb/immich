#!/usr/bin/env python3
"""Records how far every photograph of the labelled libraries is from every test search
(SL-005), so that a way of deciding relevance can be judged without asking the server again.

Usage:  python3 -I dump_distances.py            (after seed_relevance.py and seed_realworld.py)

The server gives no distance with a search result; the app has to estimate where the distances
of a search lie from what cursors reveal. To know whether it estimates well, the truth is
needed: for each search text, the server's own embedding of it (asked of the machine-learning
container, exactly as the server asks) and the cosine distance of every asset to it (computed
by the database, with the expression the server orders a smart search by).

This reads the disposable test server's database directly. It is a measuring tool for the
test server and nothing the app does or could do.

Writes .state/distances-<model>.json:
  accounts  for each account, its asset ids in a fixed order
  texts     for each search text, per account, the distance of each of those assets
  pictures  for each reference picture, the distance of each asset of its account to it
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # also when Python is started with -I

from common import DOCKER_CONTEXT, STATE_DIR, Api, load_manifest  # noqa: E402
from realworld_queries import COCO_QUERIES, MADE_QUERIES, VOC_QUERIES  # noqa: E402

REALWORLD = STATE_DIR / "realworld.json"
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

# Runs inside the machine-learning container: one embedding per text, as the server asks for it.
EMBED = r"""
import json, sys, urllib.request, uuid
model, texts = json.load(sys.stdin)
out = []
for text in texts:
    boundary = "----skylab" + uuid.uuid4().hex
    entries = json.dumps({"clip": {"textual": {"modelName": model, "options": {}}}})
    body = "".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        for name, value in (("entries", entries), ("text", text))
    ) + f"--{boundary}--\r\n"
    request = urllib.request.Request(
        "http://127.0.0.1:3003/predict", data=body.encode(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        out.append(json.loads(response.read())["clip"])
json.dump(out, sys.stdout)
"""


def docker(container: str, *command: str, stdin: str, timeout: int = 1800) -> str:
    out = subprocess.run(
        ["docker", "--context", DOCKER_CONTEXT, "exec", "-i", container, *command],
        input=stdin, capture_output=True, text=True, timeout=timeout,
    )  # fmt: skip
    if out.returncode != 0:
        raise SystemExit(f"{container}: {' '.join(command[:2])} failed: {out.stderr[-600:]}")
    return out.stdout


def embeddings(model: str, texts: list[str]) -> list[str]:
    found = json.loads(docker("skylab-immich-ml", "python", "-c", EMBED, stdin=json.dumps([model, texts])))
    result = []
    for value in found:
        vector = json.loads(value) if isinstance(value, str) else value
        if not vector or not all(isinstance(x, (int, float)) for x in vector):
            raise SystemExit("the machine-learning container returned something that is not an embedding")
        result.append("[" + ",".join(repr(float(x)) for x in vector) + "]")
    return result


def psql(statements: list[str]) -> list[list[str]]:
    """Runs each statement (a `copy … to stdout`) and returns its lines."""
    script = "".join(f"\\echo ###{n}\n{statement};\n" for n, statement in enumerate(statements))
    out = docker("skylab-immich-postgres", "psql", "-U", "postgres", "-d", "immich", "-At", "-v", "ON_ERROR_STOP=1", stdin=script)
    blocks: list[list[str]] = []
    for line in out.splitlines():
        if line.startswith("###"):
            blocks.append([])
        elif line and blocks:
            blocks[-1].append(line)
    if len(blocks) != len(statements):
        raise SystemExit("the database answered fewer statements than were asked")
    return blocks


def main() -> None:
    manifest = load_manifest()
    realworld = json.loads(REALWORLD.read_text()) if REALWORLD.exists() else {"accounts": {}, "assets": {}}
    admin = Api(manifest["server"]["url"], api_key=manifest["users"]["owner"]["apiKey"])
    model = admin.get("/admin/config")["machineLearning"]["clip"]["modelName"]
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", model):
        raise SystemExit(f"unexpected model name {model!r}")

    owners = {"riley": manifest["users"]["riley"]["id"]} | {k: v["id"] for k, v in realworld["accounts"].items()}
    for owner in owners.values():
        if not UUID.fullmatch(owner):
            raise SystemExit(f"not an id: {owner!r}")
    known = {"riley": [a["id"] for a in manifest["relevance"]["assets"]]} | {
        key: [a["id"] for a in assets] for key, assets in realworld["assets"].items()
    }
    known = {key: ids for key, ids in known.items() if key in owners}
    position = {key: {asset: n for n, asset in enumerate(ids)} for key, ids in known.items()}
    owner_key = {owner: key for key, owner in owners.items() if key in known}
    which = ",".join(f"'{owner}'" for owner in owner_key)

    texts = sorted(
        {q["text"] for q in manifest["relevance"]["queries"]}
        | {q.text for q in COCO_QUERIES + MADE_QUERIES + VOC_QUERIES}
    )
    print(f">> {model}: embedding {len(texts)} search texts")
    vectors = embeddings(model, texts)

    # A picture to search by: riley's first of every third category (as relevance_server_test
    # does), one of every burst and a few dozen with a clear subject.
    pictures: dict[str, str] = {}
    riley = manifest["relevance"]
    for category in riley["categories"][::3]:
        first = next(a for a in riley["assets"] if a["category"] == category and a["kind"] == "photo")
        pictures[first["id"]] = "riley"
    for key in ("nico", "morgan"):
        seen: set[str] = set()
        clear = 0
        for a in realworld["assets"].get(key, []):
            if a["made"] == "burst" and a["of"] not in seen:
                seen.add(a["of"])
                pictures[a["id"]] = key
            elif key == "morgan" and clear < 40 and a["labels"] and max(a["labels"].values()) >= 0.3:
                clear += 1
                pictures[a["id"]] = key

    def distances(vector_sql: str, only: str | None = None) -> str:
        owner_sql = f"'{owners[only]}'" if only else which
        return (
            f'copy (select a."ownerId", a.id, s.embedding <=> {vector_sql} from smart_search s '
            f'join asset a on a.id = s."assetId" where a."ownerId" in ({owner_sql}) '
            "and a.\"deletedAt\" is null and a.visibility = 'timeline') to stdout with csv"
        )

    print(f">> the distance of {sum(map(len, known.values()))} assets to each text and to {len(pictures)} pictures")
    statements = [distances(f"'{vector}'") for vector in vectors]
    for asset, key in pictures.items():
        statements.append(distances(f"(select embedding from smart_search where \"assetId\" = '{asset}')", only=key))
    blocks = psql(statements)

    def table(lines: list[str]) -> dict[str, list[float | None]]:
        result: dict[str, list[float | None]] = {key: [None] * len(ids) for key, ids in known.items()}
        for line in lines:
            owner, asset, distance = line.split(",")
            key = owner_key[owner]
            at = position[key].get(asset)
            if at is not None:
                result[key][at] = round(float(distance), 7)
        return result

    by_text = {}
    for text, lines in zip(texts, blocks):
        by_text[text] = table(lines)
    missing = {key: sum(1 for d in next(iter(by_text.values()))[key] if d is None) for key in known}
    if any(missing.values()):
        raise SystemExit(f"assets without an embedding: {missing} (is the server still indexing?)")
    by_picture = {}
    for (asset, key), lines in zip(pictures.items(), blocks[len(texts) :]):
        by_picture[asset] = {"account": key, "distances": table(lines)[key]}

    target = STATE_DIR / f"distances-{model}.json"
    target.write_text(json.dumps({"model": model, "accounts": known, "texts": by_text, "pictures": by_picture}))
    print(f">> wrote {target} ({target.stat().st_size // 1_000_000} MB)")


if __name__ == "__main__":
    main()
