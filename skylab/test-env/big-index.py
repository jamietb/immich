#!/usr/bin/env python3
"""Gives the test server the search index of a large library, or takes it away again.

Usage:  python3 big-index.py up        about two minutes
        python3 big-index.py down
        python3 big-index.py status

Why: Immich keeps one vector index for the smart search of every account on a server. Below
128,000 embedded assets the index is one list and a search looks at all of it: its ranking is
exact. From 128,000 on the server builds the index with 256 lists or more and looks at an
eighth of them per search (`targetListCount`, `targetProbeCount` in
server/src/repositories/database.repository.ts). A search then reaches only the assets in the
lists nearest to it: about an eighth of the library, the part most like the search. What the
other seven eighths look like cannot be asked through the search at all, and a relevance
rule that measures "the unrelated bulk of the library" measures something else on such a
server. The test server holds 14,000 assets, so none of this shows unless it is made to.

`up` adds 93,000 assets of an account of their own (`filler`, which nobody shares with) that
exist only as rows in the database: no files, each with the embedding of a real asset moved a
little. They never appear in anyone's results; they are there so that the index is built as
for 107,000 assets (256 lists) and the server, after a restart, searches 32 of them, exactly
as it would with a real library of that size. Everything the labelled accounts hold stays as
it is, so the answers of every test search are the same; what changes is how much of them the
server's ranking reaches.

`down` deletes those rows, rebuilds the index as one list and restarts the server.

This writes to the disposable test server's database directly. Nothing here is something the
app does or could do.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time

from common import DOCKER_CONTEXT, EMAIL_DOMAIN, PASSWORD, SERVER_CONTAINER, Api, load_manifest

FILLER = "filler"
ROWS = 93_000
LISTS = 256

INDEX = """
DROP INDEX IF EXISTS clip_index;
CREATE INDEX clip_index ON public.smart_search USING vchordrq (embedding halfvec_cosine_ops) WITH (options='
rerank_in_table = true
residual_quantization = true
[build.internal]
lists = [{lists}]
spherical_centroids = true
build_threads = 4
sampling_factor = 1024
');
"""


def psql(script: str, timeout: int = 1800) -> str:
    out = subprocess.run(
        ["docker", "--context", DOCKER_CONTEXT, "exec", "-i", "skylab-immich-postgres", "psql", "-U", "postgres", "-d", "immich",
         "-At", "-v", "ON_ERROR_STOP=1"],
        input=script, capture_output=True, text=True, timeout=timeout,
    )  # fmt: skip
    if out.returncode != 0:
        raise SystemExit(f"the database refused: {out.stderr[-800:]}")
    return out.stdout


def restart(admin: Api) -> None:
    subprocess.run(["docker", "--context", DOCKER_CONTEXT, "restart", SERVER_CONTAINER], check=True, stdout=subprocess.DEVNULL)
    for _ in range(150):
        time.sleep(2)
        try:
            if admin.get("/server/ping").get("res") == "pong":
                return
        except Exception:  # noqa: BLE001 - the server is on its way up
            pass
    raise SystemExit("!! the server did not come back")


def status() -> tuple[int, int, str]:
    rows = int(psql("select count(*) from smart_search").strip())
    filler = int(psql(f"select count(*) from asset a join \"user\" u on u.id = a.\"ownerId\" where u.email = '{FILLER}@{EMAIL_DOMAIN}'").strip())
    definition = psql("select indexdef from pg_indexes where indexname = 'clip_index'")
    lists = re.search(r"lists = \[(\d+)\]", definition)
    return rows, filler, lists.group(1) if lists else "?"


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    manifest = load_manifest()
    admin = Api(manifest["server"]["url"], api_key=manifest["users"]["owner"]["apiKey"])
    if command == "status":
        rows, filler, lists = status()
        print(f"{rows} embedded assets ({filler} of them filler), index of {lists} list(s)")
        return

    email = f"{FILLER}@{EMAIL_DOMAIN}"
    if command == "up":
        users = {u["email"]: u for u in admin.get("/admin/users")}
        if email not in users:
            users[email] = admin.post(
                "/admin/users",
                {"email": email, "name": "Filler Rows", "password": PASSWORD, "shouldChangePassword": False, "notify": False},
            )
        owner = users[email]["id"]
        if not re.fullmatch(r"[0-9a-f-]{36}", owner):
            raise SystemExit(f"not an id: {owner!r}")
        _, have, _ = status()
        if have < ROWS:
            print(f">> adding {ROWS - have} rows that stand for assets of {FILLER}")
            algorithm = psql("select (enum_range(null::asset_checksum_algorithm_enum))[1]").strip()
            # Whatever model the server searches with: its vectors have their own length.
            size = int(psql("select vector_dims(embedding) from smart_search limit 1").strip())
            psql(f"""
                INSERT INTO asset (id, "ownerId", type, "originalPath", "fileCreatedAt", "fileModifiedAt", checksum,
                                   "originalFileName", "localDateTime", "checksumAlgorithm")
                SELECT uuid_generate_v4(), '{owner}', 'IMAGE', '/filler/' || g || '.jpg', now(), now(),
                       decode(md5('filler' || g), 'hex'), 'filler_' || g || '.jpg', now(), '{algorithm}'
                FROM generate_series({have + 1}, {ROWS}) g;
                WITH src AS (
                       SELECT s.embedding, row_number() OVER (ORDER BY s."assetId") AS n
                       FROM smart_search s JOIN asset a ON a.id = s."assetId" WHERE a."ownerId" <> '{owner}'),
                     dst AS (
                       SELECT a.id, row_number() OVER (ORDER BY a.id) AS n FROM asset a
                       WHERE a."ownerId" = '{owner}' AND NOT EXISTS (SELECT 1 FROM smart_search s WHERE s."assetId" = a.id))
                INSERT INTO smart_search ("assetId", embedding)
                SELECT dst.id,
                       l2_normalize(src.embedding + (
                         SELECT array_agg(random_normal(0, {0.012 * (512 / size) ** 0.5:.5f})::real)::halfvec({size})
                         FROM generate_series(1, {size}) WHERE dst.n = dst.n))
                FROM dst JOIN src ON src.n = (dst.n % (SELECT count(*) FROM src)) + 1;
            """)
        print(f">> building the index with {LISTS} lists")
        psql(INDEX.format(lists=LISTS) + "VACUUM ANALYZE smart_search;")
        restart(admin)
    elif command == "down":
        print(">> removing the filler rows and building the index as one list")
        psql(f"DELETE FROM asset WHERE \"ownerId\" IN (SELECT id FROM \"user\" WHERE email = '{email}');" + INDEX.format(lists=1) + "VACUUM ANALYZE smart_search;")
        restart(admin)
    else:
        raise SystemExit(__doc__)
    rows, filler, lists = status()
    log = subprocess.run(
        ["docker", "--context", DOCKER_CONTEXT, "logs", "--since", "3m", SERVER_CONTAINER], capture_output=True, text=True
    )
    said = [line for line in (log.stdout + log.stderr).splitlines() if "targetLists" in line and "clip_index" in line]
    print(f">> {rows} embedded assets ({filler} of them filler), index of {lists} list(s)")
    print("   the server said: " + (said[-1].split("] ", 1)[-1] if said else "nothing about its index"))


if __name__ == "__main__":
    main()
