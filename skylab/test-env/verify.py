#!/usr/bin/env python3
"""Check what the `owner` test account sees through the search endpoints.

Logs in as owner (POST /auth/login, like the mobile app) and prints search
results grouped by owner key (ownerId is mapped through .state/manifest.json).
Requests use the same deprecated flat fields + page/size as the mobile app
(`size: 1000` for /search/metadata, `size: 100` for /search/smart).

Expected: owner + alex + blake show up; casey, frankie, evan and dana never do.
Exit status is 1 when any check fails. Standard library only.

Usage:  python3 verify.py [--json]
"""

from __future__ import annotations

import argparse
import json
import sys

from common import NEVER_VISIBLE_TO_OWNER, VISIBLE_TO_OWNER, Api, ApiError, base_url, load_manifest, login

METADATA_SIZE = 1000  # mobile app page size for POST /search/metadata
SMART_SIZE = 100  # mobile app page size for POST /search/smart
# The mobile app always sends these two alongside the user's filters.
APP_DEFAULTS = {"visibility": "timeline", "personIds": []}

failures: list[str] = []
report: dict = {}


def check(ok: bool, message: str) -> None:
    print(f"   [{'PASS' if ok else 'FAIL'}] {message}")
    if not ok:
        failures.append(message)


def fmt_counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))) or "(none)"


class Verifier:
    def __init__(self, manifest: dict, base: str):
        self.manifest = manifest
        self.base = base
        self.users = manifest["users"]
        self.key_by_user_id = {u["id"]: k for k, u in self.users.items()}
        self.assets = manifest["assets"]
        self.asset_by_id = {a["id"]: a for a in self.assets}

    def owner_key(self, item: dict) -> str:
        return self.key_by_user_id.get(item["ownerId"], f"UNKNOWN:{item['ownerId']}")

    def group(self, items: list[dict]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in items:
            key = self.owner_key(item)
            counts[key] = counts.get(key, 0) + 1
        return counts

    def expected(self, predicate, visible=VISIBLE_TO_OWNER) -> dict[str, int]:
        counts: dict[str, int] = {}
        for a in self.assets:
            if a["owner"] in visible and predicate(a):
                counts[a["owner"]] = counts.get(a["owner"], 0) + 1
        return counts

    def fetch_pages(self, api: Api, path: str, body: dict, size: int, max_pages: int) -> list[dict]:
        """Follows `assets.nextPage` like the app does. Returns one dict per page."""
        pages = []
        page = 1
        while page and page <= max_pages:
            resp = api.post(path, {**APP_DEFAULTS, **body, "page": page, "size": size})["assets"]
            pages.append({"page": page, "items": resp["items"], "nextPage": resp.get("nextPage")})
            page = int(resp["nextPage"]) if resp.get("nextPage") else 0
        return pages

    def no_leak(self, label: str, items: list[dict], allowed=VISIBLE_TO_OWNER) -> None:
        seen = set(self.group(items))
        leaked = sorted(seen - set(allowed))
        check(not leaked, f"{label}: only {'/'.join(allowed)} appear" + (f" (leaked: {leaked})" if leaked else ""))

    def metadata_query(self, api: Api, label: str, body: dict, predicate, max_pages: int = 5, allowed=VISIBLE_TO_OWNER):
        print(f"\n== POST /search/metadata {json.dumps(body)}  (size {METADATA_SIZE})")
        pages = self.fetch_pages(api, "/search/metadata", body, METADATA_SIZE, max_pages)
        items = [i for p in pages for i in p["items"]]
        for p in pages:
            print(f"   page {p['page']}: {len(p['items'])} items, nextPage={p['nextPage']}  ->  {fmt_counts(self.group(p['items']))}")
        total = self.group(items)
        print(f"   total: {len(items)}  ->  {fmt_counts(total)}")
        self.no_leak(label, items, allowed)
        if predicate is not None:
            want = self.expected(predicate, allowed)
            check(total == want, f"{label}: counts match manifest (expected {fmt_counts(want)})")
        report[label] = {"request": body, "pages": [{"page": p["page"], "count": len(p["items"]), "nextPage": p["nextPage"], "byOwner": self.group(p["items"])} for p in pages], "byOwner": total}
        return pages

    # ------------------------------------------------------------------ #

    def partners(self, api: Api) -> None:
        print("\n== GET /partners (as owner)")
        out = {}
        for direction, meaning in (("shared-with", "share their library WITH owner (incoming)"), ("shared-by", "owner shares with them (outgoing)")):
            partners = api.get("/partners", direction=direction)
            rows = {self.key_by_user_id.get(p["id"], p["id"]): p.get("inTimeline") for p in partners}
            out[direction] = rows
            print(f"   direction={direction}: {meaning}")
            for key, in_timeline in sorted(rows.items()):
                print(f"      {key:8s} inTimeline={in_timeline}  ({self.users.get(key, {}).get('name', '?')})")
        check(out["shared-with"] == {"alex": True, "blake": True, "casey": False}, "incoming partners are alex(inTimeline), blake(inTimeline), casey(not inTimeline)")
        check(set(out["shared-by"]) == {"frankie"}, "outgoing partner is frankie only")
        report["partners"] = out

    def bulk(self, api: Api) -> None:
        pages = self.metadata_query(api, "fileName=bulk", {"originalFileName": "bulk"}, lambda a: "bulk" in a["originalFileName"].lower(), max_pages=3)
        first_page = {}
        for key in ("alex", "blake"):
            first_page[key] = next((p["page"] for p in pages if key in self.group(p["items"])), None)
        print(f"   first page containing alex: {first_page['alex']}, blake: {first_page['blake']}")
        check(len(pages) >= 2 and self.group(pages[0]["items"]) == {"owner": METADATA_SIZE}, f"fileName=bulk: page 1 is {METADATA_SIZE} owner assets only")
        check(first_page == {"alex": 2, "blake": 2}, "fileName=bulk: alex and blake first appear on page 2")
        dates = [i["fileCreatedAt"] for p in pages for i in p["items"]]
        check(dates == sorted(dates, reverse=True), "fileName=bulk: ordered newest first (fileCreatedAt desc) across pages")
        report["fileName=bulk"]["firstPageWithPartner"] = first_page

    def duplicates(self, api: Api) -> None:
        pages = self.metadata_query(api, "fileName=shared-duplicate", {"originalFileName": "shared-duplicate"}, lambda a: a["set"] == "identical")
        by_checksum: dict[str, set[str]] = {}
        for item in pages[0]["items"]:
            by_checksum.setdefault(item["checksum"], set()).add(self.owner_key(item))
        for checksum, owners in sorted(by_checksum.items()):
            print(f"   checksum {checksum}: owners {sorted(owners)}")
        check(len(by_checksum) == 3 and all(o == set(VISIBLE_TO_OWNER) for o in by_checksum.values()), "identical-bytes set: 3 checksums, each owned by owner+alex+blake")

    def smart(self, api: Api) -> None:
        body = {"query": "red circle"}
        print(f"\n== POST /search/smart {json.dumps(body)}  (size {SMART_SIZE}, pages 1-3)")
        try:
            pages = self.fetch_pages(api, "/search/smart", body, SMART_SIZE, 3)
        except ApiError as e:
            check(False, f"smart search request failed: {e}")
            report["smart"] = {"error": str(e)}
            return
        items = [i for p in pages for i in p["items"]]
        for p in pages:
            print(f"   page {p['page']}: {len(p['items'])} items, nextPage={p['nextPage']}  ->  {fmt_counts(self.group(p['items']))}")
        first_rank = {}
        for key in ("owner", "alex", "blake"):
            first_rank[key] = next((n for n, i in enumerate(items, 1) if self.owner_key(i) == key), None)
        print(f"   rank of first hit (1-based, across pages): " + ", ".join(f"{k}={v}" for k, v in first_rank.items()))
        print("   top 15:")
        for n, item in enumerate(items[:15], 1):
            print(f"      {n:3d}. {self.owner_key(item):8s} {item['originalFileName']}")
        red = [(n, self.owner_key(i), i["originalFileName"]) for n, i in enumerate(items, 1) if "red-circle" in i["originalFileName"]]
        print(f"   ranks of *red-circle* files: {[(n, k) for n, k, _ in red]}")
        check(len(items) > 0, "smart search returned results (CLIP model is working)")
        self.no_leak("smart 'red circle'", items)
        check(first_rank["alex"] is not None and first_rank["blake"] is not None, "smart 'red circle': alex and blake both appear within pages 1-3")
        report["smart"] = {
            "request": body,
            "pages": [{"page": p["page"], "count": len(p["items"]), "nextPage": p["nextPage"], "byOwner": self.group(p["items"])} for p in pages],
            "firstRank": first_rank,
            "redCircleRanks": [{"rank": n, "owner": k, "file": f} for n, k, f in red],
            "top15": [{"rank": n, "owner": self.owner_key(i), "file": i["originalFileName"]} for n, i in enumerate(items[:15], 1)],
        }

    def run(self) -> None:
        owner_session = login(self.base, "owner")
        owner = Api(self.base, token=owner_session["accessToken"])
        print(f"server {self.base}  logged in as {owner_session['userEmail']} ({owner_session['userId']})")
        print("users: " + ", ".join(f"{k}={u['id'][:8]}" for k, u in self.users.items()))

        self.partners(owner)

        self.metadata_query(owner, "fileName=beach", {"originalFileName": "beach"}, lambda a: "beach" in a["originalFileName"].lower())
        self.bulk(owner)
        self.metadata_query(owner, "description=picnic", {"description": "picnic"}, lambda a: "picnic" in (a["description"] or "").lower())

        city = "Paris"
        self.metadata_query(owner, f"city={city}", {"city": city}, lambda a: a["server"]["city"] == city)
        make, model = self.manifest["cameras"][0]["make"], self.manifest["cameras"][0]["model"]
        self.metadata_query(owner, f"make={make},model={model}", {"make": make, "model": model}, lambda a: a["make"] == make and a["model"] == model)
        self.duplicates(owner)

        self.smart(owner)

        print("\n== as dana (no partners in either direction)")
        dana = Api(self.base, token=login(self.base, "dana")["accessToken"])
        for direction in ("shared-with", "shared-by"):
            check(dana.get("/partners", direction=direction) == [], f"dana has no partners (direction={direction})")
        self.metadata_query(dana, "dana fileName=beach", {"originalFileName": "beach"}, lambda a: "beach" in a["originalFileName"].lower(), allowed=["dana"])
        self.metadata_query(dana, "dana everything", {}, lambda a: True, allowed=["dana"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true", help="also print the collected results as JSON at the end")
    args = parser.parse_args()

    manifest = load_manifest()
    Verifier(manifest, base_url()).run()

    if args.json:
        print("\n" + json.dumps(report, indent=1))
    print(f"\n{'ALL CHECKS PASSED' if not failures else str(len(failures)) + ' CHECK(S) FAILED'}")
    for f in failures:
        print(f"  - {f}")
    print(f"(never visible to owner: {', '.join(NEVER_VISIBLE_TO_OWNER)})")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
