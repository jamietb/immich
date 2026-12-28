#!/usr/bin/env python3
"""Writes the --dart-define-from-file JSON for the simulator tests.

Usage: python3 e2e-defines.py > .state/e2e-defines.json

User IDs and credentials come from the manifest. The timeline counts are asked from the test
server itself, so the tests compare what the app shows with what the server holds.
SKYLAB_E2E_EXPECTATIONS is the path of the ground-truth file that expectations.py writes
(run it first; the simulator app can read files of the host).
Only dummy test-server values are written; .state/ is not committed.
"""
import json

import common

manifest = common.load_manifest()
users = manifest["users"]
api = common.Api(manifest["server"]["url"], api_key=users["owner"]["apiKey"])


def timeline_total(**query) -> int:
    return sum(bucket["count"] for bucket in api.get("/timeline/buckets", visibility="timeline", **query))


outgoing = [share["sharedWith"] for share in manifest["partners"] if share["sharedBy"] == "owner"]

# The labelled photographs of seed_relevance.py, for relevance_ui_test.dart: which asset shows
# what, and how long each video is. Written next to the expectations; the app reads it there.
relevance = manifest.get("relevance")
relevance_path = common.STATE_DIR / "relevance.json"
if relevance:
    relevance_path.write_text(json.dumps({
        "clipModel": relevance["clipModel"],
        "assets": {
            asset["id"]: {key: asset[key] for key in ("name", "category", "kind", "durationMs")}
            for asset in relevance["assets"]
        },
    }))

# What locate_ui_test.dart (SL-007, View in timeline) opens: an ordinary album of the user, an
# album with an asset of somebody who shares no library, a stack, a live photo, and the names
# the app must show. From the seeds' own record of what they uploaded.
locate_path = common.STATE_DIR / "locate.json"
extras = manifest.get("extras")
saved = manifest.get("saved")
if extras and saved:
    by_id = {asset["id"]: asset for asset in saved["assets"]}
    member_album = saved["albums"]["videos"]
    stranger = saved["nonPartnerMember"]
    ordinary = next(album for album in extras["albums"] if album["key"] == "A")
    locate_path.write_text(json.dumps({
        "ordinaryAlbum": {"id": ordinary["id"], "name": ordinary["name"]},
        "memberAlbum": {
            "id": member_album["id"],
            "name": member_album["name"],
            # Whose asset each one is: the user's, a partner's in the timeline, the stranger's.
            "assets": {
                asset_id: by_id[asset_id]["owner"] for asset_id in member_album["assetIds"] if asset_id in by_id
            },
        },
        "stranger": {"id": stranger["userId"], "name": stranger["name"]},
        "outsideTimeline": {"id": users["casey"]["id"], "name": users["casey"]["name"]},
        "inTimeline": {"id": users["alex"]["id"], "name": users["alex"]["name"]},
        "smartQuery": saved["smartQuery"],
        "stack": {key: extras["stacks"][0][key] for key in ("primaryAssetId", "assetIds")},
        "livePhoto": {key: extras["livePhotos"][0][key] for key in ("stillId", "motionId")},
    }))

print(json.dumps({
    "SKYLAB_E2E_SERVER": manifest["server"]["url"],
    "SKYLAB_E2E_EMAIL": users["owner"]["email"],
    "SKYLAB_E2E_PASSWORD": users["owner"]["password"],
    **{f"SKYLAB_E2E_{key.upper()}_ID": users[key]["id"] for key in ("owner", "alex", "blake", "casey")},
    # What the main timeline must hold: the user's assets and those of partners shown in the timeline.
    "SKYLAB_E2E_TIMELINE_COUNT": str(timeline_total(withPartners="true", withStacked="true")),
    "SKYLAB_E2E_OWNER_COUNT": str(timeline_total(withStacked="true")),
    "SKYLAB_E2E_ALEX_COUNT": str(timeline_total(userId=users["alex"]["id"])),
    "SKYLAB_E2E_BLAKE_COUNT": str(timeline_total(userId=users["blake"]["id"])),
    "SKYLAB_E2E_ALEX_NAME": users["alex"]["name"],
    # The people the user shares their own library with (outgoing shares).
    "SKYLAB_E2E_OUTGOING_IDS": ",".join(users[key]["id"] for key in outgoing),
    "SKYLAB_E2E_OUTGOING_NAMES": ",".join(users[key]["name"] for key in outgoing),
    # Ground truth for the filter and saved-search tests: absolute path of .state/expectations.json.
    "SKYLAB_E2E_EXPECTATIONS": str(common.STATE_DIR / "expectations.json"),
    # A second account of the test server (a partner of the user), for tests in which somebody
    # else changes what is shared: an API key of the disposable server, never of a real one.
    "SKYLAB_E2E_ALEX_API_KEY": users["alex"]["apiKey"],
    # The user's own key, for a change the user makes somewhere else (upgrade_ui_test.dart).
    "SKYLAB_E2E_OWNER_API_KEY": users["owner"]["apiKey"],
    # What locate_ui_test.dart opens (see above), when the seeds it comes from were run.
    **({"SKYLAB_E2E_LOCATE": str(locate_path)} if extras and saved else {}),
    # The account that holds the labelled photographs (relevance_ui_test.dart), when it was seeded.
    **({
        "SKYLAB_E2E_RELEVANCE": str(relevance_path),
        "SKYLAB_E2E_RELEVANCE_EMAIL": users[relevance["user"]]["email"],
        "SKYLAB_E2E_RELEVANCE_PASSWORD": users[relevance["user"]]["password"],
    } if relevance else {}),
}, indent=2))
