#!/usr/bin/env python3
"""Ground truth for the library choice (SL-002), saved searches (SL-003) and
advanced filters (SL-004): what the test server holds, and which assets each
named filter case must find. Writes .state/expectations.json.

Usage:  python3 expectations.py [--today YYYY-MM-DD] [--quiet]

Run after seed.py, seed_extras.py and seed_saved.py, and again whenever the
server's data may have changed or the day has changed (three cases depend on
today's date).
Standard library only. Nothing here looks at the app: the facts come from the
server's API and the expected results are computed below in plain Python.

Where the facts come from
-------------------------
The app logs in as `owner` and syncs owner's assets and those of every partner
who shares with owner: alex and blake (shown in owner's timeline) and casey
(shared, but hidden from the timeline).
  * Assets: POST /search/metadata with `withExif`, asked by each of the four
    users with their own API key (so casey's assets, which owner cannot search,
    are included), all visibilities except `locked`, trash included.
  * `isFavorite` is what owner sees. The server never shows a partner's
    favourite flag to another user (the REST API answers false, and the
    server's sync code sends a constant false for partner assets), so it is
    false for every partner asset. The flag as the partner set it is kept in
    `isFavoriteForItsOwner`. Checked on each run by reading the partners'
    favourites as owner.
  * Stacks: GET /stacks per user. Albums: GET /albums as owner (own albums and
    albums shared with owner) and their contents. An album owner cannot see
    does not exist for owner: its assets have no `albumIds` from it.
  * Partners: GET /partners?direction=shared-with as owner.
  * An album that is shared with owner can hold assets of somebody whose
    library owner's app does not sync (evan's video in `sav album videos`).
    Those are read as owner, through the album. They are not in `assets`;
    their facts are in `saved.assets`.

expectations.json
-----------------
  generatedAt, server, about
  today             the day the relative cases were computed for (host date)
  owners            {key: userId} for owner, alex, blake, casey
  timelinePartners  userIds of the partners shown in owner's timeline
  ownerSets         {name: [keys]}: the libraries each case is computed for
  albums            albums visible to owner: id, albumName, ownerKey, assetIds
  stacks            id, ownerKey, primaryAssetId, assetIds
  stackChildIds     stacked assets that are not their stack's primary asset
  counts            {key: {synced, timelineVisible}} per library
  assets            {assetId: record}, one per asset owner's app can sync:
                    ownerId, ownerKey, originalFileName, type (IMAGE/VIDEO),
                    width, height (as shown: EXIF orientation and edits applied),
                    durationSeconds, fileSizeInByte, make, model, lensModel, iso,
                    fNumber, focalLength, exposureTime (the server's text, e.g.
                    "1/1000" or "2"), latitude, longitude, city, state, country,
                    description, rating, isFavorite, isFavoriteForItsOwner,
                    visibility, isTrashed, stackId, stackPrimaryAssetId,
                    livePhotoVideoId, isEdited, localDateTime, fileCreatedAt,
                    createdAt (upload), albumIds, exifImageWidth,
                    exifImageHeight, exifOrientation, timeZone, set ("extras",
                    "saved" or seed.py's set name), edge (set on the deliberately awkward
                    assets), and `derived`: values computed here from the above
                    (extension, megapixels, aspectRatio, orientation,
                    exposureSeconds, takenLocalDate, hasGps, hasCamera,
                    hasDescription, likelyScreenshot, timelineVisible).
  cases             [{name, case, ownerSet, description, filter, scope,
                      ownerKeys, ownerIds, expectedCount, expectedIds}]
                    `name` is "<case>/<ownerSet>". expectedIds are sorted.
  warnings          things a reader should know (also printed)
  problems          why the script exited with status 1; empty when all is well.
                    Do not test against a file that lists problems.
  saved             saved searches restricted to albums, with sorting (the data
                    of seed_saved.py); see "Saved searches" below.

Filter format
-------------
A filter is a JSON object; every key is a condition and all must hold.
    {}                                        no condition
    {"type": "IMAGE" | "VIDEO"}
    {"extensionIn": ["jpg", "jpeg"]}          lower-cased text after the last dot of the file name
    {"megapixels": RANGE}                     width * height / 1,000,000, not rounded
    {"width": RANGE}, {"height": RANGE}       pixels as shown
    {"orientation": "portrait" | "landscape" | "square"}   height > width | width > height | equal
    {"aspectRatio": {"value": 1.7778, "tolerance": 0.02}}  |width / height - value| <= tolerance
    {"fileSizeBytes": RANGE}
    {"durationSeconds": RANGE}
    {"make" | "model" | "lensModel" | "city" | "state" | "country": {"equals": "text"}}   exact text
    {"iso" | "fNumber" | "focalLength" | "rating": RANGE}
    {"exposureSeconds": RANGE}                exposureTime as a number: "1/1000" -> 0.001, "2" -> 2.0
    {"hasGps": true | false}                  latitude and longitude both present
    {"withinKm": {"label": "Tokyo", "latitude": .., "longitude": .., "radiusKm": 5}}   great-circle distance <= radius
    {"takenYear": 2021}, {"takenMonth": 12}, {"takenBeforeYear": 2022}
    {"takenWithinDays": 30}                   today - 30 days <= taken date <= today
    {"onThisDay": true}                       today's month and day, in an earlier year
    {"uploadedOnOrAfter": "YYYY-MM-DD"}       UTC date of createdAt >= that date
    {"isFavorite": true | false}              as owner sees it
    {"inAnyAlbum": true | false}              albums visible to owner
    {"inAlbum": {"id": "..", "name": ".."}}
    {"albumsAny": ["albumId", ..]}            in at least one of these albums (used by `saved.cases` only)
    {"albumsNone": ["albumId", ..]}           in none of these albums; an asset in no album at all matches
                                              (used by `saved.cases` only)
    {"isStacked": true | false}               member of a stack (primary or not)
    {"hasDescription": true | false}          non-empty description
    {"descriptionContains": "text"}, {"fileNameContains": "text"}   case-insensitive substring
    {"hasCamera": true | false}               make or model present
    {"likelyScreenshot": true | false}        type IMAGE and (lower-cased file name contains "screenshot"
                                              or (file name ends in ".png" and make and model are both empty))
    {"isLivePhoto": true | false}             has a livePhotoVideoId
    {"isEdited": true | false}
    {"not": FILTER}                           true exactly when FILTER is false
RANGE is {"min": a}, {"max": b}, {"min": a, "max": b} or {"equals": c}; bounds are inclusive.

Rules that apply to every case
------------------------------
  * A missing value (null, or empty text) never satisfies a numeric or text
    condition. A "not" case therefore INCLUDES the assets whose value is
    missing: "not in album B" contains assets in no album at all, and a
    "not make X" case would contain assets without any camera data.
  * "Taken" dates are the calendar date of the server's `localDateTime` (the
    wall-clock time where the picture was taken), never of the UTC instant.
  * `scope` says which assets are candidates: "timeline" (the default: not
    archived, not hidden, not in the trash), "archive" or "trash".
  * Stacks are NOT collapsed: every stacked asset that matches is listed. If
    the app shows only a stack's primary asset, subtract `stackChildIds`. The
    seeded stack's three assets are alike in everything a filter looks at
    except name and file size, so they match or miss together.
  * Each case's description names its own assumptions.

The script exits with status 1 when a case finds nothing for every owner set
(the data would not exercise that filter), or when its own results disagree
with the server: the timeline counts per library, and the server's search for
the filters the server also offers.

Saved searches (`saved`)
------------------------
Everything here is found on the server: the three albums by their names, the
member who is no partner by comparing the album's users with owner's partner
lists, circles and squares by the file names the server stores.
  albums            {videos | mixed | shared: {id, name, ownerId, ownerKey,
                    users [{userId, name, role}], assetIds (sorted)}}
  nonPartnerMember  {userId, name, key, assetIds}: the user of `sav album videos`
                    who is neither owner nor a partner of owner in either
                    direction, and that user's assets in the three albums
  assets            {assetId: facts} for every asset that is in one of the three
                    albums or whose file name starts with `sav_`, the non-partner
                    member's included: ownerId, ownerKey, originalFileName, type,
                    albumKeys, timelineVisible, and the values the sort orders use:
                    fileCreatedAt, localDateTime, takenLocalDate, createdAt,
                    fileModifiedAt, fileSizeInByte, width, height, pixels,
                    durationMs, rating
  sorts             the sixteen values `sort` can have
  cases             [{name, what, ownerSet, ownerIds, filter, sort,
                      expectedCount, expectedIds}]
                    `name` is "<what is searched>/<ownerSet>/<sort>".
                    expectedIds is the COMPLETE result IN ORDER. `filter` is in
                    the filter format above. `ownerSet` is one of `ownerSets`, or
                    "album-members": no owner restriction at all, every asset in
                    the chosen album(s) whoever owns it (always together with
                    `albumsAny`); `ownerIds` is null then.
                    As everywhere else, only assets visible in a normal timeline
                    are candidates (not archived, not hidden, not in the trash),
                    and stacks are not collapsed.
  smart             {query, albumKey, albumId, circleIds, squareIds, otherAlbums}:
                    no ranking is expected. A smart search for `query` as owner,
                    restricted to that album, must return every id of circleIds
                    before every id of squareIds (checked here on each run).
                    otherAlbums holds the same for the other two albums.
  serverBehaviour   what the server answered on this run to searches with
                    `albumIds` (flat fields, as owner): whose assets come back
                    from /search/metadata and from /search/smart, and whether two
                    ids mean "in both albums" or "in either"

Sorting (`sort` in saved.cases)
-------------------------------
  takenNewest         calendar day of localDateTime (the day the timeline shows),
                      newest day first; then capture instant (fileCreatedAt, UTC)
                      newest first; then asset id ascending
  takenOldest         that day, oldest first; then capture instant oldest first;
                      then asset id ascending
  uploadedNewest | uploadedOldest        createdAt (the upload)
  modifiedNewest | modifiedOldest        fileModifiedAt
  fileName | fileNameDescending          originalFileName, upper-case ASCII letters
                                         folded to lower case, compared character
                                         by character (code points); A to Z first
                                         for fileName
  fileSizeLargest | fileSizeSmallest     exifInfo.fileSizeInByte
  resolutionHighest | resolutionLowest   width x height of the asset as shown (the
                                         `width` and `height` of `assets`)
  durationLongest | durationShortest     duration in milliseconds
  ratingHighest | ratingLowest           exifInfo.rating
For every order but the two "taken" ones:
  * Assets are ordered by that value in the direction the name says.
  * An asset WITHOUT the value comes after all assets that have one, in BOTH
    directions. Without the value means: no file size, no rating (null), no
    width or height, no upload or modified time, and for the duration null or
    0. A picture therefore has no duration and follows every video, in
    durationLongest as well as in durationShortest.
  * Assets with equal values, and the assets without the value among
    themselves, are ordered by capture instant (fileCreatedAt, UTC) newest
    first, then by asset id ascending (plain string comparison).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys

from common import STATE_DIR, Api, ApiError, base_url, load_manifest

EXPECTATIONS_PATH = STATE_DIR / "expectations.json"
SYNCED_OWNERS = ["owner", "alex", "blake", "casey"]
EARTH_RADIUS_KM = 6371.0088
# "1 MB" / "100 kB" mean different things in decimal and binary units; an asset inside these bands would
# make the two file-size cases depend on that choice.
AMBIGUOUS_SIZE_BANDS = [(100_000, 102_400), (1_000_000, 1_048_576)]

# The data of seed_saved.py, as it is found on the server: the albums by name, the files by the start of their name.
SAVED_ALBUM_NAMES = {"videos": "sav album videos", "mixed": "sav album mixed", "shared": "sav album shared"}
SAVED_PREFIX = "sav_"
SMART_QUERY = "red circle"
SMART_ALBUM_KEY = "mixed"  # owner's own album; its pictures are all owner's
SMART_SHAPES = {"circleIds": "red_circle", "squareIds": "blue_square"}  # part of the file name
ALBUM_MEMBERS = "album-members"  # the owner set without any owner restriction
# sort name -> (value it orders by, largest first?). The two "taken" orders have rules of their own.
SORT_FIELDS = {
    "uploadedNewest": ("uploaded", True),
    "uploadedOldest": ("uploaded", False),
    "modifiedNewest": ("modified", True),
    "modifiedOldest": ("modified", False),
    "fileName": ("fileName", False),
    "fileNameDescending": ("fileName", True),
    "fileSizeLargest": ("fileSize", True),
    "fileSizeSmallest": ("fileSize", False),
    "resolutionHighest": ("resolution", True),
    "resolutionLowest": ("resolution", False),
    "durationLongest": ("duration", True),
    "durationShortest": ("duration", False),
    "ratingHighest": ("rating", True),
    "ratingLowest": ("rating", False),
}
SORTS = ["takenNewest", "takenOldest", *SORT_FIELDS]


# --------------------------------------------------------------------------- #
# Reading the server
# --------------------------------------------------------------------------- #


def search_all(api: Api, body: dict) -> list[dict]:
    items: list[dict] = []
    page = 1
    while page:
        resp = api.post("/search/metadata", {**body, "size": 1000, "page": page})["assets"]
        items += resp["items"]
        page = int(resp["nextPage"]) if resp.get("nextPage") else 0
    return items


def exposure_seconds(text: str | None) -> float | None:
    """The server stores the shutter speed as text: "1/1000", "1/60", "2", "0.5"."""
    if not text:
        return None
    try:
        if "/" in text:
            top, bottom = text.split("/", 1)
            return float(top) / float(bottom)
        return float(text)
    except (ValueError, ZeroDivisionError):
        return None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, l1, p2, l2 = map(math.radians, (lat1, lon1, lat2, lon2))
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin((l2 - l1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def likely_screenshot(asset_type: str, file_name: str, make: str | None, model: str | None) -> bool:
    if asset_type != "IMAGE":
        return False
    if "screenshot" in file_name.lower():
        return True
    return file_name.endswith(".png") and not make and not model


def collect(manifest: dict, base: str) -> dict:
    users = manifest["users"]
    apis = {key: Api(base, api_key=users[key]["apiKey"]) for key in SYNCED_OWNERS}
    owner_api = apis["owner"]
    owners = {key: users[key]["id"] for key in SYNCED_OWNERS}
    key_of = {user_id: key for key, user_id in owners.items()}

    # Who shares with owner, and who is shown in owner's timeline.
    incoming = {p["id"]: bool(p.get("inTimeline")) for p in owner_api.get("/partners", direction="shared-with")}
    not_sharing = [key for key in SYNCED_OWNERS[1:] if owners[key] not in incoming]
    if not_sharing:
        raise SystemExit(f"these users do not share with owner (any more): {not_sharing}; run seed.py")
    unknown = [user_id for user_id in incoming if user_id not in key_of]
    if unknown:
        raise SystemExit(f"owner has partners this script does not know: {unknown}")
    timeline_partners = [owners[key] for key in SYNCED_OWNERS[1:] if incoming[owners[key]]]

    # Every asset, read by its own owner. No `visibility` means timeline + archive + hidden.
    raw: dict[str, dict] = {}
    for key in SYNCED_OWNERS:
        for item in search_all(apis[key], {"withExif": True, "withDeleted": True}):
            if item["ownerId"] == owners[key]:
                raw[item["id"]] = item

    # Favourites as owner sees them: a partner's flag must come back false.
    leaked = []
    for item in raw.values():
        if item["ownerId"] != owners["owner"] and item["isFavorite"]:
            if owner_api.get(f"/assets/{item['id']}")["isFavorite"]:
                leaked.append(item["originalFileName"])
    if leaked:
        raise SystemExit(f"the server shows partners' favourites to owner, which v3.4.2 should not do: {leaked}")

    stacks = []
    stack_of: dict[str, dict] = {}
    for key in SYNCED_OWNERS:
        for stack in apis[key].get("/stacks"):
            entry = {
                "id": stack["id"],
                "ownerKey": key,
                "primaryAssetId": stack["primaryAssetId"],
                "assetIds": sorted(a["id"] for a in stack["assets"]),
            }
            stacks.append(entry)
            for asset_id in entry["assetIds"]:
                stack_of[asset_id] = entry

    albums = []
    albums_of: dict[str, list[str]] = {}
    album_users: dict[str, list[dict]] = {}
    # Assets in an album owner can read that belong to nobody whose library is synced, as owner reads them.
    raw_album_only: dict[str, dict] = {}
    for album in owner_api.get("/albums"):
        album_owner = next((u["user"]["id"] for u in album["albumUsers"] if u["role"] == "owner"), None)
        inside = search_all(owner_api, {"albumIds": [album["id"]], "withDeleted": True, "withExif": True})
        members = sorted(i["id"] for i in inside)
        albums.append(
            {
                "id": album["id"],
                "albumName": album["albumName"],
                "ownerId": album_owner,
                "ownerKey": key_of.get(album_owner),
                "sharedWithOwner": album_owner != owners["owner"],
                "assetCountOnServer": album["assetCount"],
                "assetIds": members,
            }
        )
        album_users[album["id"]] = [{"userId": u["user"]["id"], "name": u["user"]["name"], "role": u["role"]} for u in album["albumUsers"]]
        for asset_id in members:
            albums_of.setdefault(asset_id, []).append(album["id"])
        raw_album_only.update({i["id"]: i for i in inside if i["ownerId"] not in key_of})

    seeded = {a["id"]: a["set"] for a in manifest["assets"]}
    extras = {a["id"]: a for a in manifest.get("extras", {}).get("assets", [])}
    saved_ids = set(manifest.get("saved", {}).get("assetIds", {}).values())
    # Names for people outside the synced libraries (the manifest knows every test user).
    any_key_of = {user["id"]: key for key, user in users.items()}

    def record(asset_id: str, item: dict) -> dict:
        exif = item.get("exifInfo") or {}
        name = item["originalFileName"]
        width, height = item["width"], item["height"]
        has_size = bool(width) and bool(height)
        latitude, longitude = exif.get("latitude"), exif.get("longitude")
        make, model = exif.get("make") or None, exif.get("model") or None
        description = exif.get("description") or None
        own = item["ownerId"] == owners["owner"]
        stack = stack_of.get(asset_id)
        return {
            "id": asset_id,
            "ownerId": item["ownerId"],
            "ownerKey": any_key_of.get(item["ownerId"]),
            "originalFileName": name,
            "type": item["type"],
            "width": width,
            "height": height,
            "durationSeconds": item["duration"] / 1000 if item["duration"] is not None else None,
            "fileSizeInByte": exif.get("fileSizeInByte"),
            "make": make,
            "model": model,
            "lensModel": exif.get("lensModel") or None,
            "iso": exif.get("iso"),
            "fNumber": exif.get("fNumber"),
            "focalLength": exif.get("focalLength"),
            "exposureTime": exif.get("exposureTime") or None,
            "latitude": latitude,
            "longitude": longitude,
            "city": exif.get("city") or None,
            "state": exif.get("state") or None,
            "country": exif.get("country") or None,
            "description": description,
            "rating": exif.get("rating"),
            "isFavorite": bool(item["isFavorite"]) if own else False,
            "isFavoriteForItsOwner": bool(item["isFavorite"]),
            "visibility": item["visibility"],
            "isTrashed": bool(item["isTrashed"]),
            "stackId": stack["id"] if stack else None,
            "stackPrimaryAssetId": stack["primaryAssetId"] if stack else None,
            "livePhotoVideoId": item.get("livePhotoVideoId"),
            "isEdited": bool(item["isEdited"]),
            "localDateTime": item["localDateTime"],
            "fileCreatedAt": item["fileCreatedAt"],
            "createdAt": item["createdAt"],
            "albumIds": sorted(albums_of.get(asset_id, [])),
            "exifImageWidth": exif.get("exifImageWidth"),
            "exifImageHeight": exif.get("exifImageHeight"),
            "exifOrientation": exif.get("orientation"),
            "timeZone": exif.get("timeZone"),
            "set": "extras" if asset_id in extras else ("saved" if asset_id in saved_ids else seeded.get(asset_id)),
            "edge": extras[asset_id]["intended"]["edge"] if asset_id in extras else None,
            "derived": {
                "extension": name.rsplit(".", 1)[1].lower() if "." in name else "",
                "megapixels": width * height / 1_000_000 if has_size else None,
                "aspectRatio": width / height if has_size else None,
                "orientation": (("portrait" if height > width else "landscape" if width > height else "square") if has_size else None),
                "exposureSeconds": exposure_seconds(exif.get("exposureTime")),
                "takenLocalDate": item["localDateTime"][:10],
                "hasGps": latitude is not None and longitude is not None,
                "hasCamera": bool(make or model),
                "hasDescription": bool(description),
                "likelyScreenshot": likely_screenshot(item["type"], name, make, model),
                "timelineVisible": item["visibility"] == "timeline" and not item["isTrashed"],
            },
        }

    assets = {asset_id: record(asset_id, item) for asset_id, item in sorted(raw.items())}

    return {
        "owners": owners,
        "timelinePartners": timeline_partners,
        "albums": sorted(albums, key=lambda a: a["albumName"]),
        "stacks": stacks,
        "stackChildIds": sorted(i for s in stacks for i in s["assetIds"] if i != s["primaryAssetId"]),
        "assets": assets,
        # For the `saved` part only; main() does not write these three as they are.
        "raw": {**raw_album_only, **raw},
        "albumOnlyAssets": {asset_id: record(asset_id, item) for asset_id, item in sorted(raw_album_only.items())},
        "albumUsers": album_users,
    }


# --------------------------------------------------------------------------- #
# Evaluating a filter
# --------------------------------------------------------------------------- #


def in_range(value, rng: dict) -> bool:
    if value is None:
        return False
    if "equals" in rng and value != rng["equals"]:
        return False
    if "min" in rng and value < rng["min"]:
        return False
    if "max" in rng and value > rng["max"]:
        return False
    return True


def text_equals(value, cond: dict) -> bool:
    return value is not None and value == cond["equals"]


def contains(value, needle: str) -> bool:
    return value is not None and needle.lower() in value.lower()


def taken(asset: dict) -> dt.date:
    return dt.date.fromisoformat(asset["derived"]["takenLocalDate"])


def condition_holds(asset: dict, key: str, want, today: dt.date) -> bool:
    d = asset["derived"]
    if key == "not":
        return not matches(asset, want, today)
    if key == "type":
        return asset["type"] == want
    if key == "extensionIn":
        return d["extension"] in want
    if key == "megapixels":
        return in_range(d["megapixels"], want)
    if key in ("width", "height", "iso", "fNumber", "focalLength", "rating", "durationSeconds"):
        return in_range(asset[key], want)
    if key == "fileSizeBytes":
        return in_range(asset["fileSizeInByte"], want)
    if key == "exposureSeconds":
        return in_range(d["exposureSeconds"], want)
    if key == "orientation":
        return d["orientation"] == want
    if key == "aspectRatio":
        return d["aspectRatio"] is not None and abs(d["aspectRatio"] - want["value"]) <= want["tolerance"]
    if key in ("make", "model", "lensModel", "city", "state", "country"):
        return text_equals(asset[key], want)
    if key == "hasGps":
        return d["hasGps"] == want
    if key == "withinKm":
        if not d["hasGps"]:
            return False
        return haversine_km(asset["latitude"], asset["longitude"], want["latitude"], want["longitude"]) <= want["radiusKm"]
    if key == "takenYear":
        return taken(asset).year == want
    if key == "takenMonth":
        return taken(asset).month == want
    if key == "takenBeforeYear":
        return taken(asset).year < want
    if key == "takenWithinDays":
        return today - dt.timedelta(days=want) <= taken(asset) <= today
    if key == "onThisDay":
        date = taken(asset)
        return ((date.month, date.day) == (today.month, today.day) and date.year < today.year) == want
    if key == "uploadedOnOrAfter":
        return asset["createdAt"][:10] >= want
    if key == "isFavorite":
        return asset["isFavorite"] == want
    if key == "inAnyAlbum":
        return bool(asset["albumIds"]) == want
    if key == "inAlbum":
        return want["id"] in asset["albumIds"]
    if key == "albumsAny":
        return any(album_id in asset["albumIds"] for album_id in want)
    if key == "albumsNone":
        return not any(album_id in asset["albumIds"] for album_id in want)
    if key == "isStacked":
        return (asset["stackId"] is not None) == want
    if key == "hasDescription":
        return d["hasDescription"] == want
    if key == "descriptionContains":
        return contains(asset["description"], want)
    if key == "fileNameContains":
        return contains(asset["originalFileName"], want)
    if key == "hasCamera":
        return d["hasCamera"] == want
    if key == "likelyScreenshot":
        return d["likelyScreenshot"] == want
    if key == "isLivePhoto":
        return (asset["livePhotoVideoId"] is not None) == want
    if key == "isEdited":
        return asset["isEdited"] == want
    raise ValueError(f"unknown filter condition {key!r}")


def matches(asset: dict, flt: dict, today: dt.date) -> bool:
    return all(condition_holds(asset, key, want, today) for key, want in flt.items())


def in_scope(asset: dict, scope: str) -> bool:
    if scope == "timeline":
        return asset["derived"]["timelineVisible"]
    if scope == "archive":
        return asset["visibility"] == "archive" and not asset["isTrashed"]
    if scope == "trash":
        return asset["isTrashed"]
    raise ValueError(scope)


def expected_ids(assets: dict, owner_keys: list[str], flt: dict, scope: str, today: dt.date) -> list[str]:
    return sorted(
        asset_id
        for asset_id, asset in assets.items()
        if asset["ownerKey"] in owner_keys and in_scope(asset, scope) and matches(asset, flt, today)
    )


# --------------------------------------------------------------------------- #
# The cases
# --------------------------------------------------------------------------- #

INCLUSIVE = "Bounds are inclusive; an asset without the value never matches."


def build_cases(manifest: dict, data: dict, today: dt.date) -> list[dict]:
    extras = manifest["extras"]
    word = extras["descriptionWord"]
    lens = extras["lenses"][0]
    tokyo = manifest["cities"]["Tokyo"]
    london = manifest["cities"]["London"]
    make, model = "Apple", "ILCE-7M4"

    def album(name: str) -> dict:
        found = [a for a in data["albums"] if a["albumName"] == name]
        if len(found) != 1:
            raise SystemExit(f"owner should see exactly one album called {name!r}, found {len(found)}; run seed_extras.py")
        return {"id": found[0]["id"], "name": name}

    album_a, album_b = album("adv album A"), album("adv album B")
    uploads = sorted(a["createdAt"] for a in data["assets"].values())
    upload_day = uploads[-1][:10]
    boundary = dt.datetime.fromisoformat(upload_day + "T00:00:00+00:00")
    nearest_h = min(abs((dt.datetime.fromisoformat(u.replace("Z", "+00:00")) - boundary).total_seconds()) for u in uploads) / 3600

    cases: list[dict] = []

    def case(name: str, description: str, flt: dict, scope: str = "timeline") -> None:
        cases.append({"case": name, "description": description, "filter": flt, "scope": scope})

    # --- library alone, type, format ---------------------------------------
    case("all", "No filter: every timeline-visible asset of the chosen libraries (archived, hidden and trashed assets are never candidates).", {})
    case("type-photo", "Photos only.", {"type": "IMAGE"})
    case("type-video", "Videos only. The hidden motion video of the Live Photo is not a candidate.", {"type": "VIDEO"})
    case("ext-png", "File extension png (lower-cased text after the last dot).", {"extensionIn": ["png"]})
    case("format-jpeg", "Format group JPEG: extension jpg or jpeg.", {"extensionIn": ["jpg", "jpeg"]})
    case("format-webp-tiff", "The other still formats in the data set: extension webp, tif or tiff.", {"extensionIn": ["webp", "tif", "tiff"]})

    # --- dimensions ---------------------------------------------------------
    dims = "Uses width and height as the server reports them on the asset (EXIF orientation and edits applied)."
    case("megapixels-min-10", f"At least 10 megapixels (width x height / 1,000,000, not rounded). {dims} 3000x3000 is 9.0 and does not match. {INCLUSIVE}",
         {"megapixels": {"min": 10}})
    case("megapixels-max-1", "At most 1 megapixel (width x height / 1,000,000, not rounded). The 1024x1024 themed images are 1.048576 MP and do NOT match; "
         f"an app that rounds, or counts 1024x1024 as one megapixel, will differ on exactly those. {INCLUSIVE}", {"megapixels": {"max": 1}})
    case("megapixels-max-0.5", f"At most 0.5 megapixels: the same idea with no asset near the threshold. {INCLUSIVE}", {"megapixels": {"max": 0.5}})
    case("width-min-4000", f"Width of at least 4000 pixels. {dims} {INCLUSIVE}", {"width": {"min": 4000}})
    case("orientation-portrait", f"Height greater than width, photos and videos. {dims} adv_ow_13_exifrot6.jpg is portrait only through its EXIF orientation.",
         {"orientation": "portrait"})
    case("orientation-landscape", f"Width greater than height, photos and videos. {dims}", {"orientation": "landscape"})
    case("orientation-square", "Width equal to height.", {"orientation": "square"})
    case("aspect-16x9", "Aspect ratio about 16:9: |width / height - 16/9| <= 0.02. A 9:16 portrait asset (ratio 0.5625) does not match.",
         {"aspectRatio": {"value": round(16 / 9, 4), "tolerance": 0.02}})

    # --- file size, duration ------------------------------------------------
    case("size-min-1mb", f"File size of at least 1 MB, taken as 1,000,000 bytes. No asset lies between 1,000,000 and 1,048,576 bytes, so 1 MiB gives the same result. {INCLUSIVE}",
         {"fileSizeBytes": {"min": 1_000_000}})
    case("size-max-100kb", f"File size of at most 100 kB, taken as 100,000 bytes. No asset lies between 100,000 and 102,400 bytes. {INCLUSIVE}",
         {"fileSizeBytes": {"max": 100_000}})
    case("duration-min-5s", f"Video duration of at least 5 s. Photos have no duration and never match. No video is exactly 5 s long. {INCLUSIVE}",
         {"durationSeconds": {"min": 5}})
    case("duration-1-to-5s", f"Video duration between 1 and 5 s. No video is exactly 1 or 5 s long. {INCLUSIVE}", {"durationSeconds": {"min": 1, "max": 5}})

    # --- camera -------------------------------------------------------------
    case("make-apple", f"Camera make is exactly {make!r}.", {"make": {"equals": make}})
    case("make-canon", "Camera make is exactly 'Canon': two models (EOS R5 and EOS R6) share this make.", {"make": {"equals": "Canon"}})
    case("model-ilce-7m4", f"Camera model is exactly {model!r}.", {"model": {"equals": model}})
    case("lens-zoom", f"Lens model is exactly {lens!r}.", {"lensModel": {"equals": lens}})
    case("iso-100-800", f"ISO between 100 and 800. {INCLUSIVE}", {"iso": {"min": 100, "max": 800}})
    case("aperture-max-2.8", f"Aperture f/2.8 or wider: f-number <= 2.8. {INCLUSIVE}", {"fNumber": {"max": 2.8}})
    case("focal-min-100", f"Focal length of at least 100 mm. {INCLUSIVE}", {"focalLength": {"min": 100}})
    case("shutter-max-1-500", f"Shutter speed of 1/500 s or faster: exposure time <= 0.002 s. {INCLUSIVE}", {"exposureSeconds": {"max": 0.002}})
    case("shutter-min-1s", f"Shutter speed of 1 s or slower: exposure time >= 1 s. {INCLUSIVE}", {"exposureSeconds": {"min": 1}})
    case("has-camera", "Has camera details: make or model present.", {"hasCamera": True})
    case("no-camera", "No camera details: neither make nor model.", {"hasCamera": False})

    # --- place --------------------------------------------------------------
    case("gps-yes", "Has a GPS position (latitude and longitude).", {"hasGps": True})
    case("gps-no", "Has no GPS position.", {"hasGps": False})
    radius = "Great-circle distance on a sphere of radius 6371.0088 km; an asset without a position never matches."
    case("within-5km-tokyo", f"Within 5 km of the Tokyo city point. Extras sit at 0, 1.5 and 3 km (match) and at 12 km (no match), so the formula does not matter. {radius}",
         {"withinKm": {"label": "Tokyo", "latitude": tokyo["latitude"], "longitude": tokyo["longitude"], "radiusKm": 5}})
    case("within-5km-london", f"Within 5 km of the London city point. One extra is 10 km north of it (no match). {radius}",
         {"withinKm": {"label": "London", "latitude": london["latitude"], "longitude": london["longitude"], "radiusKm": 5}})
    case("country-japan", "Country is exactly 'Japan' (the server's reverse geocoding).", {"country": {"equals": "Japan"}})
    case("state-england", "State is exactly 'England'.", {"state": {"equals": "England"}})
    case("city-london", "City is exactly 'London'. The asset 10 km north of the centre resolved to another place and does not match.", {"city": {"equals": "London"}})

    # --- dates --------------------------------------------------------------
    local = "Uses the calendar date of the server's localDateTime."
    case("taken-year-2021", f"Taken in 2021. {local}", {"takenYear": 2021})
    case("taken-year-2024", f"Taken in 2024. {local} adv_ow_14_localdate_tz9.jpg was taken on 1 January 2024 at 02:00 local time (UTC+9), "
         "which is still 31 December 2023 in UTC: it matches here.", {"takenYear": 2024})
    case("taken-december", f"Taken in December of any year. {local} adv_ow_14_localdate_tz9.jpg (see taken-year-2024) is January, not December.", {"takenMonth": 12})
    case("taken-last-30-days", f"Taken in the last 30 days: {today - dt.timedelta(days=30)} <= date <= {today} (today on the host when this file was made), both inclusive. "
         f"{local} The extras sit 2 to 25 days and 45 days before the day seed_extras.py last ran.", {"takenWithinDays": 30})
    case("taken-last-7-days", f"Taken in the last 7 days: {today - dt.timedelta(days=7)} <= date <= {today}, both inclusive. {local} The extras sit 2 to 5 days and 12 or more days before the day seed_extras.py last ran.",
         {"takenWithinDays": 7})
    case("on-this-day", f"On this day in earlier years: month and day equal to {today:%m-%d}, year before {today.year}. {local}", {"onThisDay": True})
    case("uploaded-recently", f"Uploaded on or after {upload_day}: UTC date of createdAt. This is the day of the newest upload; "
         f"the nearest upload is {nearest_h:.1f} h away from {upload_day}T00:00Z" + (", so a time zone can change the result." if nearest_h < 14 else "."),
         {"uploadedOnOrAfter": upload_day})

    # --- flags, albums, stacks, text ---------------------------------------
    case("favourites", "Favourites as owner sees them: only owner's own assets can be favourites. A partner's favourites are not visible to owner "
         "(see isFavoriteForItsOwner), so this is empty for partner libraries.", {"isFavorite": True})
    case("not-favourites", "Not a favourite for owner: includes every partner asset.", {"isFavorite": False})
    case("in-any-album", "In at least one album that owner can see (own albums and albums shared with owner).", {"inAnyAlbum": True})
    case("in-no-album", "In no album that owner can see. adv_ax_06_wide_16x9.jpg is only in an album alex keeps private, so it matches.", {"inAnyAlbum": False})
    case("in-album-a", "In the album 'adv album A' (owner's; holds one asset of alex).", {"inAlbum": album_a})
    case("not-in-album-a", "Not in 'adv album A': includes assets in other albums and in no album.", {"not": {"inAlbum": album_a}})
    case("stacked", "Member of a stack, primary asset or not. All three assets of the stack are listed; see stackChildIds.", {"isStacked": True})
    case("has-description", "Has a non-empty description.", {"hasDescription": True})
    case("no-description", "Has no description (missing or empty).", {"hasDescription": False})
    case("description-contains-word", f"Description contains {word!r}, case-insensitive. The archived and the trashed asset carry the word too and are not candidates.",
         {"descriptionContains": word})
    case("rating-min-4", f"Rating of 4 or 5. Unrated assets never match. Ratings set by a partner on their own assets are visible to owner. {INCLUSIVE}", {"rating": {"min": 4}})
    case("rating-5", "Rating exactly 5.", {"rating": {"equals": 5}})
    case("likely-screenshot", "Likely screenshot: type IMAGE and (lower-cased file name contains 'screenshot' or (file name ends in '.png' and make and model are both empty)). "
         "adv_ow_34_screenshot_named.jpg matches by name although it has camera data; PNG files with camera data do not match.", {"likelyScreenshot": True})
    case("name-contains-adv", "File name contains 'adv_', case-insensitive, the underscore taken literally.", {"fileNameContains": "adv_"})
    case("live-photo", "Live Photos: the still image that has a motion video linked to it.", {"isLivePhoto": True})
    case("edited", "Edited on the server (isEdited).", {"isEdited": True})

    # --- combinations -------------------------------------------------------
    case("combo-video-long-large", "Videos of at least 5 s AND at least 1,000,000 bytes. No video is exactly 5 s or within 5 % of 1 MB, so 'longer than' and 'at least' agree.",
         {"type": "VIDEO", "durationSeconds": {"min": 5}, "fileSizeBytes": {"min": 1_000_000}})
    case("combo-photo-iso-800-no-album", "Photos with ISO >= 800 that are in no album owner can see. Photos without an ISO value never match.",
         {"type": "IMAGE", "iso": {"min": 800}, "inAnyAlbum": False})
    case("combo-portrait-apple-before-2022", f"Portrait photos with make {make!r} taken before 2022 (year of the local date < 2022). {dims}",
         {"type": "IMAGE", "orientation": "portrait", "make": {"equals": make}, "takenBeforeYear": 2022})

    # --- exclusions ---------------------------------------------------------
    case("exclude-screenshots", "Everything that is not a likely screenshot (videos included).", {"not": {"likelyScreenshot": True}})
    case("exclude-album-b", "Not in 'adv album B': includes assets in other albums and assets in no album at all.", {"not": {"inAlbum": album_b}})
    case("exclude-name-bulk", "File name does not contain 'bulk', case-insensitive.", {"not": {"fileNameContains": "bulk"}})

    # --- other scopes -------------------------------------------------------
    case("archived", "Archived assets (scope 'archive'), no further condition. Only owner has one.", {}, scope="archive")
    case("trashed", "Assets in the trash (scope 'trash'), no further condition. Only owner has one.", {}, scope="trash")
    return cases


# What the server's own search can answer with the same meaning, for the libraries it searches as owner
# (owner + partners shown in the timeline). Used by cross_check() to test the Python above against the server.
SERVER_CROSS_CHECKS = {
    "all": {},
    "type-photo": {"type": "IMAGE"},
    "type-video": {"type": "VIDEO"},
    "make-apple": {"make": "Apple"},
    "make-canon": {"make": "Canon"},
    "model-ilce-7m4": {"model": "ILCE-7M4"},
    "country-japan": {"country": "Japan"},
    "state-england": {"state": "England"},
    "city-london": {"city": "London"},
    "rating-5": {"rating": 5},
    "name-contains-adv": {"originalFileName": "adv_"},  # `_` is a wildcard for the server; no other name has "adv" in it
    "live-photo": {"isMotion": True},
}


def cross_check(owner_api: Api, records: list[dict], manifest: dict, data: dict) -> list[str]:
    """Compares the results above with what the server itself answers as owner. Returns the disagreements."""
    problems = []
    by_name = {r["name"]: r for r in records}

    # 1. The server's timeline counts, per library (owner may ask for any sharing partner's timeline, casey's too).
    def bucket_total(**query) -> int:
        return sum(bucket["count"] for bucket in owner_api.get("/timeline/buckets", **query))

    assets = data["assets"].values()
    for key, user_id in data["owners"].items():
        mine = [a for a in assets if a["ownerKey"] == key]
        want = sum(a["derived"]["timelineVisible"] for a in mine)
        got = bucket_total(visibility="timeline") if key == "owner" else bucket_total(visibility="timeline", userId=user_id)
        if got != want:
            problems.append(f"timeline of {key}: the server counts {got}, expected {want}")
    own = [a for a in assets if a["ownerKey"] == "owner"]
    children = sum(a["derived"]["timelineVisible"] and a["id"] in data["stackChildIds"] for a in own)
    for label, got, want in (
        ("owner's timeline with stacks collapsed", bucket_total(visibility="timeline", withStacked="true"), sum(a["derived"]["timelineVisible"] for a in own) - children),
        ("owner's archive", bucket_total(visibility="archive"), sum(in_scope(a, "archive") for a in own)),
        ("owner's trash", bucket_total(isTrashed="true"), sum(in_scope(a, "trash") for a in own)),
    ):
        if got != want:
            problems.append(f"{label}: the server counts {got}, expected {want}")

    # 2. The server's search, for the filters it has.
    checks = dict(SERVER_CROSS_CHECKS)
    checks["lens-zoom"] = {"lensModel": manifest["extras"]["lenses"][0]}
    checks["description-contains-word"] = {"description": manifest["extras"]["descriptionWord"]}
    for name, body in checks.items():
        record = by_name[f"{name}/timeline"]
        got = sorted(i["id"] for i in search_all(owner_api, {**body, "visibility": "timeline"}))
        if got != record["expectedIds"]:
            only_server = len(set(got) - set(record["expectedIds"]))
            only_here = len(set(record["expectedIds"]) - set(got))
            problems.append(f"{name}: server search finds {len(got)}, expected {record['expectedCount']} ({only_server} only on the server, {only_here} only here)")
    return problems


# --------------------------------------------------------------------------- #
# Saved searches: albums and sorting
# --------------------------------------------------------------------------- #


def instant(text: str | None) -> dt.datetime | None:
    """A server timestamp ("2022-07-01T16:00:00.000Z") as a point in time."""
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00")) if text else None


def ascii_lower(text: str) -> str:
    """Folds A-Z to a-z and leaves every other character alone."""
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in text)


def sort_values(item: dict) -> dict:
    """What the sort orders look at, straight from the asset as the server returns it. None = the asset has no such value."""
    exif = item.get("exifInfo") or {}
    width, height = item.get("width"), item.get("height")
    return {
        "id": item["id"],
        "taken": instant(item["fileCreatedAt"]),
        "localDay": item["localDateTime"][:10],
        "uploaded": instant(item.get("createdAt")),
        "modified": instant(item.get("fileModifiedAt")),
        "fileName": ascii_lower(item["originalFileName"]),
        "fileSize": exif.get("fileSizeInByte"),
        "resolution": width * height if width and height else None,
        "duration": item.get("duration") or None,  # null and 0 both mean "no duration"
        "rating": exif.get("rating"),
    }


def sort_ids(values: list[dict], sort: str) -> list[str]:
    """The ordering rules of "Sorting" at the top, one stable pass per rule, the last rule first."""
    by_id = sorted(values, key=lambda v: v["id"])
    if sort == "takenOldest":
        oldest_first = sorted(by_id, key=lambda v: v["taken"])
        return [v["id"] for v in sorted(oldest_first, key=lambda v: v["localDay"])]
    # Python's sort keeps the order of equal elements with reverse=True too.
    newest_first = sorted(by_id, key=lambda v: v["taken"], reverse=True)
    if sort == "takenNewest":
        return [v["id"] for v in sorted(newest_first, key=lambda v: v["localDay"], reverse=True)]
    field, largest_first = SORT_FIELDS[sort]
    with_value = sorted((v for v in newest_first if v[field] is not None), key=lambda v: v[field], reverse=largest_first)
    without_value = [v for v in newest_first if v[field] is None]
    return [v["id"] for v in with_value + without_value]


def build_saved(manifest: dict, data: dict, owner_sets: dict, owner_api: Api, today: dt.date) -> tuple[dict, list[str], list[str]]:
    """The `saved` part of the file. Returns (saved, problems, lines to print)."""
    problems: list[str] = []
    notes: list[str] = []
    owners = data["owners"]
    everything = {**data["albumOnlyAssets"], **data["assets"]}  # records in the format the filters read
    values = {asset_id: sort_values(item) for asset_id, item in data["raw"].items()}

    def name_of(asset_id: str) -> str:
        return everything[asset_id]["originalFileName"]

    # --- The three albums, found by name ---------------------------------------
    albums: dict[str, dict] = {}
    for key, name in SAVED_ALBUM_NAMES.items():
        found = [a for a in data["albums"] if a["albumName"] == name]
        if len(found) != 1:
            raise SystemExit(f"owner should see exactly one album called {name!r}, found {len(found)}; run python3 seed_saved.py first")
        albums[key] = {
            "id": found[0]["id"],
            "name": name,
            "ownerId": found[0]["ownerId"],
            "ownerKey": found[0]["ownerKey"],
            "users": data["albumUsers"][found[0]["id"]],
            "assetIds": found[0]["assetIds"],
        }
    videos_id, mixed_id, shared_id = (albums[key]["id"] for key in ("videos", "mixed", "shared"))

    # --- The member who is no partner of owner in either direction ----------------
    partner_ids = {p["id"] for direction in ("shared-with", "shared-by") for p in owner_api.get("/partners", direction=direction)}
    outsiders = [u for u in albums["videos"]["users"] if u["userId"] != owners["owner"] and u["userId"] not in partner_ids]
    if len(outsiders) != 1:
        raise SystemExit(f"{SAVED_ALBUM_NAMES['videos']!r} should have exactly one user who is no partner of owner, found {len(outsiders)}; run python3 seed_saved.py")
    member = outsiders[0]
    member_key = next((key for key, user in manifest["users"].items() if user["id"] == member["userId"]), None)
    in_albums = sorted({asset_id for album in albums.values() for asset_id in album["assetIds"]})
    member_assets = [asset_id for asset_id in in_albums if everything[asset_id]["ownerId"] == member["userId"]]

    def facts(asset_id: str) -> dict:
        asset, value, item = everything[asset_id], values[asset_id], data["raw"][asset_id]
        return {
            "id": asset_id,
            "ownerId": asset["ownerId"],
            "ownerKey": asset["ownerKey"],
            "originalFileName": asset["originalFileName"],
            "type": asset["type"],
            "albumKeys": [key for key, album in albums.items() if album["id"] in asset["albumIds"]],
            "timelineVisible": asset["derived"]["timelineVisible"],
            "fileCreatedAt": item["fileCreatedAt"],
            "localDateTime": item["localDateTime"],
            "takenLocalDate": value["localDay"],
            "createdAt": item.get("createdAt"),
            "fileModifiedAt": item.get("fileModifiedAt"),
            "fileSizeInByte": value["fileSize"],
            "width": asset["width"],
            "height": asset["height"],
            "pixels": value["resolution"],
            "durationMs": item.get("duration"),
            "rating": value["rating"],
        }

    named_sav = [asset_id for asset_id, asset in everything.items() if asset["originalFileName"].startswith(SAVED_PREFIX)]
    saved_assets = {asset_id: facts(asset_id) for asset_id in sorted({*in_albums, *named_sav})}

    # --- The cases ---------------------------------------------------------------
    cases: list[dict] = []

    def case(name: str, owner_set: str, sort: str, flt: dict, what: str) -> list[str]:
        if sort not in SORTS:
            raise ValueError(f"unknown sort {sort!r}")
        keys = None if owner_set == ALBUM_MEMBERS else owner_sets[owner_set]
        if keys is None and "albumsAny" not in flt:
            raise ValueError(f"{name}: {ALBUM_MEMBERS} needs an albumsAny condition")
        chosen = [a for a in everything.values() if (keys is None or a["ownerKey"] in keys) and in_scope(a, "timeline") and matches(a, flt, today)]
        ids = sort_ids([values[a["id"]] for a in chosen], sort)
        cases.append(
            {
                "name": f"{name}/{owner_set}/{sort}",
                "what": what,
                "ownerSet": owner_set,
                "ownerIds": None if keys is None else [owners[k] for k in keys],
                "filter": flt,
                "sort": sort,
                "expectedCount": len(ids),
                "expectedIds": ids,
            }
        )
        return ids

    whose = {
        ALBUM_MEMBERS: "whoever the owner is",
        "owner": "owner's own only",
        "alex": "alex's only",
        "owner+alex": "owner's and alex's only",
        "timeline": "of owner and the partners shown in the timeline only",
    }
    by_duration = {"durationLongest": "longest first", "durationShortest": "shortest first"}

    # 1 and 2: the videos of the videos album, for everybody in it and for the usual libraries.
    album_videos = {"albumsAny": [videos_id], "type": "VIDEO"}
    for owner_set in (ALBUM_MEMBERS, "owner", "alex", "owner+alex", "timeline"):
        for sort, order in by_duration.items():
            case("videos-album-videos", owner_set, sort, album_videos, f"Videos in '{SAVED_ALBUM_NAMES['videos']}', {whose[owner_set]}, {order}.")

    # 3: a shortest and a longest duration. Bounds are inclusive; one video sits exactly on each bound.
    for sort, order in by_duration.items():
        case("videos-album-min-6s", ALBUM_MEMBERS, sort, {**album_videos, "durationSeconds": {"min": 6}},
             f"Videos in '{SAVED_ALBUM_NAMES['videos']}' of at least 6 s (the 6 s video is the non-partner member's and counts), {order}.")
    for sort, order in by_duration.items():
        case("videos-album-max-8s", ALBUM_MEMBERS, sort, {**album_videos, "durationSeconds": {"max": 8}},
             f"Videos in '{SAVED_ALBUM_NAMES['videos']}' of at most 8 s (the 8 s video counts), {order}.")
    for owner_set in (ALBUM_MEMBERS, "timeline"):
        case("videos-album-6s-to-14s", owner_set, "durationShortest", {**album_videos, "durationSeconds": {"min": 6, "max": 14}},
             f"Videos in '{SAVED_ALBUM_NAMES['videos']}' of 6 to 14 s, {whose[owner_set]}, shortest first.")

    # 4: two albums, an asset in either counts (three videos are in both and must appear once).
    either = {"albumsAny": [videos_id, mixed_id]}
    two = f"Everything in '{SAVED_ALBUM_NAMES['videos']}' or '{SAVED_ALBUM_NAMES['mixed']}' (in at least one of them)"
    orders = {
        "fileSizeLargest": "largest file first",
        "fileSizeSmallest": "smallest file first",
        "resolutionHighest": "most pixels first (several videos have equal pixel counts: those are ordered by capture instant, newest first)",
        "takenOldest": "oldest calendar day first",
        "fileName": "by file name from A to Z ignoring case (blake's files are tagged BK in upper case)",
    }
    for owner_set in (ALBUM_MEMBERS, "owner"):
        for sort, order in orders.items():
            case("videos-or-mixed", owner_set, sort, either, f"{two}, {whose[owner_set]}, {order}.")

    # 5: in one album and not in another. Pictures have no duration: they follow the videos in both directions.
    only_videos = {"albumsAny": [videos_id], "albumsNone": [mixed_id]}
    one = f"Everything in '{SAVED_ALBUM_NAMES['videos']}' that is not in '{SAVED_ALBUM_NAMES['mixed']}'"
    case("videos-not-mixed", ALBUM_MEMBERS, "takenNewest", only_videos, f"{one}, whoever the owner is, newest calendar day first.")
    case("videos-not-mixed", ALBUM_MEMBERS, "durationLongest", only_videos, f"{one}, whoever the owner is, longest first; the pictures come last, newest first.")
    case("videos-not-mixed", ALBUM_MEMBERS, "durationShortest", only_videos, f"{one}, whoever the owner is, shortest first; the pictures still come last, newest first.")
    case("videos-not-mixed", "owner", "takenNewest", only_videos, f"{one}, owner's own only, newest calendar day first.")

    # 6: outside an album, and in no album at all. p1 is newer than p2 by calendar day and older by instant.
    sav = {"fileNameContains": SAVED_PREFIX}
    case("sav-not-in-videos", "owner", "takenNewest", {**sav, "albumsNone": [videos_id]},
         f"Owner's assets named {SAVED_PREFIX} that are not in '{SAVED_ALBUM_NAMES['videos']}' (in another album or in none), newest calendar day first.")
    case("sav-not-in-videos", "owner", "takenOldest", {**sav, "albumsNone": [videos_id]},
         f"Owner's assets named {SAVED_PREFIX} that are not in '{SAVED_ALBUM_NAMES['videos']}', oldest calendar day first.")
    no_album = case("sav-in-no-album", "owner", "takenNewest", {**sav, "inAnyAlbum": False},
                    f"Owner's assets named {SAVED_PREFIX} that are in no album owner can see, newest calendar day first.")

    # 7: an album of somebody else that is shared with owner.
    in_shared = {"albumsAny": [shared_id]}
    shared_results = {
        owner_set: case("shared-album", owner_set, "takenNewest", in_shared,
                        f"Everything in '{SAVED_ALBUM_NAMES['shared']}' (alex's album, shared with owner), {whose[owner_set]}, newest calendar day first.")
        for owner_set in (ALBUM_MEMBERS, "alex", "timeline", "owner")
    }
    case("shared-album", ALBUM_MEMBERS, "fileName", in_shared,
         f"Everything in '{SAVED_ALBUM_NAMES['shared']}', whoever the owner is, by file name ignoring case: alex's (sav_ax_) before blake's (sav_BK_).")

    # 8: no album at all. The longest video is the oldest asset, so it is first here and last in a date order.
    all_videos = case("all-videos", "timeline", "durationLongest", {"type": "VIDEO"},
                      "Every video of owner and the partners shown in the timeline, longest first; equal durations are ordered by capture instant, newest first.")
    all_owner = case("everything", "owner", "durationLongest", {},
                     "Every asset of owner, longest first: the videos, then the pictures (no duration) newest first.")
    all_owner_by_date = case("everything", "owner", "takenNewest", {}, "Every asset of owner, newest calendar day first: more than 1,000 assets, the longest video is the last one.")

    # The orders not used above, on the two albums of 4, and the ratings on the extras (no sav_ asset is rated).
    more = {
        "uploadedNewest": "last uploaded first",
        "uploadedOldest": "first uploaded first",
        "modifiedNewest": "last modified first (fileModifiedAt; every sav_ file has a modified time of its own)",
        "modifiedOldest": "first modified first (fileModifiedAt)",
        "fileNameDescending": "by file name from Z to A ignoring case",
        "resolutionLowest": "fewest pixels first (equal pixel counts are ordered by capture instant, newest first)",
        "ratingHighest": "highest rating first; none of them is rated, so this is capture instant newest first, then id",
    }
    for sort, order in more.items():
        case("videos-or-mixed", ALBUM_MEMBERS, sort, either, f"{two}, whoever the owner is, {order}.")
    for sort, order in {"ratingHighest": "highest rating first", "ratingLowest": "lowest rating first"}.items():
        case("adv-names", "timeline", sort, {"fileNameContains": "adv_"},
             f"Assets named adv_ of owner and the partners shown in the timeline, {order}; the unrated ones come last, newest first.")

    # --- What the brief promises about this data, checked on what was just computed -----------
    by_name = {c["name"]: c for c in cases}
    member_videos = by_name[f"videos-album-videos/{ALBUM_MEMBERS}/durationLongest"]["expectedIds"]
    durations = sorted(values[i]["duration"] or 0 for i in member_videos)
    video_owners = sorted({everything[i]["ownerKey"] or everything[i]["ownerId"] for i in member_videos})
    if len(member_videos) < 9 or any(b - a < 1000 for a, b in zip(durations, durations[1:])) or not durations or durations[0] <= 0:
        problems.append(f"'{SAVED_ALBUM_NAMES['videos']}' should hold at least 9 videos with durations at least 1 s apart; the server has {durations} ms")
    if len(video_owners) < 4:
        problems.append(f"'{SAVED_ALBUM_NAMES['videos']}' should hold videos of four owners, found {video_owners}")
    if member_videos:
        first = member_videos[0]
        oldest = min(member_videos, key=lambda i: (values[i]["taken"], i))
        if first != oldest or everything[first]["ownerKey"] != "owner":
            problems.append(f"the longest video of '{SAVED_ALBUM_NAMES['videos']}' ({name_of(first)}) should be owner's and the oldest video there (that is {name_of(oldest)})")
        else:
            notes.append(f"longest video in '{SAVED_ALBUM_NAMES['videos']}': {name_of(first)} ({values[first]['duration']} ms), owner's, and the oldest of its "
                         f"{len(member_videos)} videos (taken {data['raw'][first]['fileCreatedAt']}); shortest: {name_of(member_videos[-1])} ({values[member_videos[-1]]['duration']} ms)")
        own_sav_videos = [i for i in all_owner if everything[i]["type"] == "VIDEO" and name_of(i).startswith(SAVED_PREFIX)]
        newer = sum(values[i]["taken"] > values[first]["taken"] for i in all_owner)
        if not all_owner or not own_sav_videos or all_owner[0] != own_sav_videos[0] or all_owner[0] != first:
            problems.append(f"owner's assets sorted by duration should start with owner's longest {SAVED_PREFIX} video")
        elif newer != len(all_owner) - 1 or all_owner_by_date[-1] != first:
            problems.append(f"{name_of(first)} should be the oldest of owner's assets; {len(all_owner) - 1 - newer} are not newer than it")
        elif newer <= 1000:
            problems.append(f"only {newer} of owner's assets are newer than {name_of(first)}; more than 1,000 are wanted")
        else:
            notes.append(f"owner's assets, longest first: {name_of(first)} is first although it is owner's oldest asset; {newer} of owner's {len(all_owner)} assets are newer, "
                         "so a newest-first listing has it last")
        if all_videos and all_videos[0] != first:
            problems.append(f"the videos of the timeline libraries sorted by duration should start with {name_of(first)}, not {name_of(all_videos[0])}")
    owner_in_shared = [i for i in albums["shared"]["assetIds"] if everything[i]["ownerKey"] == "owner" and everything[i]["derived"]["timelineVisible"]]
    if bool(shared_results["owner"]) != bool(owner_in_shared):
        problems.append(f"'{SAVED_ALBUM_NAMES['shared']}' for owner alone: {len(shared_results['owner'])} expected, but owner has {len(owner_in_shared)} assets in it")
    notes.append(f"'{SAVED_ALBUM_NAMES['shared']}': {len(shared_results[ALBUM_MEMBERS])} assets for everybody in it, {len(shared_results['alex'])} of alex, "
                 f"{len(shared_results['timeline'])} in the timeline libraries, {len(shared_results['owner'])} of owner")
    mixed_assets = [everything[i] for i in albums["mixed"]["assetIds"]]
    mixed_videos = [a for a in mixed_assets if a["type"] == "VIDEO"]
    mixed_pictures = [a for a in mixed_assets if a["type"] == "IMAGE"]
    if len(mixed_videos) != 3 or any(a["ownerKey"] != "owner" or videos_id not in a["albumIds"] for a in mixed_videos):
        problems.append(f"'{SAVED_ALBUM_NAMES['mixed']}' should hold three of owner's videos that are also in '{SAVED_ALBUM_NAMES['videos']}'")
    if len(mixed_pictures) != 3 or any(a["albumIds"] != [mixed_id] for a in mixed_pictures):
        problems.append(f"'{SAVED_ALBUM_NAMES['mixed']}' should hold three pictures that are in no other album")
    if len(no_album) < 2:
        problems.append(f"at least two of owner's {SAVED_PREFIX} assets should be in no album, found {len(no_album)}")
    empty = [c["name"] for c in cases if not c["expectedIds"] and c["name"] != "shared-album/owner/takenNewest"]
    if empty:
        problems.append(f"cases without any result: {empty}")

    # --- The server's own answers to searches with albumIds (flat fields, as owner) ----------------
    def owner_keys(ids) -> list[str]:
        return sorted({everything[i]["ownerKey"] or everything[i]["ownerId"] if i in everything else "?" for i in ids})

    def kind_of_match(got: set[str], both: set[str], either_one: set[str]) -> str:
        return "both" if got == both else ("either" if got == either_one else "other")

    visible = {asset_id for asset_id, asset in everything.items() if asset["derived"]["timelineVisible"]}
    in_album = {key: set(album["assetIds"]) & visible for key, album in albums.items()}
    searchable = {asset_id for asset_id in visible if everything[asset_id]["ownerKey"] in owner_sets["timeline"]}
    behaviour: dict = {}
    for key, album in albums.items():
        got = {i["id"] for i in search_all(owner_api, {"albumIds": [album["id"]], "visibility": "timeline"})}
        if got != in_album[key]:
            problems.append(f"server disagrees: /search/metadata with albumIds of '{album['name']}' finds {len(got)} assets, expected {len(in_album[key])}")
    request = {"albumIds": [videos_id], "type": "VIDEO", "size": 100}
    got = [i["id"] for i in owner_api.post("/search/metadata", request)["assets"]["items"]]
    behaviour["metadataOneAlbum"] = {"request": request, "count": len(got), "ownersReturned": owner_keys(got),
                                     "returnsEveryMembersAssets": set(got) == set(member_videos)}
    request = {"albumIds": [videos_id, mixed_id], "size": 100}
    got = {i["id"] for i in owner_api.post("/search/metadata", request)["assets"]["items"]}
    behaviour["metadataTwoAlbums"] = {"request": request, "count": len(got), "assetsIn": kind_of_match(got, in_album["videos"] & in_album["mixed"], in_album["videos"] | in_album["mixed"])}

    smart: dict = {"query": SMART_QUERY}
    try:
        request = {"query": SMART_QUERY, "albumIds": [videos_id], "size": 100}
        got = [i["id"] for i in owner_api.post("/search/smart", request)["assets"]["items"]]
        behaviour["smartOneAlbum"] = {"request": request, "count": len(got), "ownersReturned": owner_keys(got),
                                      "ownersLeftOut": owner_keys(in_album["videos"] - set(got)),
                                      "returnsOnlyOwnerAndTimelinePartners": set(got) == in_album["videos"] & searchable}
        request = {"query": SMART_QUERY, "albumIds": [videos_id, mixed_id], "size": 100}
        got = {i["id"] for i in owner_api.post("/search/smart", request)["assets"]["items"]}
        behaviour["smartTwoAlbums"] = {"request": request, "count": len(got),
                                       "assetsIn": kind_of_match(got, in_album["videos"] & in_album["mixed"] & searchable, (in_album["videos"] | in_album["mixed"]) & searchable)}

        # Circles before squares, inside each album. Which picture shows what is read from the file names on the server.
        others = []
        for key, album in albums.items():
            shapes = {field: sorted(i for i in in_album[key] & searchable if word in ascii_lower(name_of(i))) for field, word in SMART_SHAPES.items()}
            order = [i["id"] for i in owner_api.post("/search/smart", {"query": SMART_QUERY, "albumIds": [album["id"]], "size": 100})["assets"]["items"]]
            lost = [name_of(i) for i in shapes["circleIds"] + shapes["squareIds"] if i not in order]
            if not shapes["circleIds"] or not shapes["squareIds"]:
                problems.append(f"'{album['name']}' should hold pictures named red_circle and blue_square")
            elif lost:
                problems.append(f"smart search '{SMART_QUERY}' in '{album['name']}' does not return {lost}")
            elif max(order.index(i) for i in shapes["circleIds"]) > min(order.index(i) for i in shapes["squareIds"]):
                problems.append(f"smart search '{SMART_QUERY}' in '{album['name']}' does not rank every circle before every square: {[name_of(i) for i in order]}")
            notes.append(f"smart '{SMART_QUERY}' in '{album['name']}' as owner: " + ", ".join(name_of(i) if i in everything else i for i in order))
            entry = {"albumKey": key, "albumId": album["id"], **shapes}
            if key == SMART_ALBUM_KEY:
                smart.update(entry)
            else:
                others.append(entry)
        smart["otherAlbums"] = others
    except ApiError as e:
        problems.append(f"smart search with albumIds failed (is the machine-learning container running?): {e}")

    saved = {
        "albums": albums,
        "nonPartnerMember": {"userId": member["userId"], "name": member["name"], "key": member_key, "assetIds": member_assets},
        "sorts": SORTS,
        "smart": smart,
        "serverBehaviour": behaviour,
        "assets": saved_assets,
        "cases": cases,
    }
    return saved, problems, notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--today", type=dt.date.fromisoformat, default=dt.date.today(), help="day for the 'last N days' and 'on this day' cases (default: today on this host)")
    parser.add_argument("--quiet", action="store_true", help="do not print the table")
    args = parser.parse_args()

    manifest = load_manifest()
    if "extras" not in manifest:
        raise SystemExit("the manifest has no `extras` (seed.py rewrites it): run python3 seed_extras.py first")
    base = base_url()
    try:
        data = collect(manifest, base)
    except ApiError as e:
        raise SystemExit(f"could not read the server: {e}") from None
    today: dt.date = args.today
    assets = data["assets"]

    key_of = {user_id: key for key, user_id in data["owners"].items()}
    owner_sets = {
        "owner": ["owner"],
        "alex": ["alex"],
        "owner+alex": ["owner", "alex"],
        "timeline": ["owner", *[key_of[i] for i in data["timelinePartners"]]],
        "casey": ["casey"],
    }

    records = []
    empty = []
    for c in build_cases(manifest, data, today):
        counts = {}
        for set_name, keys in owner_sets.items():
            ids = expected_ids(assets, keys, c["filter"], c["scope"], today)
            counts[set_name] = len(ids)
            records.append(
                {
                    "name": f"{c['case']}/{set_name}",
                    "case": c["case"],
                    "ownerSet": set_name,
                    "description": c["description"],
                    "filter": c["filter"],
                    "scope": c["scope"],
                    "ownerKeys": keys,
                    "ownerIds": [data["owners"][k] for k in keys],
                    "expectedCount": len(ids),
                    "expectedIds": ids,
                }
            )
        if not any(counts.values()):
            empty.append(c["case"])

    warnings = []
    in_band = [
        f"{a['originalFileName']} ({a['fileSizeInByte']} bytes)"
        for a in assets.values()
        if a["fileSizeInByte"] is not None and any(low <= a["fileSizeInByte"] <= high for low, high in AMBIGUOUS_SIZE_BANDS)
    ]
    if in_band:
        warnings.append(f"file sizes where decimal and binary units disagree about 100 kB / 1 MB: {in_band}")
    missing_extras = [a["originalFileName"] for a in manifest["extras"]["assets"] if a["id"] not in assets]
    if missing_extras:
        warnings.append(f"extras named in the manifest but not on the server (run seed_extras.py): {missing_extras}")
    if manifest["extras"].get("referenceDay") != today.isoformat():
        warnings.append(
            f"the extras' relative dates were set for {manifest['extras'].get('referenceDay')}, the cases are computed for {today}: "
            "run seed_extras.py again to move them"
        )
    owner_api = Api(base, api_key=manifest["users"]["owner"]["apiKey"])
    cross = cross_check(owner_api, records, manifest, data)
    problems = [f"no asset in any owner set for case {name}" for name in empty] + [f"server disagrees: {line}" for line in cross]
    try:
        saved, saved_problems, saved_notes = build_saved(manifest, data, owner_sets, owner_api, today)
    except ApiError as e:
        raise SystemExit(f"could not read the server: {e}") from None
    problems += [f"saved: {line}" for line in saved_problems]

    out = {
        "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "about": "Ground truth from the test server; format and rules are described at the top of skylab/test-env/expectations.py",
        "today": today.isoformat(),
        "server": manifest["server"],
        "owners": data["owners"],
        "timelinePartners": data["timelinePartners"],
        "ownerSets": owner_sets,
        "albums": data["albums"],
        "stacks": data["stacks"],
        "stackChildIds": data["stackChildIds"],
        "counts": {
            key: {
                "synced": sum(a["ownerKey"] == key for a in assets.values()),
                "timelineVisible": sum(a["ownerKey"] == key and a["derived"]["timelineVisible"] for a in assets.values()),
            }
            for key in SYNCED_OWNERS
        },
        "warnings": warnings,
        "problems": problems,
        "assets": assets,
        "cases": records,
        "saved": saved,
    }
    EXPECTATIONS_PATH.write_text(json.dumps(out, indent=1))

    case_count = len({r["case"] for r in records})
    if not args.quiet:
        names = list(owner_sets)
        width = max(len(r["case"]) for r in records)
        print(f"{'case':{width}s}  scope    " + "".join(f"{n:>11s}" for n in names))
        by_case: dict[str, dict[str, int]] = {}
        scope_of = {}
        for r in records:
            by_case.setdefault(r["case"], {})[r["ownerSet"]] = r["expectedCount"]
            scope_of[r["case"]] = r["scope"]
        for name, counts in by_case.items():
            print(f"{name:{width}s}  {scope_of[name]:8s} " + "".join(f"{counts[n]:>11d}" for n in names))
        print()
    synced = ", ".join(f"{k}={v['synced']} ({v['timelineVisible']} in the timeline)" for k, v in out["counts"].items())
    print(f"{case_count} cases x {len(owner_sets)} owner sets = {len(records)} records; assets: {synced}")
    print("owner sets: " + "; ".join(f"{n} = {'+'.join(k)}" for n, k in owner_sets.items()))
    print(f"today = {today}; wrote {EXPECTATIONS_PATH}")
    for w in warnings:
        print(f"WARNING: {w}")
    failed = False
    if empty:
        failed = True
        print(f"FAILED: no asset in any owner set for: {', '.join(empty)}. The data set does not exercise these filters; fix seed_extras.py (or run it).")
    if cross:
        failed = True
        print("FAILED: the server's own answers disagree with the expected results:")
        for line in cross:
            print(f"  - {line}")
    else:
        print(f"cross-check: the server's timeline counts (each library, stacks collapsed, archive, trash) and its own search ({len(SERVER_CROSS_CHECKS) + 2} filters) agree")

    # --- saved searches: albums and sorting ---
    print()
    if not args.quiet:
        names = {asset_id: fact["originalFileName"] for asset_id, fact in saved["assets"].items()}
        names.update({asset_id: asset["originalFileName"] for asset_id, asset in assets.items()})
        width = max(len(c["name"]) for c in saved["cases"])
        print(f"{'saved case':{width}s}  count  first .. last")
        for c in saved["cases"]:
            ids = c["expectedIds"]
            ends = "" if not ids else (names[ids[0]] if len(ids) == 1 else f"{names[ids[0]]} .. {names[ids[-1]]}")
            print(f"{c['name']:{width}s}  {c['expectedCount']:>5d}  {ends}")
        print()
    member = saved["nonPartnerMember"]
    print(f"saved: {len(saved['cases'])} cases; albums " + ", ".join(f"{key} = '{a['name']}' ({len(a['assetIds'])} assets)" for key, a in saved["albums"].items()))
    print(f"saved: the member who is no partner of owner is {member['name']} ({member['key']}), with {len(member['assetIds'])} asset(s) in the albums")
    for line in saved_notes:
        print(f"saved: {line}")
    for name, seen in saved["serverBehaviour"].items():
        print(f"saved: server, {name}: " + ", ".join(f"{k}={v}" for k, v in seen.items() if k != "request"))
    if saved_problems:
        failed = True
        print("FAILED: the saved-search data or the server's answers are not what they should be:")
        for line in saved_problems:
            print(f"  - {line}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
