#!/usr/bin/env python3
"""Gives the test server a large library, or takes it away again (SL-006).

Usage:  python3 big-library.py up 150k        10k, 50k, 100k, 150k, 250k (or any number: 2k, 30000)
        python3 big-library.py down 150k      `down all` removes every one of them
        python3 big-library.py status
        python3 big-library.py grow 150k 2000     new assets, taken in the last hours (an incremental sync)
        python3 big-library.py touch 150k 2000    that many of the account's assets change (favourite)
        python3 big-library.py remove 150k 500    that many are deleted on the server
        python3 big-library.py defines 150k       the --dart-define-from-file JSON of that account

Why: the app keeps a copy of the whole library on the device and builds its timeline from that
copy. What it does with 1,300 assets says nothing about 150,000. Uploading 150,000 files would
take a day and 300 GB; what the app's synchronisation, database and timeline see of an asset is
its rows, and what its grid sees is a thumbnail. So an asset of a large library here is a full
set of rows in the server's database (asset, EXIF, files, album memberships, faces, text found
in the picture, stacks) that *borrows the files* of one of the 14,000 photographs really uploaded
to the test server: its thumbnail, its preview, its original. Every asset has its own ID, date,
name, camera and place; the server answers `/assets/{id}/thumbnail` for it with a real WebP of a
real photograph, so the app downloads, caches and decodes 150,000 different thumbnails.

An account `big150k` holds 60 % of the assets. Four more accounts hold the rest:

  big150k-a   20 %   partner, shown in the timeline
  big150k-b   12 %   partner, shown in the timeline
  big150k-c    6 %   partner, not shown in the timeline (the app's own choice of libraries can)
  big150k-x    2 %   no partner: seen through a shared album only

Dates run over sixteen years in events (a day with two photographs, an afternoon with forty, a
trip of six hundred over a week), more of them in recent years, as a library grows. 6 % are
videos. 3 % are archived, a few are in the bin, 2 % are favourites, a tenth are screenshots
without camera or place, a third have no position, 2 % have no EXIF at all. The account has a
few very large albums, several hundred small ones and albums shared by a partner; people with
faces; text in a twelfth of the pictures; stacks; memories.

Rules for whoever uses it:
  - The files are borrowed. Never delete one of these assets through the API (bin, "delete
    permanently"): the server would delete the file of the photograph it was borrowed from.
    `remove` and `down` delete rows only.
  - This writes to the disposable test server's database directly. Nothing here is something
    the app does or could do.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import subprocess
import sys
import uuid
import zlib

from common import DOCKER_CONTEXT, EMAIL_DOMAIN, PASSWORD, STATE_DIR, Api, base_url, load_manifest

TIERS = {"10k": 10_000, "50k": 50_000, "100k": 100_000, "150k": 150_000, "250k": 250_000}

# suffix, display name, share of the assets, partner of the main account (None: no partner)?, shown in its timeline?
ACCOUNTS = [
    ("", "Big Library", 0.60, None, None),
    ("-a", "Avery Partner", 0.20, True, True),
    ("-b", "Bailey Partner", 0.12, True, True),
    ("-c", "Charlie Partner", 0.06, True, False),
    ("-x", "Xan Stranger", 0.02, False, None),
]

# Accounts whose uploaded photographs lend their files.
TEMPLATE_OWNERS = ("morgan", "val", "nico", "riley", "toni", "bigtemplates")
YEARS = 16

# (make, model, lens, from year offset, to year offset): what a library accumulates. Offsets count back from today.
CAMERAS = [
    ("Apple", "iPhone 6s", "iPhone 6s back camera 4.15mm f/2.2", 16, 11),
    ("Apple", "iPhone 8", "iPhone 8 back camera 3.99mm f/1.8", 11, 8),
    ("Apple", "iPhone 11 Pro", "iPhone 11 Pro back triple camera 4.25mm f/1.8", 8, 5),
    ("Apple", "iPhone 13 Pro", "iPhone 13 Pro back triple camera 5.7mm f/1.5", 5, 3),
    ("Apple", "iPhone 15 Pro", "iPhone 15 Pro back triple camera 6.765mm f/1.78", 3, 1),
    ("Apple", "iPhone 17 Pro", "iPhone 17 Pro back triple camera 6.765mm f/1.78", 1, 0),
    ("Google", "Pixel 3", None, 9, 6),
    ("Google", "Pixel 6", None, 6, 3),
    ("Google", "Pixel 9 Pro", None, 3, 0),
    ("samsung", "SM-G950F", None, 10, 7),
    ("samsung", "SM-S918B", None, 4, 0),
    ("Canon", "Canon EOS 70D", "EF-S18-135mm f/3.5-5.6 IS STM", 14, 6),
    ("Canon", "Canon EOS R6", "RF24-105mm F4 L IS USM", 6, 0),
    ("SONY", "ILCE-7M3", "FE 24-70mm F2.8 GM", 8, 0),
    ("FUJIFILM", "X-T4", "XF35mmF1.4 R", 6, 0),
    ("NIKON CORPORATION", "NIKON D750", "24.0-70.0 mm f/2.8", 12, 4),
    ("DJI", "FC3411", None, 5, 0),
    ("GoPro", "HERO9 Black", None, 6, 1),
]

# city, state, country, latitude, longitude
PLACES = [
    ("London", "England", "United Kingdom", 51.5074, -0.1278),
    ("Manchester", "England", "United Kingdom", 53.4808, -2.2426),
    ("Edinburgh", "Scotland", "United Kingdom", 55.9533, -3.1883),
    ("Bristol", "England", "United Kingdom", 51.4545, -2.5879),
    ("Cardiff", "Wales", "United Kingdom", 51.4816, -3.1791),
    ("York", "England", "United Kingdom", 53.9600, -1.0873),
    ("Brighton", "England", "United Kingdom", 50.8225, -0.1372),
    ("Keswick", "England", "United Kingdom", 54.6013, -3.1347),
    ("St Ives", "England", "United Kingdom", 50.2084, -5.4909),
    ("Dublin", "Leinster", "Ireland", 53.3498, -6.2603),
    ("Paris", "Île-de-France", "France", 48.8566, 2.3522),
    ("Nice", "Provence-Alpes-Côte d'Azur", "France", 43.7102, 7.2620),
    ("Chamonix", "Auvergne-Rhône-Alpes", "France", 45.9237, 6.8694),
    ("Barcelona", "Catalonia", "Spain", 41.3851, 2.1734),
    ("Seville", "Andalusia", "Spain", 37.3891, -5.9845),
    ("Lisbon", "Lisbon", "Portugal", 38.7223, -9.1393),
    ("Rome", "Lazio", "Italy", 41.9028, 12.4964),
    ("Venice", "Veneto", "Italy", 45.4408, 12.3155),
    ("Florence", "Tuscany", "Italy", 43.7696, 11.2558),
    ("Berlin", "Berlin", "Germany", 52.5200, 13.4050),
    ("Munich", "Bavaria", "Germany", 48.1351, 11.5820),
    ("Amsterdam", "North Holland", "Netherlands", 52.3676, 4.9041),
    ("Copenhagen", "Capital Region", "Denmark", 55.6761, 12.5683),
    ("Reykjavík", "Capital Region", "Iceland", 64.1466, -21.9426),
    ("Vienna", "Vienna", "Austria", 48.2082, 16.3738),
    ("Prague", "Prague", "Czechia", 50.0755, 14.4378),
    ("Athens", "Attica", "Greece", 37.9838, 23.7275),
    ("Istanbul", "Istanbul", "Türkiye", 41.0082, 28.9784),
    ("New York", "New York", "United States of America", 40.7128, -74.0060),
    ("San Francisco", "California", "United States of America", 37.7749, -122.4194),
    ("Orlando", "Florida", "United States of America", 28.5383, -81.3792),
    ("Vancouver", "British Columbia", "Canada", 49.2827, -123.1207),
    ("Tokyo", "Tokyo", "Japan", 35.6895, 139.6917),
    ("Kyoto", "Kyoto", "Japan", 35.0116, 135.7681),
    ("Singapore", None, "Singapore", 1.3521, 103.8198),
    ("Sydney", "New South Wales", "Australia", -33.8688, 151.2093),
    ("Queenstown", "Otago", "New Zealand", -45.0312, 168.6626),
    ("Cape Town", "Western Cape", "South Africa", -33.9249, 18.4241),
    ("Marrakesh", "Marrakesh-Safi", "Morocco", 31.6295, -7.9811),
    ("Dubai", "Dubai", "United Arab Emirates", 25.2048, 55.2708),
]
# Hours from UTC of each place, good enough for a local time.
PLACE_OFFSETS = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 2, 3, -5, -8, -5, -8, 9, 9, 8, 10, 12, 2, 1, 4]

WORDS = (
    "receipt total invoice menu open closed street station platform exit welcome sale price ticket gate "
    "arrivals departures coffee bakery museum entrance please mind the gap happy birthday road north south "
    "hotel room number table reserved parking limited offer best before school library garden market"
).split()
ALBUM_WORDS = (
    "Summer Winter Spring Autumn Holiday Weekend Birthday Wedding Christmas Garden Walk Trip Family Friends "
    "House Dog Cat School Football Concert Beach Mountains City Food Work Project Scans Favourites"
).split()


def psql(script: str | None = None, path: str | None = None, timeout: int = 3600) -> str:
    command = ["docker", "--context", DOCKER_CONTEXT, "exec", "-i", "skylab-immich-postgres", "psql", "-U", "postgres",
               "-d", "immich", "-At", "-F", "\t", "-v", "ON_ERROR_STOP=1", "-q"]  # fmt: skip
    if path:
        with open(path, "rb") as handle:
            out = subprocess.run(command, stdin=handle, capture_output=True, timeout=timeout)
        stdout, stderr = out.stdout.decode(), out.stderr.decode()
    else:
        out = subprocess.run(command, input=script, capture_output=True, text=True, timeout=timeout)
        stdout, stderr = out.stdout, out.stderr
    if out.returncode != 0:
        raise SystemExit(f"the database refused: {stderr[-1500:]}")
    return stdout


def tier_of(argument: str) -> tuple[str, int]:
    name = argument.lower()
    if name in TIERS:
        return name, TIERS[name]
    number = int(float(name[:-1]) * 1000) if name.endswith("k") else int(name)
    if not 100 <= number <= 400_000:
        raise SystemExit("a library here has 100 to 400,000 assets")
    return (f"{number // 1000}k" if number % 1000 == 0 else str(number)), number


def emails(tier: str) -> list[str]:
    return [f"big{tier}{suffix}@{EMAIL_DOMAIN}" for suffix, *_ in ACCOUNTS]


def sql_list(values) -> str:
    return ", ".join("'" + str(v).replace("'", "''") + "'" for v in values)


class Csv:
    """Rows for COPY … FROM STDIN (FORMAT csv): None is NULL, a string is always quoted."""

    def __init__(self, handle, table: str, columns: list[str]):
        self.handle = handle
        self.count = 0
        handle.write(f"COPY {table} ({', '.join(chr(34) + c + chr(34) for c in columns)}) FROM STDIN WITH (FORMAT csv);\n")

    def row(self, *values) -> None:
        cells = []
        for value in values:
            if value is None:
                cells.append("")
            elif isinstance(value, bool):
                cells.append("t" if value else "f")
            elif isinstance(value, (int, float)):
                cells.append(repr(value))
            else:
                cells.append('"' + str(value).replace('"', '""') + '"')
        self.handle.write(",".join(cells) + "\n")
        self.count += 1

    def end(self) -> int:
        self.handle.write("\\.\n")
        return self.count


def new_id(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def stamp(moment: dt.datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M:%S+00")


def load_templates() -> tuple[list[tuple], list[tuple], list[tuple]]:
    """(images, videos, large images) whose files the assets borrow."""
    rows = psql(f"""
        SELECT a.type, a."originalPath", coalesce(a.duration::text, ''), encode(a.thumbhash, 'hex'), a.width, a.height,
               t.path, p.path
        FROM asset a
        JOIN "user" u ON u.id = a."ownerId"
        JOIN asset_file t ON t."assetId" = a.id AND t.type = 'thumbnail' AND NOT t."isEdited"
        JOIN asset_file p ON p."assetId" = a.id AND p.type = 'preview' AND NOT p."isEdited"
        WHERE u.email IN ({sql_list(f"{o}@{EMAIL_DOMAIN}" for o in TEMPLATE_OWNERS)})
          AND a.thumbhash IS NOT NULL AND a.width >= 200 AND a.height >= 200
          AND a."deletedAt" IS NULL AND a.visibility = 'timeline'
        ORDER BY a.id;
    """)
    images, videos, large = [], [], []
    for line in rows.splitlines():
        kind, original, duration, thumbhash, width, height, thumbnail, preview = line.split("\t")
        row = (kind, original, int(duration) if duration else None, thumbhash, int(width), int(height), thumbnail, preview)
        if kind == "VIDEO":
            videos.append(row)
        elif int(width) * int(height) >= 6_000_000:
            large.append(row)
        else:
            images.append(row)
    if len(images) < 1000:
        raise SystemExit("too few uploaded photographs to borrow from: run seed_realworld.py first")
    return images, videos, large


def ensure_users(admin: Api, tier: str) -> dict[str, dict]:
    existing = {u["email"]: u for u in admin.get("/admin/users")}
    users = {}
    for (suffix, name, *_), email in zip(ACCOUNTS, emails(tier)):
        if email not in existing:
            existing[email] = admin.post(
                "/admin/users",
                {"email": email, "name": f"{name} {tier}", "password": PASSWORD, "shouldChangePassword": False, "notify": False},
            )
        users[suffix] = {"id": existing[email]["id"], "email": email, "name": f"{name} {tier}"}
    ids = sql_list(u["id"] for u in users.values())
    for line in psql(f'SELECT id, "clusterGroupId" FROM "user" WHERE id IN ({ids})').splitlines():
        user_id, cluster = line.split("\t")
        next(u for u in users.values() if u["id"] == user_id)["cluster"] = cluster
    return users


def events(rng: random.Random, count: int, now: dt.datetime, newest_days: int | None = None):
    """Yields (taken at, place index or None, hours from UTC) for `count` assets, event by event."""
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    span = YEARS * 365
    remaining = count
    while remaining > 0:
        roll = rng.random()
        if roll < 0.70:
            size = rng.randint(1, 4)
        elif roll < 0.93:
            size = rng.randint(5, 40)
        elif roll < 0.995:
            size = rng.randint(41, 250)
        else:
            size = rng.randint(251, 900)
        size = min(size, remaining)
        remaining -= size
        age = rng.randint(0, newest_days) if newest_days is not None else int(span * rng.random() ** 1.7)
        days = rng.randint(2, 10) if size > 250 else 1
        # Half of everything happens at home; a third of the events have no position at all.
        place = None if rng.random() < 0.33 else (0 if rng.random() < 0.5 else rng.randrange(len(PLACES)))
        offset = PLACE_OFFSETS[place] if place is not None else 0
        per_day = -(-size // days)
        for day in range(days):
            moment = today - dt.timedelta(days=age - day if age >= day else 0) + dt.timedelta(seconds=rng.randint(7 * 3600, 20 * 3600))
            for _ in range(min(per_day, size - day * per_day)):
                moment += dt.timedelta(seconds=rng.randint(2, 400))
                if moment > now:
                    moment = now - dt.timedelta(seconds=rng.randint(60, 7200))
                yield moment, place, offset


def generate(tier: str, total: int, users: dict[str, dict], path, seed: int, *, only: dict[str, int] | None = None,
             newest_days: int | None = None, extras: bool = True) -> dict:
    """Writes the SQL of a library (or, with `only`, of more assets for some of its accounts) to `path`."""
    rng = random.Random(seed)
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    images, videos, large = load_templates()
    counts = only or {}
    if not only:
        left = total
        for suffix, _, share, *_ in ACCOUNTS[1:]:
            counts[suffix] = round(total * share)
            left -= counts[suffix]
        counts[""] = left

    assets: dict[str, list[dict]] = {suffix: [] for suffix in counts}
    sequence = rng.randint(1000, 5000)
    for suffix, count in counts.items():
        owner = users[suffix]["id"]
        cameras = rng.sample(CAMERAS, 6)
        for moment, place, offset in events(rng, count, now, newest_days):
            video = bool(videos) and rng.random() < 0.06
            screenshot = not video and rng.random() < 0.10
            template = rng.choice(videos) if video else rng.choice(images)
            years_ago = (now - moment).days / 365
            fitting = [c for c in cameras if c[4] <= years_ago <= c[3]] or cameras
            camera = None if screenshot else rng.choice(fitting)
            sequence += 1
            if screenshot:
                name = f"Screenshot {moment:%Y-%m-%d} at {moment:%H.%M.%S}.png"
            elif video:
                name = f"IMG_{sequence % 10000:04d}.MOV"
            elif camera[0] == "Google":
                name = f"PXL_{moment:%Y%m%d_%H%M%S}{rng.randint(0, 999):03d}.jpg"
            elif camera[0] in ("Apple", "samsung"):
                name = f"IMG_{sequence % 10000:04d}.{'HEIC' if years_ago < 8 else 'JPG'}"
            else:
                name = f"DSC{sequence % 100000:05d}.JPG"
            roll = rng.random()
            assets[suffix].append({
                "id": new_id(rng), "owner": owner, "template": template, "taken": moment, "place": None if screenshot else place,
                "offset": offset, "camera": camera, "name": name, "screenshot": screenshot,
                "favourite": rng.random() < 0.02,
                "visibility": "archive" if roll < 0.03 else "timeline",
                "trashed": 0.03 <= roll < 0.034,
                "exif": rng.random() >= 0.02,
            })
        # The newest photographs are the large ones, so that the viewer at the top of the timeline
        # decodes what a camera of today takes.
        if large and not only:
            newest = sorted((a for a in assets[suffix] if a["template"][0] == "IMAGE" and not a["screenshot"]),
                            key=lambda a: a["taken"], reverse=True)[:500]  # fmt: skip
            for asset in newest:
                asset["template"] = rng.choice(large)

    summary: dict = {"tier": tier, "seed": seed, "accounts": {}}
    with open(path, "w", encoding="utf-8") as out:
        out.write("BEGIN;\n")
        table = Csv(out, "asset", ["id", "ownerId", "type", "originalPath", "fileCreatedAt", "fileModifiedAt", "isFavorite",
                                   "duration", "checksum", "checksumAlgorithm", "originalFileName", "thumbhash", "localDateTime",
                                   "createdAt", "deletedAt", "status", "visibility", "width", "height"])  # fmt: skip
        for rows in assets.values():
            for a in rows:
                kind, original, duration, thumbhash, width, height, _, _ = a["template"]
                taken = stamp(a["taken"])
                uploaded = min(now, a["taken"] + dt.timedelta(minutes=rng.randint(1, 60 * 24 * 3)))
                table.row(a["id"], a["owner"], kind, original, taken, taken, a["favourite"], duration,
                          "\\x" + "%040x" % rng.getrandbits(160), "sha1", a["name"], "\\x" + thumbhash,
                          stamp(a["taken"] + dt.timedelta(hours=a["offset"])), stamp(uploaded),
                          stamp(now) if a["trashed"] else None, "trashed" if a["trashed"] else "active",
                          a["visibility"], width, height)  # fmt: skip
        table.end()

        table = Csv(out, "asset_exif", ["assetId", "make", "model", "exifImageWidth", "exifImageHeight", "fileSizeInByte",
                                        "orientation", "dateTimeOriginal", "modifyDate", "lensModel", "fNumber", "focalLength",
                                        "iso", "latitude", "longitude", "city", "state", "country", "description", "fps",
                                        "exposureTime", "timeZone", "rating"])  # fmt: skip
        for rows in assets.values():
            for a in rows:
                if not a["exif"]:
                    continue
                kind, _, _, _, width, height, _, _ = a["template"]
                camera, place = a["camera"], a["place"]
                size = int(rng.lognormvariate(18.2, 0.9)) if kind == "VIDEO" else int(rng.lognormvariate(14.6, 0.6))
                position = PLACES[place] if place is not None else None
                taken = stamp(a["taken"])
                roll = rng.random()
                table.row(
                    a["id"], camera[0] if camera else None, camera[1] if camera else None, width, height, size,
                    "1" if camera else None, taken, taken, camera[2] if camera else None,
                    rng.choice([1.5, 1.8, 2.2, 2.8, 4.0, 5.6, 8.0]) if camera else None,
                    rng.choice([4.2, 5.7, 6.8, 24.0, 35.0, 50.0, 85.0]) if camera else None,
                    rng.choice([25, 32, 50, 64, 100, 200, 400, 800, 1600, 3200, 6400]) if camera else None,
                    round(position[3] + rng.uniform(-0.04, 0.04), 6) if position else None,
                    round(position[4] + rng.uniform(-0.04, 0.04), 6) if position else None,
                    position[0] if position else None, position[1] if position else None, position[2] if position else None,
                    " ".join(rng.sample(WORDS, 3)) if roll < 0.02 else "",
                    rng.choice([24.0, 30.0, 60.0]) if kind == "VIDEO" else None,
                    rng.choice(["1/30", "1/60", "1/120", "1/250", "1/1000"]) if camera else None,
                    f"UTC{a['offset']:+d}" if a["offset"] else "UTC",
                    rng.randint(1, 5) if 0.02 <= roll < 0.05 else None,
                )
        table.end()

        table = Csv(out, "asset_file", ["assetId", "type", "path"])
        for rows in assets.values():
            for a in rows:
                table.row(a["id"], "thumbnail", a["template"][6])
                table.row(a["id"], "preview", a["template"][7])
        table.end()

        for suffix, rows in assets.items():
            summary["accounts"][suffix] = {"email": users[suffix]["email"], "id": users[suffix]["id"], "assets": len(rows)}
        if extras:
            _extras(out, rng, now, users, assets, summary)
        out.write("COMMIT;\n")
        out.write("VACUUM ANALYZE asset; VACUUM ANALYZE asset_exif; VACUUM ANALYZE asset_file;\n")
        if extras:
            out.write("VACUUM ANALYZE album_asset; VACUUM ANALYZE asset_face; VACUUM ANALYZE asset_ocr;\n")
    return summary


def _extras(out, rng: random.Random, now: dt.datetime, users: dict, assets: dict[str, list[dict]], summary: dict) -> None:
    """Stacks, albums, partners, people and faces, text in pictures, memories."""
    main, own = users[""], assets[""]
    shown = [a for a in own if a["visibility"] == "timeline" and not a["trashed"]]

    # Stacks: bursts of three to six photographs taken one after another.
    stacks, stacked = [], []
    for suffix, rows in assets.items():
        position = 0
        while position < len(rows) - 6:
            if rng.random() < 0.004:
                size = rng.randint(3, 6)
                members = [a for a in rows[position : position + size] if a["visibility"] == "timeline" and not a["trashed"]]
                if len(members) >= 2:
                    stack = new_id(rng)
                    stacks.append((stack, members[0]["id"], users[suffix]["id"]))
                    stacked += [(a["id"], stack) for a in members]
                position += size
            position += 1
    table = Csv(out, "stack", ["id", "primaryAssetId", "ownerId"])
    for row in stacks:
        table.row(*row)
    table.end()
    out.write("CREATE TEMP TABLE _stacked (asset uuid, stack uuid) ON COMMIT DROP;\n")
    table = Csv(out, "_stacked", ["asset", "stack"])
    for row in stacked:
        table.row(*row)
    table.end()
    out.write('UPDATE asset a SET "stackId" = s.stack FROM _stacked s WHERE a.id = s.asset;\n')

    # Albums of the main account: a few very large ones, many small ones.
    albums, members, contents = [], [], []

    def album(name: str, owner: dict, items: list[dict], shared_with: list[dict] = ()) -> None:
        album_id = new_id(rng)
        albums.append((album_id, name, items[0]["id"] if items else None, rng.choice(["asc", "desc"])))
        members.append((album_id, owner["id"], "owner"))
        members.extend((album_id, user["id"], "editor") for user in shared_with)
        contents.extend((album_id, a["id"]) for a in items)

    by_date = sorted(shown, key=lambda a: a["taken"])
    for name, size in (("Everything worth keeping", min(20_000, len(shown) // 5)), ("The long trip", min(5_000, len(shown) // 12)),
                       ("House and garden", min(2_000, len(shown) // 30))):  # fmt: skip
        start = rng.randrange(max(1, len(by_date) - size))
        album(name, main, rng.sample(by_date, size) if name.startswith("Everything") else by_date[start : start + size])
    for number in range(max(20, min(400, len(shown) // 300))):
        size = rng.randint(5, 120)
        start = rng.randrange(max(1, len(by_date) - size))
        album(f"{rng.choice(ALBUM_WORDS)} {rng.choice(ALBUM_WORDS).lower()} {2010 + number % 17}", main, by_date[start : start + size])
    # Albums a partner shares: the partner's assets and a stranger's, whom only the album shows.
    partner, stranger = users.get("-a"), users.get("-x")
    if partner and stranger:
        theirs = [a for a in assets["-a"] if a["visibility"] == "timeline" and not a["trashed"]]
        strangers = [a for a in assets["-x"] if a["visibility"] == "timeline" and not a["trashed"]]
        album("Shared: the big family album", partner, rng.sample(theirs, min(2_000, len(theirs))) + rng.sample(strangers, min(1_000, len(strangers))), [main, stranger])
        for number in range(6):
            album(f"Shared: {rng.choice(ALBUM_WORDS).lower()} {number + 1}", partner,
                  rng.sample(theirs, min(60, len(theirs))) + rng.sample(strangers, min(25, len(strangers))) + rng.sample(shown, min(15, len(shown))),
                  [main, stranger])  # fmt: skip
    table = Csv(out, "album", ["id", "albumName", "albumThumbnailAssetId", "order"])
    for row in albums:
        table.row(*row)
    table.end()
    table = Csv(out, "album_user", ["albumId", "userId", "role"])
    for row in members:
        table.row(*row)
    table.end()
    table = Csv(out, "album_asset", ["albumId", "assetId"])
    for row in dict.fromkeys(contents):
        table.row(*row)
    table.end()
    summary["albums"] = len(albums)
    summary["albumAssets"] = len(dict.fromkeys(contents))
    summary["largestAlbum"] = max(sum(1 for c in contents if c[0] == a[0]) for a in albums[:3])

    # Partners.
    for suffix, _, _, is_partner, in_timeline in ACCOUNTS[1:]:
        if is_partner and suffix in users:
            out.write(f"""INSERT INTO partner ("sharedById", "sharedWithId", "inTimeline") VALUES ('{users[suffix]["id"]}', '{main["id"]}', {str(bool(in_timeline)).lower()}) ON CONFLICT DO NOTHING;\n""")
    # The main account shares its own library with the first partner, as a household does.
    if partner:
        out.write(f"""INSERT INTO partner ("sharedById", "sharedWithId", "inTimeline") VALUES ('{main["id"]}', '{partner["id"]}', true) ON CONFLICT DO NOTHING;\n""")

    # People and faces.
    groups, people, faces = [], [], []
    for suffix, rows in assets.items():
        owner = users[suffix]
        count = max(8, min(400, len(rows) // 300))
        mine = [new_id(rng) for _ in range(count)]
        groups += [(group, owner["cluster"]) for group in mine]
        # A person's picture is the thumbnail of one of the borrowed photographs.
        people += [(owner["id"], f"Person {number + 1:03d}" if number < count * 0.6 else "", group, rng.choice(rows)["template"][6])
                   for number, group in enumerate(mine)]  # fmt: skip
        for a in rows:
            if a["template"][0] != "IMAGE" or a["screenshot"] or rng.random() > 0.35:
                continue
            width, height = a["template"][4], a["template"][5]
            for _ in range(rng.choice([1, 1, 1, 2, 2, 3, 4])):
                side = rng.randint(min(width, height) // 10, min(width, height) // 3)
                x, y = rng.randint(0, width - side), rng.randint(0, height - side)
                # Most faces are of a handful of people.
                group = mine[min(count - 1, int(rng.paretovariate(0.9)) - 1)] if rng.random() < 0.8 else None
                faces.append((new_id(rng), a["id"], group, width, height, x, y, x + side, y + side, owner["id"],
                              a["visibility"], stamp(now) if a["trashed"] else None))  # fmt: skip
    table = Csv(out, "person_group", ["id", "clusterGroupId"])
    for row in groups:
        table.row(*row)
    table.end()
    table = Csv(out, "person", ["ownerId", "name", "personGroupId", "thumbnailPath"])
    for row in people:
        table.row(*row)
    table.end()
    table = Csv(out, "asset_face", ["id", "assetId", "personGroupId", "imageWidth", "imageHeight", "boundingBoxX1", "boundingBoxY1",
                                    "boundingBoxX2", "boundingBoxY2", "ownerId", "assetVisibility", "assetDeletedAt"])  # fmt: skip
    for row in faces:
        table.row(*row)
    table.end()
    out.write("""UPDATE person p SET "faceAssetId" = f.id FROM (SELECT DISTINCT ON ("personGroupId") "personGroupId", id FROM asset_face WHERE "personGroupId" IS NOT NULL ORDER BY "personGroupId", id) f WHERE f."personGroupId" = p."personGroupId" AND p."faceAssetId" IS NULL;\n""")
    summary["people"] = len(people)
    summary["faces"] = len(faces)

    # Text found in pictures: screenshots mostly, and one photograph in twenty.
    table = Csv(out, "asset_ocr", ["assetId", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4", "boxScore", "textScore", "text"])
    lines = 0
    for rows in assets.values():
        for a in rows:
            if a["template"][0] != "IMAGE" or rng.random() > (0.5 if a["screenshot"] else 0.04):
                continue
            for _ in range(rng.randint(1, 14)):
                x, y, w, h = rng.random() * 0.7, rng.random() * 0.9, rng.uniform(0.05, 0.3), rng.uniform(0.02, 0.06)
                table.row(a["id"], x, y, x + w, y, x + w, y + h, x, y + h, round(rng.uniform(0.6, 1), 3), round(rng.uniform(0.6, 1), 3),
                          " ".join(rng.sample(WORDS, rng.randint(1, 5))))  # fmt: skip
                lines += 1
    table.end()
    summary["textLines"] = lines

    # Memories of the main account, on show now.
    for year in range(1, 9):
        chosen = rng.sample(shown, min(rng.randint(8, 30), len(shown)))
        memory = new_id(rng)
        at = now.replace(year=now.year - year) if not (now.month == 2 and now.day == 29) else now.replace(year=now.year - year, day=28)
        out.write(f"""INSERT INTO memory (id, "ownerId", type, data, "memoryAt", "showAt", "hideAt") VALUES ('{memory}', '{main["id"]}', 'on_this_day', '{{"year": {now.year - year}}}', '{stamp(at)}', '{stamp(now - dt.timedelta(days=1))}', '{stamp(now + dt.timedelta(days=90))}');\n""")
        out.write(f"""INSERT INTO memory_asset ("memoriesId", "assetId") VALUES {", ".join(f"('{memory}', '{a['id']}')" for a in chosen)};\n""")
    summary["stacks"] = len(stacks)


def counts(tier: str) -> list[tuple[str, int, int]]:
    rows = psql(f"""
        SELECT u.email, count(a.id), count(a.id) FILTER (WHERE a.visibility = 'timeline' AND a."deletedAt" IS NULL)
        FROM "user" u LEFT JOIN asset a ON a."ownerId" = u.id
        WHERE u.email IN ({sql_list(emails(tier))}) GROUP BY 1 ORDER BY 1;
    """)
    return [(line.split("\t")[0], int(line.split("\t")[1]), int(line.split("\t")[2])) for line in rows.splitlines()]


def defines(tier: str) -> dict:
    """What a simulator test needs to sign in to the library and to know what it must see."""
    base = base_url()
    main_email = emails(tier)[0]
    session = Api(base).post("/auth/login", {"email": main_email, "password": PASSWORD})
    api = Api(base, token=session["accessToken"])

    def total(**query) -> int:
        return sum(bucket["count"] for bucket in api.get("/timeline/buckets", visibility="timeline", **query))

    partners = api.get("/partners", direction="shared-with")
    return {
        "SKYLAB_E2E_SERVER": base,
        "SKYLAB_E2E_EMAIL": main_email,
        "SKYLAB_E2E_PASSWORD": PASSWORD,
        "SKYLAB_BIG_TIER": tier,
        "SKYLAB_BIG_TIMELINE_COUNT": str(total(withPartners="true", withStacked="true")),
        "SKYLAB_BIG_OWN_COUNT": str(total(withStacked="true")),
        "SKYLAB_BIG_BUCKETS": str(len(api.get("/timeline/buckets", visibility="timeline", withPartners="true", withStacked="true"))),
        "SKYLAB_BIG_PARTNER_IDS": ",".join(p["id"] for p in partners),
        "SKYLAB_BIG_PARTNER_COUNTS": ",".join(str(total(userId=p["id"])) for p in partners),
        "SKYLAB_BIG_ALBUMS": str(len(api.get("/albums"))),
    }


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    manifest = load_manifest()
    admin = Api(manifest["server"]["url"], api_key=manifest["users"]["owner"]["apiKey"])

    if command == "status":
        rows = psql(f"""SELECT u.email, count(a.id) FROM "user" u LEFT JOIN asset a ON a."ownerId" = u.id
                        WHERE u.email LIKE 'big%@{EMAIL_DOMAIN}' GROUP BY 1 ORDER BY 1""")
        print(rows.strip() or "no large library on the test server")
        print("database: " + psql("SELECT pg_size_pretty(pg_database_size('immich'))").strip())
        return

    if len(sys.argv) < 3:
        raise SystemExit(__doc__)

    if command == "down":
        pattern = "big%" if sys.argv[2] == "all" else f"big{tier_of(sys.argv[2])[0]}%"
        users = f"""SELECT id FROM "user" WHERE email LIKE '{pattern}@{EMAIL_DOMAIN}' AND email <> 'bigtemplates@{EMAIL_DOMAIN}'"""
        print(">> removing the rows of " + pattern.rstrip("%"))
        psql(f"""
            CREATE TEMP TABLE _gone AS SELECT id, "clusterGroupId" AS cluster FROM "user" WHERE id IN ({users});
            DELETE FROM album WHERE id IN (SELECT "albumId" FROM album_user WHERE role = 'owner' AND "userId" IN (SELECT id FROM _gone));
            DELETE FROM stack WHERE "ownerId" IN (SELECT id FROM _gone);
            DELETE FROM asset WHERE "ownerId" IN (SELECT id FROM _gone);
            DELETE FROM person_group WHERE "clusterGroupId" IN (SELECT cluster FROM _gone);
            DELETE FROM "user" WHERE id IN (SELECT id FROM _gone);
            DELETE FROM cluster_group WHERE id IN (SELECT cluster FROM _gone);
            DELETE FROM asset_audit WHERE "ownerId" IN (SELECT id FROM _gone);
        """)
        psql("VACUUM ANALYZE asset; VACUUM ANALYZE asset_exif; VACUUM ANALYZE asset_file; VACUUM ANALYZE album_asset; "
             "VACUUM ANALYZE asset_face; VACUUM ANALYZE asset_ocr; VACUUM ANALYZE asset_audit;")  # fmt: skip
        print("   database: " + psql("SELECT pg_size_pretty(pg_database_size('immich'))").strip())
        return

    tier, total = tier_of(sys.argv[2])
    seed = zlib.crc32(tier.encode())
    script = STATE_DIR / f"big-library-{tier}.sql"

    if command == "up":
        users = ensure_users(admin, tier)
        have = sum(count for _, count, _ in counts(tier))
        if have:
            raise SystemExit(f"big{tier} already holds {have} assets: `down {tier}` first")
        print(f">> writing {total} assets of five accounts")
        summary = generate(tier, total, users, script, seed)
        print(">> loading them into the test server's database")
        psql(path=str(script))
        script.unlink()
        summary["defines"] = defines(tier)
        (STATE_DIR / f"big-{tier}.json").write_text(json.dumps(summary, indent=1))
        (STATE_DIR / f"big-{tier}-defines.json").write_text(json.dumps(summary["defines"], indent=1))
        for email, everything, in_timeline in counts(tier):
            print(f"   {email}: {everything} assets, {in_timeline} of them for a timeline")
        print(f"   {summary['albums']} albums ({summary['albumAssets']} memberships, the largest {summary['largestAlbum']}), "
              f"{summary['people']} people, {summary['faces']} faces, {summary['textLines']} lines of text, {summary['stacks']} stacks")  # fmt: skip
        print(f"   the app's main timeline: {summary['defines']['SKYLAB_BIG_TIMELINE_COUNT']} assets in "
              f"{summary['defines']['SKYLAB_BIG_BUCKETS']} months")  # fmt: skip
        print(f"   sign in as {emails(tier)[0]} / {PASSWORD}; defines in .state/big-{tier}-defines.json")
    elif command == "defines":
        print(json.dumps(defines(tier), indent=1))
    elif command in ("grow", "touch", "remove"):
        amount = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
        users = ensure_users(admin, tier)
        if command == "grow":
            partner = amount * 3 // 10
            generate(tier, amount, users, script, seed + random.randrange(1 << 30), only={"": amount - partner, "-a": partner},
                     newest_days=0, extras=False)  # fmt: skip
            psql(path=str(script))
            script.unlink()
            print(f">> {amount - partner} new assets of the account, {partner} of its first partner")
        elif command == "touch":
            psql(f"""UPDATE asset SET "isFavorite" = NOT "isFavorite" WHERE id IN (
                       SELECT id FROM asset WHERE "ownerId" = '{users[""]["id"]}' ORDER BY random() LIMIT {amount});""")
            print(f">> {amount} assets of the account changed")
        else:
            # Not the first asset of a stack: the server deletes the stack with it, a row cannot.
            psql(f"""DELETE FROM asset WHERE id IN (
                       SELECT id FROM asset WHERE "ownerId" = '{users[""]["id"]}'
                         AND id NOT IN (SELECT "primaryAssetId" FROM stack) ORDER BY random() LIMIT {amount});""")
            print(f">> {amount} assets of the account deleted (rows only)")
        (STATE_DIR / f"big-{tier}-defines.json").write_text(json.dumps(defines(tier), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
