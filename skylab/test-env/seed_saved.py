#!/usr/bin/env python3
"""Add the "saved" data set to the already seeded test server: videos of
different lengths, pictures of different sizes and three albums, for saved
searches that are restricted to albums and sorted.

Usage:  python3 seed_saved.py [--dry-run] [--skip-wait] [--drain-timeout MIN]

Run AFTER seed.py and seed_extras.py. Idempotent: files are recognised by
checksum (the upload comes back as `duplicate`), albums are found by name, and
members and album assets are only added where the server does not have them
yet. A second run reports nothing new.

What it adds (file names all start with `sav_`; tags: ow = owner, ax = alex,
BK = blake, ev = evan). The catalogue is `catalogue()` below; README.md has the
overview.

  * Nine videos of 2, 3, 4, 6, 8, 11, 14, 17 and 22 seconds: five of owner, two
    of alex, one of blake and one of evan. The longest is owner's and is the
    oldest asset on the whole server (2012); the shortest is owner's and is
    the newest of the nine. The other dates do not follow the durations.
  * Ten pictures, each with its own pixel count and a clearly different file
    size (JPEG, WEBP and uncompressed TIFF): five show a red circle and five a
    blue square on plain white, for smart search inside an album.
  * `sav album videos` (owner's; shared with alex and evan): all nine videos,
    so it holds assets of four owners, and two pictures.
    `sav album mixed` (owner's, not shared): three of owner's videos that are
    also in the videos album, and three pictures that are in no other album.
    `sav album shared` (alex's; shared with owner and blake): every `sav_`
    asset of alex and of blake.
    Two of owner's pictures are in no album.

evan is the member who is no partner of owner: seed.py gives him no partner
share in either direction (frankie receives owner's library, and dana's assets
are counted by verify.py). He joins the videos album as an editor and adds his
own video; nobody else can add it for him.

Things that are deliberate, because the sort orders are tested with this data:
  * blake's tag is upper case (`sav_BK_...`): a name sort that looks at case
    puts blake's files first, the case-insensitive one puts them after alex's.
  * `sav_ow_p1_red_circle.jpg` was taken at 01:00 on 2 July 2022 at UTC+9, which
    is 16:00 on 1 July in UTC, and `sav_ow_p2_blue_square.jpg` at 20:00 UTC on
    1 July: by calendar day p1 is the newer one, by instant p2 is.
  * `fileModifiedAt` (the upload's modified time) is a date of its own for every
    file, and the files are uploaded one at a time in an order that follows
    neither date, duration nor name, so "uploaded" and "modified" are orders
    of their own too.
  * Some videos share a pixel count (also a landscape and a portrait one).

Existing data is not touched, and nothing here adds a hit to a query the older
tests assert on (see GUARDS): no description, rating, favourite, position or
camera on any `sav_` asset, no guarded word in a file name, nothing of alex
taken in 2019. The timeline counts do grow: regenerate e2e-defines.json.

Results go to `.state/manifest.json` under the top-level key `saved`;
everything seed.py and seed_extras.py wrote stays as it is. (seed.py rewrites
the manifest, so run seed_extras.py and this script again after it.)
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def ensure_venv() -> None:
    """Same idea as seed.py, but re-executes THIS script inside .venv."""
    try:
        import piexif  # noqa: F401
        import PIL  # noqa: F401

        return
    except ImportError:
        pass
    venv_python = HERE / ".venv" / "bin" / "python"
    if pathlib.Path(sys.prefix).resolve() == (HERE / ".venv").resolve() or os.environ.get("SKYLAB_SEED_REEXEC"):
        raise SystemExit("Pillow/piexif are missing inside .venv; run: .venv/bin/pip install -r requirements.txt")
    if not venv_python.exists():
        print(">> creating .venv (Pillow, piexif)")
        subprocess.check_call([sys.executable, "-m", "venv", str(HERE / ".venv")])
    subprocess.check_call([str(venv_python), "-m", "pip", "install", "-q", "-r", str(HERE / "requirements.txt")])
    os.environ["SKYLAB_SEED_REEXEC"] = "1"
    os.execv(str(venv_python), [str(venv_python), str(pathlib.Path(__file__).resolve()), *sys.argv[1:]])


ensure_venv()

import argparse  # noqa: E402
import base64  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

from PIL import Image, ImageDraw  # noqa: E402

import seed  # noqa: E402  (helpers only; importing it does not run it)
import seed_extras  # noqa: E402  (helpers only)
from common import (  # noqa: E402
    EXPECTED_VERSION,
    GENERATED_DIR,
    MANIFEST_PATH,
    Api,
    ApiError,
    base_url,
    load_manifest,
)

# --------------------------------------------------------------------------- #
# Design constants
# --------------------------------------------------------------------------- #

SAVED_DIR = GENERATED_DIR / "saved"
PREFIX = "sav_"
# blake's tag is upper case on purpose (see the docstring).
TAGS = {"owner": "ow", "alex": "ax", "blake": "BK", "evan": "ev"}
SAVED_OWNERS = list(TAGS)
# The album member who is no partner of owner in either direction.
MEMBER = "evan"
# The partners who share their library with owner: owner may put their assets into an own album.
SHARE_WITH_OWNER = ("alex", "blake")

SMART_QUERY = "red circle"
SHAPES = {"red_circle": ("circle", "red"), "blue_square": ("square", "blue")}

ALBUMS = [
    # `sharedWith`: (user key, role). An editor may add assets, which is how the assets the album's owner has no
    # access to get in: evan's video in owner's album, blake's assets in alex's album.
    {"key": "videos", "name": "sav album videos", "owner": "owner", "sharedWith": [("alex", "viewer"), (MEMBER, "editor")]},
    {"key": "mixed", "name": "sav album mixed", "owner": "owner", "sharedWith": []},
    {"key": "shared", "name": "sav album shared", "owner": "alex", "sharedWith": [("owner", "viewer"), ("blake", "editor")]},
]

# What the older tests assert on. seed_extras.GUARDS holds the rules of the extras; the `sav_` set keeps them
# and adds the words the extras themselves are found by.
GUARDS = {
    "fileNameWords": [*seed_extras.GUARDS["fileNameWords"], "adv", seed_extras.WORD, *seed_extras.OTHER_WORDS],
    "noDescription": True,
    "noRating": True,
    "noFavourite": True,
    "noPosition": True,
    "noCamera": True,
    "noPng": True,  # a PNG without camera data counts as a likely screenshot in expectations.py
    "alexNoYear": seed_extras.GUARDS["alexNoYear"],
    # No video of exactly 1 or 5 seconds and no file within 5 % of 1 MB: the older duration and size cases say so.
    "noDurationSeconds": [1, 5],
    "noSizeBand": [950_000, 1_050_000],
    # mobile/test/skylab/e2e expects the first 200 smart results for "red circle" to hold fewer of alex's assets
    # than alex has in manifest.assets[]. Checked against the server after the upload.
    "smartTop": 200,
}
# Sizes are compared as the larger one divided by the smaller one. Two pictures closer than MIN_SIZE_RATIO are not
# "clearly different"; any two files (videos included) closer than MIN_ANY_SIZE_RATIO could tie once rounded.
MIN_SIZE_RATIO = 1.15
MIN_ANY_SIZE_RATIO = 1.05


# --------------------------------------------------------------------------- #
# Catalogue
# --------------------------------------------------------------------------- #


def catalogue() -> list[dict]:
    """Every `sav_` asset: how the file is made, its dates and the albums it goes into."""
    specs: list[dict] = []

    def add(owner: str, serial: str, slug: str, ext: str, *, size, taken: str, modified: str, albums: list[str], tz: str = "+00:00",
            seconds: int | None = None, source: str = "testsrc", quality: int = 88, note: str = "") -> None:
        shape = SHAPES.get(slug)
        specs.append(
            {
                "owner": owner,
                "code": f"sav {TAGS[owner]} {serial}",
                "name": f"{PREFIX}{TAGS[owner]}_{serial}_{slug}.{ext}",
                "ext": ext,
                "kind": "video" if ext == "mp4" else "image",
                "note": note,
                "size": size,
                "quality": quality,
                "shape": shape[0] if shape else None,
                "colour": shape[1] if shape else None,
                "video": {"seconds": seconds, "source": source, "noisyKbps": None} if seconds else None,
                # `taken` is the local wall-clock time, `tz` its UTC offset; `modified` is UTC.
                "taken": dt.datetime.fromisoformat(taken),
                "tz": tz,
                "modified": dt.datetime.fromisoformat(modified),
                "albums": albums,
                # What seed_extras.exif_bytes() and encode_video() read. Pictures carry their date and nothing else.
                "exifDate": True,
                "camera": None,
                "lens": None,
                "iso": None,
                "fNumber": None,
                "focal": None,
                "exposure": None,
                "orientation": None,
                "gps": None,
            }
        )

    def video(owner: str, n: int, seconds: int, size, taken: str, modified: str, albums: list[str], source: str = "testsrc", note: str = "") -> None:
        add(owner, f"v{n}", f"{seconds}s", "mp4", size=size, taken=taken, modified=modified, albums=albums, seconds=seconds, source=source, note=note)

    # ---- videos: the serial number in the name does not follow the duration -- #
    video("owner", 1, 8, (480, 270), "2020-04-27 13:10:00", "2026-09-03 10:00:00", ["videos", "mixed"])
    video("owner", 2, 22, (320, 180), "2012-03-04 05:06:07", "2026-07-19 10:00:00", ["videos", "mixed"], source="testsrc2",
          note="the longest video and the oldest asset on the server")
    video("owner", 3, 2, (480, 270), "2026-05-21 17:45:00", "2026-06-02 10:00:00", ["videos"], source="smptebars",
          note="the shortest video and the newest of the nine; same pixel count as v1")
    video("owner", 4, 14, (426, 240), "2025-02-11 08:20:00", "2026-11-11 10:00:00", ["videos"])
    video("owner", 5, 3, (320, 180), "2024-03-09 21:30:00", "2026-08-08 10:00:00", ["videos", "mixed"], note="same pixel count as v2")
    video("alex", 1, 4, (256, 144), "2018-01-16 07:00:00", "2026-10-27 10:00:00", ["videos", "shared"])
    video("alex", 2, 17, (320, 240), "2022-08-19 16:40:00", "2026-06-21 10:00:00", ["videos", "shared"], source="smptebars")
    video("blake", 1, 11, (240, 426), "2017-10-23 11:11:00", "2026-09-30 10:00:00", ["videos", "shared"],
          note="portrait; same pixel count as owner's 426x240 video")
    video(MEMBER, 1, 6, (640, 360), "2023-06-18 14:00:00", "2026-07-04 10:00:00", ["videos"], source="testsrc2",
          note="the only asset of somebody who is not a partner of owner; exactly at the 'at least 6 s' bound")

    # ---- pictures: distinct pixel counts, clearly different file sizes ---------- #
    add("owner", "p1", "red_circle", "jpg", size=(1600, 1200), quality=95, taken="2022-07-02 01:00:00", tz="+09:00",
        modified="2026-08-21 10:00:00", albums=["mixed"], note="local day 2 July 2022, UTC instant 1 July 16:00: the newest of p1-p3 by day, not by instant")
    add("owner", "p2", "blue_square", "jpg", size=(1280, 960), quality=40, taken="2022-07-01 20:00:00",
        modified="2026-06-13 10:00:00", albums=["mixed"])
    add("owner", "p3", "red_circle", "webp", size=(900, 900), quality=80, taken="2022-07-01 09:00:00",
        modified="2026-10-05 10:00:00", albums=["mixed"], note="same calendar day as p2, earlier instant")
    add("owner", "p4", "blue_square", "tif", size=(600, 450), taken="2019-05-05 12:00:00",
        modified="2026-07-27 10:00:00", albums=["videos"], note="uncompressed TIFF: the fewest pixels of the pictures and one of the largest files")
    add("owner", "p5", "red_circle", "jpeg", size=(2048, 1536), quality=100, taken="2016-09-12 10:30:00",
        modified="2026-11-20 10:00:00", albums=[], note="in no album: a red circle that an album search must not find")
    add("owner", "p6", "blue_square", "webp", size=(1000, 750), quality=50, taken="2025-08-30 15:15:00",
        modified="2026-09-14 10:00:00", albums=[], note="in no album")
    add("alex", "p1", "red_circle", "jpg", size=(1200, 900), quality=85, taken="2021-03-17 09:45:00",
        modified="2026-10-16 10:00:00", albums=["shared", "videos"])
    add("alex", "p2", "blue_square", "tif", size=(1100, 1100), taken="2023-11-02 18:00:00",
        modified="2026-06-28 10:00:00", albums=["shared"], note="uncompressed TIFF: the largest file")
    add("blake", "p1", "blue_square", "jpg", size=(1920, 1080), quality=92, taken="2018-10-07 12:12:00",
        modified="2026-08-15 10:00:00", albums=["shared"])
    add("blake", "p2", "red_circle", "webp", size=(720, 720), quality=80, taken="2024-06-21 06:30:00",
        modified="2026-11-02 10:00:00", albums=["shared"])
    return specs


def upload_order(specs: list[dict]) -> list[dict]:
    """A fixed order that follows neither date, duration nor name: by the SHA-1 of the file name."""
    return sorted(specs, key=lambda s: hashlib.sha1(s["name"].encode()).hexdigest())


# --------------------------------------------------------------------------- #
# File generation (deterministic; cached in .state/generated/saved)
# --------------------------------------------------------------------------- #


def encode_image(spec: dict) -> bytes:
    """A plain white picture with one large shape in the middle and nothing else: no label, no caption."""
    w, h = spec["size"]
    img = Image.new("RGB", (w, h), (255, 255, 255))
    seed.draw_shape(ImageDraw.Draw(img), spec["shape"], w / 2, h / 2, min(w, h) * 0.38, seed.COLOURS[spec["colour"]])
    fmt = seed_extras.PIL_FORMAT[spec["ext"]]
    options: dict = {"exif": seed_extras.exif_bytes(spec)}
    if fmt in ("JPEG", "WEBP"):
        options["quality"] = spec["quality"]
    buf = io.BytesIO()
    img.save(buf, fmt, **options)  # TIFF is written uncompressed on purpose (large file, few pixels)
    return buf.getvalue()


def recipe_fingerprint(spec: dict) -> str:
    """Everything that decides the file's bytes."""
    recipe = {k: spec[k] for k in ("name", "size", "quality", "shape", "colour", "video", "tz")}
    recipe["taken"] = spec["taken"].isoformat()
    return hashlib.sha1(json.dumps(recipe, sort_keys=True, default=list).encode()).hexdigest()


def build_files(specs: list[dict]) -> None:
    """Fills in bytes/checksum per spec. Files are cached so a rerun uploads byte-identical content."""
    index_path = SAVED_DIR / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    made = 0
    for spec in specs:
        path = SAVED_DIR / spec["owner"] / spec["name"]
        fingerprint = recipe_fingerprint(spec)
        if path.exists() and path.stat().st_size > 0 and index.get(f"{spec['owner']}/{spec['name']}") == fingerprint:
            data = path.read_bytes()
        else:
            data = seed_extras.encode_video(spec) if spec["kind"] == "video" else encode_image(spec)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            index[f"{spec['owner']}/{spec['name']}"] = fingerprint
            made += 1
        sha1 = hashlib.sha1(data).digest()
        spec["bytes"] = data
        spec["mime"] = seed_extras.MIME[spec["ext"]]
        spec["checksum"] = base64.b64encode(sha1).decode()
        spec["checksumSha1Hex"] = sha1.hex()
    SAVED_DIR.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=1, sort_keys=True))
    print(f"   {made} file(s) generated, {len(specs) - made} taken from {SAVED_DIR.relative_to(HERE)}")


def check_design(specs: list[dict]) -> None:
    """Refuses a catalogue that would disturb what the older tests assert on, or that is not what the brief asks for."""
    problems: list[str] = []
    names = [s["name"] for s in specs]
    if len({n.lower() for n in names}) != len(names):
        problems.append("two file names are equal (ignoring case)")
    if len({s["checksum"] for s in specs}) != len(specs):
        problems.append("two files have identical bytes")
    album_keys = {a["key"] for a in ALBUMS}
    for s in specs:
        lower = s["name"].lower()
        if not s["name"].startswith(PREFIX):
            problems.append(f"{s['name']}: does not start with {PREFIX}")
        if not s["name"].isascii():
            problems.append(f"{s['name']}: file names must be ASCII")
        problems += [f"{s['name']}: file name contains '{w}'" for w in GUARDS["fileNameWords"] if w in lower]
        if s["ext"] == "png":
            problems.append(f"{s['name']}: PNG files are left to the extras")
        if s["owner"] == "alex" and GUARDS["alexNoYear"] in (s["taken"].year, seed_extras.utc_instant(s).year):
            problems.append(f"{s['name']}: alex must not get assets taken in {GUARDS['alexNoYear']}")
        size = len(s["bytes"])
        low, high = GUARDS["noSizeBand"]
        if low <= size <= high or any(a <= size <= b for a, b in seed_extras.AMBIGUOUS_SIZE_BANDS):
            problems.append(f"{s['name']}: {size} bytes is too close to 100 kB or 1 MB; change its recipe")
        problems += [f"{s['name']}: unknown album {k}" for k in s["albums"] if k not in album_keys]

    videos = [s for s in specs if s["kind"] == "video"]
    images = [s for s in specs if s["kind"] == "image"]
    seconds = sorted(v["video"]["seconds"] for v in videos)
    if len(videos) < 9 or any(b - a < 1 for a, b in zip(seconds, seconds[1:])):
        problems.append(f"at least 9 videos with durations at least 1 s apart are wanted, got {seconds}")
    problems += [f"a video of {n} s would sit on a bound of the older duration cases" for n in GUARDS["noDurationSeconds"] if n in seconds]
    per_owner = {key: sum(v["owner"] == key for v in videos) for key in SAVED_OWNERS}
    if per_owner != {"owner": 5, "alex": 2, "blake": 1, MEMBER: 1}:
        problems.append(f"videos per owner: {per_owner}")
    instants = {v["name"]: seed_extras.utc_instant(v) for v in videos}
    longest = max(videos, key=lambda v: v["video"]["seconds"])
    shortest = min(videos, key=lambda v: v["video"]["seconds"])
    if longest["owner"] != "owner" or any(seed_extras.utc_instant(s) <= instants[longest["name"]] for s in specs if s is not longest):
        problems.append("the longest video must be owner's and older than every other file")
    if any(instants[v["name"]] >= instants[shortest["name"]] for v in videos if v is not shortest):
        problems.append("the shortest video must be the newest of the videos")
    by_date = [v["video"]["seconds"] for v in sorted(videos, key=lambda v: instants[v["name"]])]
    if by_date[1:-1] in (sorted(by_date[1:-1]), sorted(by_date[1:-1], reverse=True)):
        problems.append("the dates of the videos between the longest and the shortest follow their durations")

    pixels = [s["size"][0] * s["size"][1] for s in images]
    if len(set(pixels)) != len(pixels):
        problems.append("two pictures have the same pixel count")
    sizes = sorted((len(s["bytes"]), s["name"]) for s in images)
    problems += [
        f"{b_name} ({b} bytes) is not clearly larger than {a_name} ({a} bytes)" for (a, a_name), (b, b_name) in zip(sizes, sizes[1:]) if b < a * MIN_SIZE_RATIO
    ]
    every = sorted((len(s["bytes"]), s["name"]) for s in specs)
    problems += [
        f"{b_name} ({b} bytes) and {a_name} ({a} bytes) are nearly the same size" for (a, a_name), (b, b_name) in zip(every, every[1:]) if b < a * MIN_ANY_SIZE_RATIO
    ]
    by_pixels = [name for _, name in sorted(zip(pixels, (s["name"] for s in images)))]
    if by_pixels == [name for _, name in sizes]:
        problems.append("the pictures' file sizes follow their pixel counts")

    def in_album(key: str) -> list[dict]:
        return [s for s in specs if key in s["albums"]]

    if [s for s in videos if "videos" not in s["albums"]] or sum(s["kind"] == "image" for s in in_album("videos")) != 2:
        problems.append("'videos' must hold every video and two pictures")
    mixed = in_album("mixed")
    mixed_videos = [s for s in mixed if s["kind"] == "video"]
    mixed_images = [s for s in mixed if s["kind"] == "image"]
    if len(mixed_videos) != 3 or any(s["owner"] != "owner" or "videos" not in s["albums"] for s in mixed_videos):
        problems.append("'mixed' must hold three of owner's videos that are also in 'videos'")
    if len(mixed_images) != 3 or any(s["albums"] != ["mixed"] for s in mixed_images):
        problems.append("'mixed' must hold three pictures that are in no other album")
    if {s["name"] for s in in_album("shared")} != {s["name"] for s in specs if s["owner"] in ("alex", "blake")}:
        problems.append("'shared' must hold exactly the files of alex and blake")
    if sum(s["owner"] == "owner" and not s["albums"] for s in specs) < 2:
        problems.append("two of owner's files must be in no album")
    for album in ALBUMS:
        shapes = {s["shape"] for s in in_album(album["key"]) if s["shape"]}
        if shapes != {"circle", "square"}:
            problems.append(f"'{album['key']}' must hold a circle and a square")
        for s in in_album(album["key"]):
            if adder_of(album, s) != album["owner"] and (adder_of(album, s), "editor") not in album["sharedWith"]:
                problems.append(f"{s['name']}: {s['owner']} must be an editor of '{album['key']}' to add it")
    if problems:
        raise SystemExit("catalogue problems:\n  - " + "\n  - ".join(problems))


def print_plan(specs: list[dict]) -> None:
    print(f"   {'file':30s} {'pixels':>9s} {'bytes':>9s} {'length':>6s}  {'taken (local time)':25s} {'modified (UTC)':16s}  albums")
    for s in specs:
        w, h = s["size"]
        length = f"{s['video']['seconds']} s" if s["video"] else ""
        taken = s["taken"].isoformat(sep=" ") + (s["tz"] if s["tz"] != "+00:00" else "")
        print(f"   {s['name']:30s} {f'{w}x{h}':>9s} {len(s['bytes']):>9d} {length:>6s}  {taken:25s} {s['modified']:%Y-%m-%d %H:%M}  {', '.join(s['albums']) or '-'}")
    print("   upload order: " + ", ".join(s["name"] for s in upload_order(specs)))


# --------------------------------------------------------------------------- #
# Server interaction
# --------------------------------------------------------------------------- #


def fetch_saved(apis: dict[str, Api], users: dict) -> dict[str, dict]:
    """Every `sav_` asset of the four users as its owner sees it (any visibility, trash included), by id."""
    state: dict[str, dict] = {}
    for key in SAVED_OWNERS:
        page = 1
        while page:
            body = {"originalFileName": PREFIX, "withExif": True, "withDeleted": True, "size": 1000, "page": page}
            resp = apis[key].post("/search/metadata", body)["assets"]
            for item in resp["items"]:
                if item["ownerId"] == users[key]["id"] and item["originalFileName"].startswith(PREFIX):
                    state[item["id"]] = item
            page = int(resp["nextPage"]) if resp.get("nextPage") else 0
    return state


def refuse_changed_files(specs: list[dict], state: dict[str, dict], users: dict) -> None:
    """A file of the same name but other bytes would be uploaded next to the old one. Stop instead."""
    on_server = {(item["ownerId"], item["originalFileName"]): item["checksum"] for item in state.values()}
    wanted = {(users[s["owner"]]["id"], s["name"]): s["checksum"] for s in specs}
    changed = [name for (owner_id, name), checksum in wanted.items() if on_server.get((owner_id, name), checksum) != checksum]
    unknown = [name for (owner_id, name) in on_server if (owner_id, name) not in wanted]
    if changed or unknown:
        raise SystemExit(
            "the server already holds sav_ assets that do not match this catalogue:\n"
            + "".join(f"  - other content: {n}\n" for n in sorted(changed))
            + "".join(f"  - not in the catalogue: {n}\n" for n in sorted(unknown))
            + "Nothing was uploaded. Start from a clean server: ./reset.sh, python3 seed.py, python3 seed_extras.py, python3 seed_saved.py"
        )


def upload_in_order(apis: dict[str, Api], users: dict, specs: list[dict]) -> None:
    """One at a time, so every asset gets an upload time (`createdAt`) of its own, in a known order."""
    for spec in upload_order(specs):
        fields = {
            "fileCreatedAt": seed.iso(seed_extras.utc_instant(spec)),
            "fileModifiedAt": seed.iso(spec["modified"]),
            "filename": spec["name"],
            "isFavorite": "false",
        }
        last = None
        for attempt in range(4):
            try:
                _, body = apis[spec["owner"]].upload_asset(spec["name"], spec["bytes"], spec["mime"], fields, spec["checksumSha1Hex"])
                break
            except Exception as e:  # transient hiccup: retry
                last = e
                time.sleep(1 + attempt * 2)
        else:
            raise SystemExit(f"upload of {spec['name']} failed: {last}")
        spec["id"] = body["id"]
        spec["uploadStatus"] = body["status"]
        spec["ownerId"] = users[spec["owner"]]["id"]
        if body["status"] == "created":
            time.sleep(0.05)  # keeps two upload times apart even on a very fast server


def asset_queues(admin: Api) -> list[str]:
    """Every queue but `notifications`: sharing an album queues e-mail jobs that the server holds back for
    several minutes and that change nothing about an asset."""
    return [name for name in seed.queue_snapshot(admin) if name != "notifications"]


def adder_of(album: dict, spec: dict) -> str:
    """Who puts the asset into the album: the album's owner where the server lets them (own assets, and for owner
    those of a partner who shares with owner), else the asset's owner, who must be an editor of the album."""
    if spec["owner"] == album["owner"] or (album["owner"] == "owner" and spec["owner"] in SHARE_WITH_OWNER):
        return album["owner"]
    return spec["owner"]


def apply_albums(apis: dict[str, Api], users: dict, specs: list[dict]) -> list[str]:
    """Creates the albums, shares them and fills them. Only writes what is missing; returns what it wrote."""
    done: list[str] = []
    for album in ALBUMS:
        api = apis[album["owner"]]
        existing = seed_extras.owned_album(api, users[album["owner"]]["id"], album["name"])
        if existing is None:
            existing = api.post("/albums", {"albumName": album["name"], "description": "skylab test-env saved searches"})
            done.append(f"album '{album['name']}': created for {album['owner']}")
        members_now = {u["user"]["id"]: u["role"] for u in existing["albumUsers"]}
        for user_key, role in album["sharedWith"]:
            if users[user_key]["id"] not in members_now:
                api.put(f"/albums/{existing['id']}/users", {"albumUsers": [{"userId": users[user_key]["id"], "role": role}]})
                done.append(f"album '{album['name']}': shared with {user_key} ({role})")
            elif members_now[users[user_key]["id"]] != role:
                raise SystemExit(f"album '{album['name']}': {user_key} is a {members_now[users[user_key]['id']]} there, not a {role}; fix it in the web UI")
        # The album's owner sees every asset in it, whoever added it.
        inside = seed_extras.album_members(api, existing["id"])
        missing: dict[str, list[dict]] = {}
        for s in specs:
            if album["key"] in s["albums"] and s["id"] not in inside:
                missing.setdefault(adder_of(album, s), []).append(s)
        for adder, wanted in missing.items():
            try:
                results = apis[adder].put(f"/albums/{existing['id']}/assets", {"ids": [s["id"] for s in wanted]})
            except ApiError as e:
                raise SystemExit(f"album '{album['name']}': the server did not let {adder} add {[s['name'] for s in wanted]}: {e}") from None
            failed = [r for r in results if not r.get("success") and r.get("error") != "duplicate"]
            if failed:
                raise SystemExit(f"album '{album['name']}': {adder} could not add {failed}")
            done.append(f"album '{album['name']}': {adder} added {len(wanted)} asset(s)")
    return done


def intended_record(spec: dict) -> dict:
    w, h = spec["size"]
    return {
        "note": spec["note"],
        "format": spec["ext"],
        "width": w,
        "height": h,
        "pixels": w * h,
        "fileSizeInByte": len(spec["bytes"]),
        "durationSeconds": spec["video"]["seconds"] if spec["video"] else None,
        "shape": f"{spec['colour']} {spec['shape']}" if spec["shape"] else None,
        "takenLocal": spec["taken"].strftime("%Y-%m-%dT%H:%M:%S"),
        "takenUtcOffset": spec["tz"],
        "takenAt": seed.iso(seed_extras.utc_instant(spec)),
        "fileModifiedAt": seed.iso(spec["modified"]),
        "albums": spec["albums"],
    }


def server_record(item: dict) -> dict:
    exif = item.get("exifInfo") or {}
    return {
        "type": item["type"],
        "width": item["width"],
        "height": item["height"],
        "duration": item["duration"],
        "fileCreatedAt": item["fileCreatedAt"],
        "localDateTime": item["localDateTime"],
        "fileModifiedAt": item["fileModifiedAt"],
        "createdAt": item["createdAt"],
        "visibility": item["visibility"],
        "isTrashed": item["isTrashed"],
        "isFavorite": item["isFavorite"],
        "hasThumbnail": bool(item.get("thumbhash")),
        **{k: exif.get(k) for k in ("fileSizeInByte", "timeZone", "make", "model", "latitude", "longitude", "city", "description", "rating")},
    }


def differences(intended: dict, server: dict) -> list[str]:
    """Where the server stored something else than the catalogue asked for (reported, not fatal)."""
    pairs = [
        ("width", server["width"], intended["width"]),
        ("height", server["height"], intended["height"]),
        ("fileSizeInByte", server["fileSizeInByte"], intended["fileSizeInByte"]),
        ("type", server["type"], "VIDEO" if intended["durationSeconds"] else "IMAGE"),
        ("fileCreatedAt", (server["fileCreatedAt"] or "")[:19], intended["takenAt"][:19]),
        ("localDateTime", (server["localDateTime"] or "")[:19], intended["takenLocal"]),
        ("fileModifiedAt", (server["fileModifiedAt"] or "")[:19], intended["fileModifiedAt"][:19]),
        # A picture has no duration: the server answers null (0 would mean the same).
        ("duration (ms)", server["duration"] or 0, (intended["durationSeconds"] or 0) * 1000),
        ("thumbnail", server["hasThumbnail"], True),
    ]
    return [f"{name}: wanted {want!r}, server has {got!r}" for name, got, want in pairs if got != want]


def check_guards_on_server(records: list[dict]) -> list[str]:
    """The promises of GUARDS, checked against what the server actually stored."""
    problems = []
    for r in records:
        s, name = r["server"], r["originalFileName"]
        if s["description"]:
            problems.append(f"{name}: has a description")
        if s["rating"] is not None:
            problems.append(f"{name}: has a rating")
        if s["isFavorite"]:
            problems.append(f"{name}: is a favourite")
        if s["latitude"] is not None or s["city"]:
            problems.append(f"{name}: has a position")
        if s["make"] or s["model"]:
            problems.append(f"{name}: has camera data")
        if s["visibility"] != "timeline" or s["isTrashed"]:
            problems.append(f"{name}: is not in the timeline")
        if r["owner"] == "alex" and str(GUARDS["alexNoYear"]) in ((s["fileCreatedAt"] or "")[:4], (s["localDateTime"] or "")[:4]):
            problems.append(f"{name}: taken in {GUARDS['alexNoYear']}")
    return problems


def search_all(api: Api, body: dict) -> list[dict]:
    items: list[dict] = []
    page = 1
    while page:
        resp = api.post("/search/metadata", {**body, "size": 1000, "page": page})["assets"]
        items += resp["items"]
        page = int(resp["nextPage"]) if resp.get("nextPage") else 0
    return items


def check_on_server(base: str, apis: dict[str, Api], manifest: dict, specs: list[dict], state: dict[str, dict], album_ids: dict[str, str]) -> tuple[list[str], dict]:
    """What the data set promises as a whole, asked from the server. Returns (problems, facts for the manifest)."""
    problems: list[str] = []
    facts: dict = {}
    users = manifest["users"]
    owner = apis["owner"]
    videos = [s for s in specs if s["kind"] == "video"]
    longest = max(videos, key=lambda v: state[v["id"]]["duration"] or 0)
    shortest = min(videos, key=lambda v: state[v["id"]]["duration"] or 0)

    # The longest video is older than everything owner can see: owner's own assets, every partner's (casey's too),
    # and whatever sits in an album owner can read. Asked in every visibility, trash included.
    seen: dict[str, dict] = {i["id"]: i for i in search_all(owner, {"withDeleted": True})}
    for key in sorted({p["sharedBy"] for p in manifest["partners"] if p["sharedWith"] == "owner"}):
        partner = Api(base, api_key=users[key]["apiKey"])
        seen.update({i["id"]: i for i in search_all(partner, {"withDeleted": True}) if i["ownerId"] == users[key]["id"]})
    for album in owner.get("/albums"):
        seen.update({i["id"]: i for i in search_all(owner, {"albumIds": [album["id"]], "withDeleted": True})})
    oldest = min(seen.values(), key=lambda i: (i["fileCreatedAt"], i["id"]))
    own = [i for i in seen.values() if i["ownerId"] == users["owner"]["id"]]
    newer_own = sum(i["fileCreatedAt"] > state[longest["id"]]["fileCreatedAt"] for i in own if i["id"] != longest["id"])
    facts["longestVideo"] = {"name": longest["name"], "id": longest["id"], "durationMs": state[longest["id"]]["duration"],
                             "fileCreatedAt": state[longest["id"]]["fileCreatedAt"], "assetsOwnerCanSee": len(seen), "ownAssetsNewer": newer_own}
    if longest["owner"] != "owner" or oldest["id"] != longest["id"]:
        problems.append(f"the longest video ({longest['name']}) is not the oldest asset owner can see; that is {oldest['originalFileName']} ({oldest['fileCreatedAt']})")
    if newer_own <= 1000:
        problems.append(f"only {newer_own} of owner's assets are newer than {longest['name']}; more than 1,000 are wanted")
    newest_video = max(videos, key=lambda v: state[v["id"]]["fileCreatedAt"])
    facts["shortestVideo"] = {"name": shortest["name"], "id": shortest["id"], "durationMs": state[shortest["id"]]["duration"],
                              "fileCreatedAt": state[shortest["id"]]["fileCreatedAt"]}
    if newest_video is not shortest:
        problems.append(f"the shortest video ({shortest['name']}) is not the newest of the videos; that is {newest_video['name']}")

    # Smart search: every asset in an album has an embedding, and inside every album the circles come before the squares.
    by_id = {s["id"]: s for s in specs}
    smart: dict = {}
    for album in ALBUMS:
        wanted = [s for s in specs if album["key"] in s["albums"]]
        try:
            found = [i["id"] for i in owner.post("/search/smart", {"query": SMART_QUERY, "albumIds": [album_ids[album["key"]]], "size": 100})["assets"]["items"]]
            if any(s["owner"] == MEMBER for s in wanted):
                # owner's smart search leaves the member's assets out; ask the member for those.
                theirs = apis[MEMBER].post("/search/smart", {"query": SMART_QUERY, "albumIds": [album_ids[album["key"]]], "size": 100})["assets"]["items"]
                without = [s["name"] for s in wanted if s["owner"] == MEMBER and s["id"] not in {i["id"] for i in theirs}]
                problems += [f"smart search as {MEMBER} in '{album['key']}' does not find {n} (no embedding yet?)" for n in without]
        except ApiError as e:
            problems.append(f"smart search in '{album['key']}' failed: {e}")
            continue
        missing = [s["name"] for s in wanted if s["owner"] != MEMBER and s["id"] not in found]
        problems += [f"smart search in '{album['key']}' does not find {n} (no embedding yet?)" for n in missing]
        order = [by_id[i]["name"] for i in found if i in by_id]
        circles = [n for n, name in enumerate(order) if "red_circle" in name]
        squares = [n for n, name in enumerate(order) if "blue_square" in name]
        if not circles or not squares or max(circles) > min(squares):
            problems.append(f"smart search '{SMART_QUERY}' in '{album['key']}' does not rank every circle before every square: {order}")
        smart[album["key"]] = order
    facts["smartOrderInAlbum"] = smart

    # mobile/test/skylab/e2e: the first 200 smart results must hold fewer of alex's assets than manifest.assets[] has.
    alex_seeded = sum(a["owner"] == "alex" for a in manifest["assets"])
    top: list[dict] = []
    for page in range(1, GUARDS["smartTop"] // 100 + 1):
        top += owner.post("/search/smart", {"query": SMART_QUERY, "page": page, "size": 100, "visibility": "timeline"})["assets"]["items"]
    alex_top = sum(i["ownerId"] == users["alex"]["id"] for i in top)
    strangers = sorted({i["originalFileName"] for i in top if i["ownerId"] not in [users[k]["id"] for k in ("owner", "alex", "blake")]})
    facts["smartTop200"] = {"alexAssets": alex_top, "mustBeBelow": alex_seeded, "savAssets": sum(i["id"] in by_id for i in top)}
    if alex_top >= alex_seeded:
        problems.append(f"the first {GUARDS['smartTop']} smart results hold {alex_top} assets of alex; the older e2e test needs fewer than {alex_seeded}")
    if strangers:
        problems.append(f"smart search without an album returns assets of somebody owner does not search: {strangers}")
    return problems, facts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="generate the files and print the plan; upload and change nothing (videos are still rendered in the server container)")
    parser.add_argument("--skip-wait", action="store_true", help="do not wait for background jobs (the checks against the server are then skipped)")
    parser.add_argument("--drain-timeout", type=float, default=30, help="minutes to wait for all jobs after uploading")
    args = parser.parse_args()

    base = base_url()
    manifest = load_manifest()
    if "extras" not in manifest:
        raise SystemExit("the manifest has no `extras` (seed.py rewrites it): run python3 seed_extras.py first")
    users = manifest["users"]
    partners = {(p["sharedBy"], p["sharedWith"]) for p in manifest["partners"]}
    if (MEMBER, "owner") in partners or ("owner", MEMBER) in partners:
        raise SystemExit(f"{MEMBER} is a partner of owner according to the manifest; the data set needs a member who is not")
    not_sharing = [key for key in SHARE_WITH_OWNER if (key, "owner") not in partners]
    if not_sharing:
        raise SystemExit(f"{not_sharing} do not share with owner according to the manifest; run seed.py first")
    apis = {key: Api(base, api_key=users[key]["apiKey"]) for key in SAVED_OWNERS}
    admin = apis["owner"]

    print(f">> saved-search data set for {base}")
    specs = catalogue()
    print(f">> preparing {len(specs)} files")
    build_files(specs)
    check_design(specs)
    if args.dry_run:
        print_plan(specs)
        print("\ndry run: nothing was uploaded or changed")
        return

    version = admin.get("/server/version")
    found = (version["major"], version["minor"], version["patch"])
    if found != EXPECTED_VERSION:
        raise SystemExit(f"server reports v{'.'.join(map(str, found))}, expected v{'.'.join(map(str, EXPECTED_VERSION))}")
    for key in SAVED_OWNERS:
        try:
            me = apis[key].get("/users/me")
        except ApiError as e:
            raise SystemExit(f"the manifest's API key for {key} does not work ({e}); run seed.py first") from None
        if me["id"] != users[key]["id"]:
            raise SystemExit(f"the manifest's API key for {key} belongs to another user; run seed.py first")
    for direction in ("shared-with", "shared-by"):
        if users[MEMBER]["id"] in {p["id"] for p in admin.get("/partners", direction=direction)}:
            raise SystemExit(f"{MEMBER} is a partner of owner on the server ({direction}); the data set needs a member who is not")

    refuse_changed_files(specs, fetch_saved(apis, users), users)

    print(f">> uploading {len(specs)} assets, one at a time")
    upload_in_order(apis, users, specs)
    created = [s for s in specs if s["uploadStatus"] == "created"]
    print(f"   {len(created)} new, {len(specs) - len(created)} already on the server")
    if created and not args.skip_wait:
        seed.wait_for_queues(admin, "metadata extraction", ["metadataExtraction", "sidecar"], 30)

    print(">> albums")
    changes = apply_albums(apis, users, specs)
    for line in changes:
        print(f"   {line}")
    if not changes:
        print("   nothing to do")

    drained = False
    if not args.skip_wait:
        drained = seed.wait_for_queues(admin, "the asset jobs (thumbnails, video durations, smart-search embeddings)", asset_queues(admin), args.drain_timeout)

    # Read everything back for the manifest.
    state = fetch_saved(apis, users)
    missing = [s["name"] for s in specs if s["id"] not in state]
    if missing:
        raise SystemExit(f"uploaded but not found again on the server: {missing}")
    records = []
    notes: list[str] = []
    for s in specs:
        intended = intended_record(s)
        server = server_record(state[s["id"]])
        diff = differences(intended, server)
        notes += [f"{s['name']}: {d}" for d in diff]
        records.append(
            {
                "id": s["id"],
                "owner": s["owner"],
                "ownerId": users[s["owner"]]["id"],
                "originalFileName": s["name"],
                "checksum": s["checksum"],
                "checksumSha1Hex": s["checksumSha1Hex"],
                "type": "VIDEO" if s["kind"] == "video" else "IMAGE",
                "uploadStatus": s["uploadStatus"],
                "intended": intended,
                "server": server,
                "serverDiffersFromIntended": diff,
            }
        )
    guard_problems = check_guards_on_server(records)

    albums_out: dict[str, dict] = {}
    for album in ALBUMS:
        api = apis[album["owner"]]
        on_server = seed_extras.owned_album(api, users[album["owner"]]["id"], album["name"])
        inside = seed_extras.album_members(api, on_server["id"]) if on_server else set()
        wanted = {s["id"] for s in specs if album["key"] in s["albums"]}
        if inside != wanted:
            guard_problems.append(f"album '{album['name']}' holds {len(inside)} assets on the server, {len(wanted)} were put in ({len(inside ^ wanted)} differ)")
        albums_out[album["key"]] = {
            "id": on_server["id"] if on_server else None,
            "name": album["name"],
            "owner": album["owner"],
            "ownerId": users[album["owner"]]["id"],
            "sharedWith": [{"user": k, "userId": users[k]["id"], "role": role} for k, role in album["sharedWith"]],
            "assetIds": sorted(wanted),
            "assetNames": sorted(s["name"] for s in specs if album["key"] in s["albums"]),
        }

    facts: dict = {}
    if not args.skip_wait:
        print(">> checking the data set against the server")
        server_problems, facts = check_on_server(base, apis, manifest, specs, state, {k: a["id"] for k, a in albums_out.items()})
        guard_problems += server_problems

    counts: dict[str, int] = {}
    for r in records:
        counts[r["owner"]] = counts.get(r["owner"], 0) + 1

    manifest = load_manifest()  # re-read: nothing but `saved` is replaced
    manifest["saved"] = {
        "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "seed_saved.py",
        "fileNamePrefix": PREFIX,
        "ownerTags": TAGS,
        "counts": counts,
        "jobsDrained": drained,
        "nonPartnerMember": {"user": MEMBER, "userId": users[MEMBER]["id"], "name": users[MEMBER]["name"]},
        "smartQuery": SMART_QUERY,
        "albumIds": {key: album["id"] for key, album in albums_out.items()},
        "assetIds": {r["originalFileName"]: r["id"] for r in records},
        "albums": albums_out,
        "uploadOrder": [s["name"] for s in upload_order(specs)],
        "guards": GUARDS,
        "checkedOnServer": facts,
        "serverDiffersFromIntended": notes,
        "assets": records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1))

    print(f"\n>> wrote `saved` to {MANIFEST_PATH}")
    print("   sav_ assets per owner: " + ", ".join(f"{k}={counts.get(k, 0)}" for k in SAVED_OWNERS))
    print(f"   uploaded now: {len(created)}; changes made to albums: {len(changes)}")
    if not args.skip_wait:
        print(f"   jobs drained: {drained}")
        failed = {name: s["failed"] for name, s in seed.queue_snapshot(admin).items() if s["failed"]}
        print(f"   queues with failed jobs: {json.dumps(failed)}")
    if facts:
        longest, shortest, top = facts["longestVideo"], facts["shortestVideo"], facts["smartTop200"]
        print(f"   longest video: {longest['name']} ({longest['durationMs']} ms, taken {longest['fileCreatedAt']}), the oldest of the "
              f"{longest['assetsOwnerCanSee']} assets owner can see; {longest['ownAssetsNewer']} of owner's own assets are newer")
        print(f"   shortest video: {shortest['name']} ({shortest['durationMs']} ms, taken {shortest['fileCreatedAt']}), the newest of the videos")
        for key, order in facts["smartOrderInAlbum"].items():
            print(f"   smart '{SMART_QUERY}' in '{key}': " + ", ".join(order))
        print(f"   first {GUARDS['smartTop']} smart results without an album: {top['alexAssets']} of alex (must stay below {top['mustBeBelow']}), {top['savAssets']} sav_ assets")
    if notes:
        print("   the server stored something else than asked for:")
        for line in notes:
            print(f"     - {line}")
    else:
        print("   the server stored everything as asked")
    if guard_problems:
        raise SystemExit("!! the data set is not what it should be:\n  - " + "\n  - ".join(guard_problems))
    if not created and not changes:
        print("   nothing new: the server already had every sav_ asset and album in its final state")
    print("\nNext: python3 expectations.py && python3 verify.py")


if __name__ == "__main__":
    main()
