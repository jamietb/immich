#!/usr/bin/env python3
"""Add the "extras" data set to the already seeded test server: assets for the
library choice (SL-002), saved searches (SL-003) and advanced filters (SL-004).

Usage:  python3 seed_extras.py [--dry-run] [--skip-wait] [--today YYYY-MM-DD] [--drain-timeout MIN]

Run AFTER seed.py. Idempotent: files are recognised by checksum (the upload comes
back as `duplicate`), and descriptions, ratings, favourites, albums, the stack,
the Live Photo link, the edit, the archived and the trashed asset are only
written when the server does not have them yet. A second run reports nothing new.

What it adds (file names all start with `adv_`; tags: ow = owner, ax = alex,
bk = blake, cy = casey, the partner that is hidden from owner's timeline):
formats JPEG/PNG/WEBP/TIFF/MP4, small to 12 MP dimensions in every orientation,
files from a few kB to several MB, complete / partial / no EXIF, GPS on and off
(with a near and a far point for radius tests), dates across years and around
New Year, dates relative to today, and API-side state (descriptions, ratings,
favourites, albums, a stack, a Live Photo, an edited, an archived and a trashed
asset). The catalogue is `catalogue()` below; README.md has the overview.

Existing data is not touched, and the extras are designed so that every query
the older tests assert on returns exactly what it did before (see GUARDS).
The only setting changed is `ratings.enabled` in owner's preferences.

Results go to `.state/manifest.json` under the new top-level key `extras`;
everything seed.py wrote stays as it is. (seed.py rewrites the manifest, so run
this script again after it.)

Dates "relative to today" (taken 2, 5, 12, ... days ago; "on this day" in an
earlier year) are sent as the upload's file dates, not written into the files,
so the file bytes never change. When the script runs on a later day it moves
those dates forward through the API. Today is the host's calendar date.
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
import colorsys  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402

import piexif  # noqa: E402
from PIL import Image, ImageDraw, ImageOps  # noqa: E402

import seed  # noqa: E402  (helpers only; importing it does not run it)
from common import (  # noqa: E402
    DOCKER_CONTEXT,
    EXPECTED_VERSION,
    GENERATED_DIR,
    MANIFEST_PATH,
    SERVER_CONTAINER,
    Api,
    ApiError,
    base_url,
    load_manifest,
)

# --------------------------------------------------------------------------- #
# Design constants
# --------------------------------------------------------------------------- #

EXTRAS_DIR = GENERATED_DIR / "extras"
PREFIX = "adv_"
TAGS = {"owner": "ow", "alex": "ax", "blake": "bk", "casey": "cy"}
EXTRA_OWNERS = list(TAGS)

# The three cameras of seed.py plus two new ones. `Canon / EOS R5` is only used
# for casey: the older tests count owner's, alex's and blake's EOS R5 photos.
APPLE, SONY = seed.CAMERAS[1], seed.CAMERAS[2]
CANON_R5 = seed.CAMERAS[0]
CANON_R6 = ("Canon", "EOS R6")  # existing make, new model
FUJI = ("FUJIFILM", "X-T5")  # new make
LENS_ZOOM = "FE 24-70mm F2.8 GM II"
LENS_PRIME = "XF 23mm F1.4 R LM WR"

# Words used in descriptions. None of them occurs in seed.py's descriptions.
WORD = "lantern"
OTHER_WORDS = ["quartz", "harbour"]

# Size bands in which "1 MB" / "100 kB" would mean different things in decimal
# and binary units. No generated file may fall inside them.
AMBIGUOUS_SIZE_BANDS = [(100_000, 102_400), (1_000_000, 1_048_576)]

# What the older tests assert on (verify.py and mobile/test/skylab/e2e). The
# extras must not add a single hit to any of these queries.
GUARDS = {
    "fileNameWords": [
        "beach", "bulk", "shared-duplicate", "clip", "mountain", "city", "forest", "garden", "desert",
        "owner", "alex", "blake", "casey", "frankie", "evan", "dana",
    ],  # fmt: skip
    "descriptionWords": [
        "picnic", "holiday", "summer", "sunset", "hiking", "trip", "city", "break", "birthday", "dinner", "family",
        "autumn", "walk", "party", "spring", "flowers", "road", "duplicate", "bulk", "filler", "video", "owner=",
    ],  # fmt: skip
    # For the libraries owner can search (owner, alex, blake):
    "noCity": "Paris",
    "noCamera": CANON_R5,
    # For alex (the partner the older e2e test filters on):
    "alexNoYear": 2019,
    "alexNoFavourites": True,
    "alexMaxAssets": 12,  # keeps "the top 200 smart results do not hold every alex asset" true whatever the ranking
}

EARTH_RADIUS_KM = 6371.0088


def offset_km(point: tuple[float, float], north_km: float = 0.0, east_km: float = 0.0) -> tuple[float, float]:
    lat, lon = point
    dlat = math.degrees(north_km / EARTH_RADIUS_KM)
    dlon = math.degrees(east_km / (EARTH_RADIUS_KM * math.cos(math.radians(lat))))
    return (round(lat + dlat, 6), round(lon + dlon, 6))


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def days_ago(today: dt.date, n: int) -> dt.datetime:
    return dt.datetime.combine(today - dt.timedelta(days=n), dt.time(12, 0, 0))


def same_day_earlier(today: dt.date, years: int) -> dt.datetime:
    """Today's month/day `years` years back; skips 2019 (see GUARDS) and years without that day."""
    year = today.year - years
    while True:
        if year != GUARDS["alexNoYear"]:
            try:
                return dt.datetime(year, today.month, today.day, 12, 0, 0)
            except ValueError:  # 29 February
                pass
        year -= 1


# --------------------------------------------------------------------------- #
# Catalogue
# --------------------------------------------------------------------------- #

ALBUMS = [
    # key, name, owner, shared with (user key, role)
    {"key": "A", "name": "adv album A", "owner": "owner", "sharedWith": []},
    {"key": "B", "name": "adv album B", "owner": "owner", "sharedWith": []},
    {"key": "shared", "name": "adv album shared", "owner": "alex", "sharedWith": [("owner", "viewer")]},
    # Not shared: owner cannot know about it, so its asset counts as "in no album" for owner.
    {"key": "private", "name": "adv album private", "owner": "alex", "sharedWith": []},
]


def catalogue(today: dt.date) -> list[dict]:
    """Every extra asset: how the file is made and what is done to it after upload."""
    specs: list[dict] = []
    london, new_york, tokyo, paris = (seed.CITIES[c] for c in ("London", "New York", "Tokyo", "Paris"))

    def add(owner: str, n: int, slug: str, ext: str, **kw) -> dict:
        name = kw.pop("name", None) or f"{PREFIX}{TAGS[owner]}_{n:02d}_{slug}.{ext}"
        spec = {
            "owner": owner,
            "code": f"{TAGS[owner]}-{n:02d}",
            "name": name,
            "ext": ext,
            "kind": "video" if ext == "mp4" else "image",
            "note": kw.pop("note", ""),
            "edge": kw.pop("edge", None),
            # file content
            "size": kw.pop("size"),
            "fill": kw.pop("fill", "flat"),
            "quality": kw.pop("quality", 88),
            "video": kw.pop("video", None),
            # dates: `taken` is the local wall-clock time, `tz` its UTC offset
            "taken": kw.pop("taken", None),
            "tz": kw.pop("tz", "+00:00"),
            "exifDate": kw.pop("exif_date", True),
            "daysAgo": kw.pop("days_ago", None),
            "yearsAgo": kw.pop("years_ago", None),
            # EXIF
            "camera": kw.pop("camera", None),
            "lens": kw.pop("lens", None),
            "iso": kw.pop("iso", None),
            "fNumber": kw.pop("f", None),
            "focal": kw.pop("focal", None),
            "exposure": kw.pop("shutter", None),  # (numerator, denominator) seconds
            "orientation": kw.pop("orientation", None),
            "gps": kw.pop("gps", None),
            "gpsNote": kw.pop("gps_note", None),
            # after upload, through the API
            "description": kw.pop("description", ""),
            "rating": kw.pop("rating", None),
            "favourite": kw.pop("favourite", False),
            "archive": kw.pop("archive", False),
            "trash": kw.pop("trash", False),
            "stack": kw.pop("stack", None),
            "albums": kw.pop("albums", []),
            "liveMotion": kw.pop("live_motion", None),
            "hiddenMotion": kw.pop("hidden_motion", False),
            "crop": kw.pop("crop", None),
        }
        if kw:
            raise TypeError(f"unknown catalogue fields for {name}: {sorted(kw)}")
        if spec["daysAgo"] is not None:
            spec["taken"], spec["exifDate"] = days_ago(today, spec["daysAgo"]), False
        elif spec["yearsAgo"] is not None:
            spec["taken"], spec["exifDate"] = same_day_earlier(today, spec["yearsAgo"]), False
        elif isinstance(spec["taken"], str):
            spec["taken"] = dt.datetime.fromisoformat(spec["taken"])
        specs.append(spec)
        return spec

    def clip(seconds: int, source: str = "testsrc", noisy_kbps: int | None = None) -> dict:
        """A test video: lavfi source, length, and (for a large file) noise at a fixed bitrate."""
        return {"seconds": seconds, "source": source, "noisyKbps": noisy_kbps}

    # Complete EXIF sets: ISO, aperture, focal length, shutter speed.
    low = dict(iso=100, f=(4, 1), focal=(50, 1), shutter=(1, 60))
    fast = dict(iso=800, f=(18, 10), focal=(24, 1), shutter=(1, 1000))
    night = dict(iso=6400, f=(11, 1), focal=(200, 1), shutter=(2, 1))

    # ---- owner ------------------------------------------------------------ #
    o = "owner"
    add(o, 1, "land_large", "jpg", size=(4032, 3024), fill=("noisebox", (1800, 1300)), taken="2021-06-15 10:00:00",
        camera=SONY, lens=LENS_ZOOM, **low, gps=london, gps_note="London centre",
        description=f"adv {WORD} harbour", rating=5, albums=["A"], note="12 MP landscape, complete EXIF, > 1 MB")
    add(o, 2, "port_large", "jpg", size=(3024, 4032), fill="gradient", taken="2018-03-10 09:30:00",
        camera=APPLE, **fast, gps=new_york, gps_note="New York centre",
        rating=4, favourite=True, albums=["A", "B"], note="12 MP portrait, camera without lens, in both albums")
    add(o, 3, "square_large", "jpg", size=(3000, 3000), fill="gradient", taken="2023-07-01 21:15:00",
        camera=FUJI, lens=LENS_PRIME, **night,
        description="adv quartz", rating=3, albums=["B"], note="9 MP square (below the 10 MP threshold)")
    add(o, 4, "small_stripped", "jpg", size=(640, 480), taken="2016-02-29 08:00:00", exif_date=False,
        note="stripped JPEG: no EXIF at all, a few kB, date from the upload")
    add(o, 5, "wide_16x9", "jpg", size=(1920, 1080), fill="gradient", taken="2022-01-01 00:30:00",
        camera=CANON_R6, lens=LENS_ZOOM, iso=800, f=(4, 1), focal=(50, 1), shutter=(1, 60), gps=tokyo, gps_note="Tokyo centre",
        albums=["B"], note="16:9, first minutes of January")
    add(o, 6, "ultrawide_21x9", "jpeg", size=(2560, 1080), fill="gradient", taken="2021-12-31 23:30:00",
        camera=SONY, description="adv quartz harbour", rating=1,
        note="21:9, .jpeg extension, camera but no lens/ISO, last minutes of December")
    add(o, 7, "noise_small", "png", size=(640, 480), fill="noise", taken="2020-08-08 16:00:00", exif_date=False,
        note="PNG without EXIF: 0.3 MP but about 0.9 MB (noise does not compress)")
    add(o, 8, "", "png", name=f"{PREFIX}Screenshot_2025-03-14_ow_08.png", size=(1170, 2532), fill="screen",
        taken="2025-03-14 09:26:00", exif_date=False, note="screenshot by name and by PNG without camera")
    add(o, 9, "camera", "png", size=(1600, 1200), fill="gradient", taken="2024-05-05 13:00:00",
        camera=FUJI, lens=LENS_PRIME, **low, gps=london, gps_note="London centre",
        albums=["B"], note="ordinary PNG picture WITH camera EXIF: not a screenshot")
    add(o, 10, "format", "webp", size=(2048, 1536), fill="gradient", taken="2017-09-09 11:00:00",
        camera=SONY, iso=100, description="adv harbour", rating=2, note="WEBP with EXIF, ISO but no lens")
    add(o, 11, "format", "tif", size=(800, 600), fill="gradient", taken="2015-11-20 18:00:00",
        camera=CANON_R6, lens=LENS_ZOOM, iso=6400, f=(18, 10), focal=(24, 1), shutter=(1, 1000),
        note="uncompressed TIFF: 0.5 MP but 1.4 MB")
    add(o, 12, "big_noise", "jpg", size=(2400, 1800), fill="noise", quality=92, taken="2022-12-25 17:00:00",
        camera=APPLE, iso=6400, f=(18, 10), focal=(24, 1), shutter=(1, 60), favourite=True,
        note="several MB of noise, ISO 6400, in no album")
    add(o, 13, "exifrot6", "jpg", size=(1600, 1200), fill="gradient", orientation=6, taken="2017-04-04 12:00:00",
        camera=APPLE, **fast, edge="exif-orientation",
        note="pixels are 1600x1200 with EXIF Orientation 6: the server reports 1200x1600 (portrait)")
    add(o, 14, "localdate_tz9", "jpg", size=(1024, 768), fill="gradient", taken="2024-01-01 02:00:00", tz="+09:00",
        camera=SONY, lens=LENS_ZOOM, iso=800, f=(4, 1), focal=(50, 1), shutter=(1, 60), gps=tokyo, gps_note="Tokyo centre",
        edge="local-date-differs-from-utc",
        note="taken 2024-01-01 02:00 at UTC+9: local date is 1 January 2024, the UTC instant is 31 December 2023")
    add(o, 15, "tokyo_near", "jpg", size=(1280, 960), fill="gradient", taken="2020-10-10 10:00:00",
        camera=APPLE, gps=offset_km(tokyo, north_km=1.5), gps_note="1.5 km north of Tokyo centre", albums=["A"])
    add(o, 16, "tokyo_far", "jpg", size=(1280, 960), fill="gradient", taken="2020-10-11 10:00:00",
        camera=APPLE, gps=offset_km(tokyo, east_km=12), gps_note="12 km east of Tokyo centre")
    for i, letter in enumerate("abc"):
        add(o, 17 + i, f"stack_{letter}", "jpg", size=(1600, 1200), fill="gradient", taken=f"2023-03-03 14:00:0{i}",
            camera=FUJI, lens=LENS_PRIME, **low, stack="burst",
            note="one of three stacked photos; the three differ only in name, pixels and second")
    add(o, 20, "archived", "jpg", size=(1024, 768), fill="gradient", taken="2021-02-02 10:00:00",
        camera=SONY, description=f"adv {WORD} archived", rating=5, favourite=True, archive=True,
        note="archived: must not show up in any timeline case")
    add(o, 21, "trashed", "jpg", size=(1024, 768), fill="gradient", taken="2021-02-03 10:00:00",
        camera=APPLE, description=f"adv {WORD} trashed", rating=5, trash=True,
        note="in the trash: must not show up in any timeline case")
    add(o, 22, "live_still", "jpg", size=(1440, 1080), fill="gradient", taken="2025-07-04 12:00:00",
        camera=APPLE, iso=100, f=(18, 10), focal=(24, 1), shutter=(1, 60), gps=new_york, gps_note="New York centre",
        live_motion=f"{PREFIX}ow_35_live_motion.mp4", note="Live Photo: linked to the hidden motion video")
    add(o, 35, "live_motion", "mp4", size=(640, 480), taken="2025-07-04 12:00:00", video=clip(2),
        hidden_motion=True, note="motion part of the Live Photo: the server hides it")
    add(o, 23, "edited_crop", "jpg", size=(1600, 1200), fill="gradient", taken="2022-06-06 15:00:00",
        camera=SONY, crop={"x": 200, "y": 150, "width": 1200, "height": 900}, edge="edited",
        note="cropped on the server to 1200x900 (same shape): isEdited")
    add(o, 24, "short", "mp4", size=(640, 360), taken="2021-08-01 10:00:00",
        video=clip(2), gps=london, gps_note="London centre (QuickTime location tag)",
        description="adv quartz", edge="video-local-time-from-gps",
        note="2 s video with a location: the server derives the time zone from it (local 11:00, UTC 10:00)")
    add(o, 25, "medium", "mp4", size=(1280, 720), taken="2023-02-14 19:00:00", video=clip(8),
        favourite=True, description=f"adv {WORD}", note="8 s video, small file")
    add(o, 26, "long_big", "mp4", size=(1920, 1080), taken="2024-09-09 09:00:00",
        video=clip(20, source="testsrc2", noisy_kbps=2500), rating=4, albums=["A"],
        note="20 s video, several MB")
    add(o, 27, "portrait", "mp4", size=(360, 640), taken="2022-11-11 11:00:00", video=clip(4, source="smptebars"),
        note="4 s portrait video (9:16)")
    add(o, 28, "recent_2d", "jpg", size=(1024, 768), fill="gradient", days_ago=2, camera=APPLE)
    add(o, 29, "recent_5d", "jpeg", size=(1024, 768), fill="gradient", days_ago=5, note="no EXIF at all")
    add(o, 30, "recent_12d", "jpg", size=(1024, 768), fill="gradient", days_ago=12, camera=SONY)
    add(o, 31, "recent_25d", "jpg", size=(1024, 768), fill="gradient", days_ago=25, camera=FUJI)
    add(o, 32, "older_45d", "jpg", size=(1024, 768), fill="gradient", days_ago=45, camera=APPLE)
    add(o, 33, "onthisday", "jpg", size=(1024, 768), fill="gradient", years_ago=4, camera=SONY)
    add(o, 34, "screenshot_named", "jpg", size=(1179, 2556), fill="screen", quality=70, taken="2024-02-02 08:00:00",
        camera=APPLE, note="JPEG with camera EXIF whose name contains `screenshot`")

    # ---- alex (in owner's timeline; see GUARDS for what alex must not get) -- #
    a = "alex"
    add(a, 1, "port_large", "jpg", size=(3024, 4032), fill="gradient", taken="2017-12-31 22:00:00",
        camera=APPLE, iso=100, f=(18, 10), focal=(24, 1), shutter=(1, 1000), gps=london, gps_note="London centre",
        description=f"adv {WORD}", rating=5, albums=["A"], note="in owner's album A")
    add(a, 2, "land_large", "jpg", size=(4032, 3024), fill=("noisebox", (1800, 1300)), taken="2018-01-01 01:00:00",
        camera=SONY, lens=LENS_ZOOM, iso=800, f=(4, 1), focal=(50, 1), shutter=(1, 60),
        gps=offset_km(new_york, north_km=2), gps_note="2 km north of New York centre", rating=4, albums=["shared"])
    add(a, 3, "square", "webp", size=(2000, 2000), fill="gradient", taken="2023-05-05 20:00:00",
        camera=FUJI, lens=LENS_PRIME, **night, note="ISO 6400, in no album")
    add(a, 4, "plain", "png", size=(640, 480), taken="2020-12-15 10:00:00", exif_date=False, note="PNG without EXIF")
    add(a, 5, "", "png", name=f"{PREFIX}Screenshot_2025-01-20_ax_05.png", size=(1170, 2532), fill="screen",
        taken="2025-01-20 07:45:00", exif_date=False)
    add(a, 6, "wide_16x9", "jpg", size=(1920, 1080), fill="gradient", taken="2022-02-02 12:00:00", exif_date=False,
        albums=["private"], note="stripped JPEG; only in alex's private album, which owner cannot see")
    add(a, 7, "short", "mp4", size=(640, 360), taken="2021-04-04 14:00:00", video=clip(2))
    add(a, 8, "medium_big", "mp4", size=(1280, 720), taken="2024-06-06 18:00:00",
        video=clip(8, source="testsrc2", noisy_kbps=2000), description="adv quartz", note="8 s video, about 2 MB")
    add(a, 9, "recent_3d", "jpg", size=(1024, 768), fill="gradient", days_ago=3, camera=APPLE)
    add(a, 10, "recent_20d", "jpg", size=(1024, 768), fill="gradient", days_ago=20, note="no EXIF at all")
    add(a, 11, "onthisday", "jpg", size=(1024, 768), fill="gradient", years_ago=6, camera=SONY)
    add(a, 12, "tokyo", "tif", size=(800, 600), fill="gradient", taken="2016-06-06 06:00:00",
        camera=CANON_R6, lens=LENS_ZOOM, **low, gps=tokyo, gps_note="Tokyo centre", albums=["shared"])

    # ---- blake (in owner's timeline) -------------------------------------- #
    b = "blake"
    add(b, 1, "land", "jpg", size=(4032, 3024), fill="gradient", taken="2021-11-30 10:00:00",
        camera=FUJI, lens=LENS_PRIME, **low, gps=new_york, gps_note="New York centre", description=f"adv {WORD}")
    add(b, 2, "port", "jpeg", size=(1080, 1920), fill="gradient", taken="2020-12-31 23:59:30",
        camera=APPLE, iso=6400, f=(18, 10), focal=(24, 1), shutter=(1, 1000),
        gps=offset_km(london, north_km=10), gps_note="10 km north of London centre", note="9:16 portrait photo")
    add(b, 3, "plain", "png", size=(800, 800), fill="noise", taken="2022-01-01 00:00:30", exif_date=False,
        note="square PNG without EXIF, about 1.9 MB")
    add(b, 4, "long_small", "mp4", size=(640, 360), taken="2023-10-10 10:00:00", video=clip(20),
        note="20 s video in a small file: long but not large")
    add(b, 5, "recent_4d", "jpg", size=(1024, 768), fill="gradient", days_ago=4, camera=SONY)
    add(b, 6, "onthisday", "jpg", size=(1024, 768), fill="gradient", years_ago=5, camera=APPLE)
    add(b, 7, "telephoto", "jpg", size=(1600, 1200), fill="gradient", taken="2016-07-07 07:00:00",
        camera=SONY, lens=LENS_ZOOM, iso=800, f=(11, 1), focal=(200, 1), shutter=(2, 1), rating=2)
    add(b, 8, "format", "webp", size=(1200, 1200), fill="gradient", taken="2024-12-20 12:00:00", exif_date=False,
        note="square WEBP without EXIF")

    # ---- casey (shares with owner, hidden from owner's timeline) ---------- #
    c = "casey"
    add(c, 1, "paris_land", "jpg", size=(4032, 3024), fill=("noisebox", (1800, 1300)), taken="2021-12-25 10:00:00",
        camera=CANON_R5, lens=LENS_ZOOM, **low, gps=paris, gps_note="Paris centre",
        description=f"adv {WORD}", rating=5, favourite=True,
        note="casey's favourite: the server never shows a partner's favourite flag to owner")
    add(c, 2, "port", "jpg", size=(3024, 4032), fill="gradient", taken="2018-08-08 08:00:00",
        camera=APPLE, **fast, gps=offset_km(tokyo, north_km=-3), gps_note="3 km south of Tokyo centre")
    add(c, 3, "", "png", name=f"{PREFIX}Screenshot_2025-05-05_cy_03.png", size=(1170, 2532), fill="screen",
        taken="2025-05-05 05:05:00", exif_date=False)
    add(c, 4, "medium_big", "mp4", size=(1280, 720), taken="2022-03-03 13:00:00",
        video=clip(8, source="testsrc2", noisy_kbps=2000))
    add(c, 5, "recent_2d", "jpg", size=(1024, 768), fill="gradient", days_ago=2, note="no EXIF at all")
    add(c, 6, "onthisday", "jpg", size=(1024, 768), fill="gradient", years_ago=3, camera=FUJI, lens=LENS_PRIME, **night)
    add(c, 7, "square", "png", size=(900, 900), fill="gradient", taken="2020-01-01 00:10:00", camera=SONY,
        note="PNG with camera EXIF")
    add(c, 8, "short", "mp4", size=(360, 640), taken="2023-12-31 20:00:00", video=clip(2, source="smptebars"))
    return specs


# --------------------------------------------------------------------------- #
# File generation (deterministic; cached in .state/generated/extras)
# --------------------------------------------------------------------------- #

MIME = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp", "tif": "image/tiff", "mp4": "video/mp4"}
PIL_FORMAT = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP", "tif": "TIFF"}


def utc_instant(spec: dict) -> dt.datetime:
    """`taken` (local wall clock) minus its UTC offset."""
    sign = 1 if spec["tz"][0] == "+" else -1
    hours, minutes = int(spec["tz"][1:3]), int(spec["tz"][4:6])
    return spec["taken"] - sign * dt.timedelta(hours=hours, minutes=minutes)


def exif_bytes(spec: dict) -> bytes | None:
    """None when the file is to carry no EXIF at all."""
    has_date = spec["exifDate"]
    if not (has_date or spec["camera"] or spec["gps"] or spec["orientation"]):
        return None
    zeroth: dict = {piexif.ImageIFD.Software: b"skylab-test-env seed_extras.py"}
    exif: dict = {}
    if spec["camera"]:
        zeroth[piexif.ImageIFD.Make] = spec["camera"][0].encode()
        zeroth[piexif.ImageIFD.Model] = spec["camera"][1].encode()
    if spec["orientation"]:
        zeroth[piexif.ImageIFD.Orientation] = spec["orientation"]
    if has_date:
        stamp = spec["taken"].strftime("%Y:%m:%d %H:%M:%S").encode()
        offset = spec["tz"].encode()
        zeroth[piexif.ImageIFD.DateTime] = stamp
        exif[piexif.ExifIFD.DateTimeOriginal] = stamp
        exif[piexif.ExifIFD.DateTimeDigitized] = stamp
        # An explicit offset stops the server deriving a zone from the GPS position.
        exif[piexif.ExifIFD.OffsetTimeOriginal] = offset
        exif[piexif.ExifIFD.OffsetTimeDigitized] = offset
        exif[piexif.ExifIFD.OffsetTime] = offset
    if spec["lens"]:
        exif[piexif.ExifIFD.LensModel] = spec["lens"].encode()
    if spec["iso"]:
        exif[piexif.ExifIFD.ISOSpeedRatings] = spec["iso"]
    if spec["fNumber"]:
        exif[piexif.ExifIFD.FNumber] = spec["fNumber"]
    if spec["focal"]:
        exif[piexif.ExifIFD.FocalLength] = spec["focal"]
    if spec["exposure"]:
        exif[piexif.ExifIFD.ExposureTime] = spec["exposure"]
    gps: dict = {}
    if spec["gps"]:
        lat, lon = spec["gps"]

        def dms(value: float):
            value = abs(value)
            deg = int(value)
            minutes = int((value - deg) * 60)
            seconds = round(((value - deg) * 60 - minutes) * 60 * 10000)
            return ((deg, 1), (minutes, 1), (seconds, 10000))

        gps = {
            piexif.GPSIFD.GPSVersionID: (2, 3, 0, 0),
            piexif.GPSIFD.GPSLatitudeRef: b"N" if lat >= 0 else b"S",
            piexif.GPSIFD.GPSLatitude: dms(lat),
            piexif.GPSIFD.GPSLongitudeRef: b"E" if lon >= 0 else b"W",
            piexif.GPSIFD.GPSLongitude: dms(lon),
        }
    return piexif.dump({"0th": zeroth, "Exif": exif, "GPS": gps})


def cool_colour(rng: random.Random) -> tuple[int, int, int]:
    """Greens to blues only: nothing here should look like the "red circle" the smart-search tests ask for."""
    r, g, b = colorsys.hsv_to_rgb(rng.uniform(0.33, 0.70), rng.uniform(0.25, 0.6), rng.uniform(0.5, 0.9))
    return (int(r * 255), int(g * 255), int(b * 255))


def render_image(spec: dict) -> Image.Image:
    w, h = spec["size"]
    rng = random.Random("adv-extras:" + spec["name"])
    c1, c2 = cool_colour(rng), cool_colour(rng)
    fill = spec["fill"]

    def gradient() -> Image.Image:
        ramp = Image.linear_gradient("L").resize((w, h), Image.BILINEAR)
        return ImageOps.colorize(ramp, c1, c2)

    if fill == "flat":
        img = Image.new("RGB", (w, h), c1)
    elif fill == "gradient":
        img = gradient()
    elif fill == "noise":
        img = Image.frombytes("RGB", (w, h), rng.randbytes(w * h * 3))
    elif isinstance(fill, tuple) and fill[0] == "noisebox":
        img = gradient()
        nw, nh = fill[1]
        img.paste(Image.frombytes("RGB", (nw, nh), rng.randbytes(nw * nh * 3)), ((w - nw) // 2, (h - nh) // 2))
    elif fill == "screen":
        # A plain "user interface": header bar and rows of grey lines.
        img = Image.new("RGB", (w, h), (245, 245, 247))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, w, h // 12], fill=c1)
        row = h // 16
        for i in range(2, 15):
            d.rectangle([w // 12, i * row, w - w // 12 - (i % 3) * (w // 6), i * row + row // 4], fill=(200, 202, 208))
    else:
        raise ValueError(fill)

    # Label for humans looking at thumbnails.
    d = ImageDraw.Draw(img)
    text = f"ADV {spec['code'].upper()}"
    size = max(16, min(w, h) // 12)
    left, top, right, bottom = d.textbbox((0, 0), text, font=seed.font(size))
    pad, margin = size // 3, size // 2
    d.rectangle([margin, margin, margin + (right - left) + 2 * pad, margin + (bottom - top) + 2 * pad], fill=(255, 255, 255))
    d.text((margin + pad - left, margin + pad - top), text, font=seed.font(size), fill=(0, 0, 0))
    return img


def encode_image(spec: dict) -> bytes:
    img = render_image(spec)
    exif = exif_bytes(spec)
    options: dict = {}
    if exif:
        options["exif"] = exif
    fmt = PIL_FORMAT[spec["ext"]]
    if fmt in ("JPEG", "WEBP"):
        options["quality"] = spec["quality"]
    buf = io.BytesIO()
    img.save(buf, fmt, **options)  # TIFF is written uncompressed on purpose (large file, few pixels)
    return buf.getvalue()


def encode_video(spec: dict) -> bytes:
    """Same approach as seed.make_video: the server container's ffmpeg (there is none on the host)."""
    v = spec["video"]
    w, h = spec["size"]
    filters = ""
    rate = ""
    if v["noisyKbps"]:
        # Noise at a fixed bitrate gives a file of a known, large size.
        k = v["noisyKbps"]
        filters = '-vf "noise=alls=60:allf=t+u" '
        rate = f"-b:v {k}k -minrate {k}k -maxrate {k}k -bufsize {2 * k}k "
    location = ""
    if spec["gps"]:
        # QuickTime location tag (ISO 6709). The server reads it as the video's GPS position.
        lat, lon = spec["gps"]
        location = f"-metadata location={lat:+.4f}{lon:+.4f}/ "
    script = (
        'set -e; d=$(mktemp -d); '
        f'ffmpeg -hide_banner -loglevel error -y -f lavfi -i "{v["source"]}=duration={v["seconds"]}:size={w}x{h}:rate=24" '
        f"{filters}-c:v libx264 -preset veryfast {rate}-pix_fmt yuv420p -movflags +faststart "
        f'-metadata creation_time={utc_instant(spec).strftime("%Y-%m-%dT%H:%M:%SZ")} {location}'
        f'-metadata title="{spec["code"]}" -metadata comment="skylab test-env extras" '
        '"$d/v.mp4"; cat "$d/v.mp4"; rm -rf "$d"'
    )
    out = subprocess.run(
        ["docker", "--context", DOCKER_CONTEXT, "exec", SERVER_CONTAINER, "sh", "-c", script],
        capture_output=True,
        timeout=600,
    )
    if out.returncode != 0 or len(out.stdout) < 1000:
        raise SystemExit(f"ffmpeg in {SERVER_CONTAINER} failed for {spec['name']}: {out.stderr.decode('utf-8', 'replace')[:400]}")
    return out.stdout


def recipe_fingerprint(spec: dict) -> str:
    """Everything that decides the file's bytes. Relative dates are not part of it: they are not in the bytes."""
    recipe = {
        k: spec[k]
        for k in ("name", "size", "fill", "quality", "video", "tz", "exifDate", "camera", "lens", "iso", "fNumber", "focal", "exposure", "orientation", "gps")
    }
    if spec["exifDate"] or spec["kind"] == "video":
        recipe["taken"] = spec["taken"].isoformat()
    return hashlib.sha1(json.dumps(recipe, sort_keys=True, default=list).encode()).hexdigest()


def build_files(specs: list[dict]) -> None:
    """Fills in bytes/checksum per spec. Files are cached so a rerun uploads byte-identical content."""
    index_path = EXTRAS_DIR / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    made = 0
    for spec in specs:
        path = EXTRAS_DIR / spec["owner"] / spec["name"]
        fingerprint = recipe_fingerprint(spec)
        if path.exists() and path.stat().st_size > 0 and index.get(f"{spec['owner']}/{spec['name']}") == fingerprint:
            data = path.read_bytes()
        else:
            data = encode_video(spec) if spec["kind"] == "video" else encode_image(spec)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            index[f"{spec['owner']}/{spec['name']}"] = fingerprint
            made += 1
        sha1 = hashlib.sha1(data).digest()
        spec["bytes"] = data
        spec["mime"] = MIME[spec["ext"]]
        spec["checksum"] = base64.b64encode(sha1).decode()
        spec["checksumSha1Hex"] = sha1.hex()
    EXTRAS_DIR.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=1, sort_keys=True))
    print(f"   {made} file(s) generated, {len(specs) - made} taken from {EXTRAS_DIR.relative_to(HERE)}")


def check_design(specs: list[dict]) -> None:
    """Refuses a catalogue that would disturb what the older tests assert on, or blur a size threshold."""
    problems: list[str] = []
    names = [(s["owner"], s["name"]) for s in specs]
    if len(set(names)) != len(names):
        problems.append("duplicate file names")
    checksums = [(s["owner"], s["checksum"]) for s in specs]
    if len(set(checksums)) != len(checksums):
        problems.append("two files of one owner have identical bytes")
    for s in specs:
        name = s["name"].lower()
        if not s["name"].startswith(PREFIX):
            problems.append(f"{s['name']}: does not start with {PREFIX}")
        problems += [f"{s['name']}: file name contains '{w}'" for w in GUARDS["fileNameWords"] if w in name]
        problems += [f"{s['name']}: description contains '{w}'" for w in GUARDS["descriptionWords"] if w in s["description"].lower()]
        if s["owner"] != "casey":
            if s["camera"] == GUARDS["noCamera"]:
                problems.append(f"{s['name']}: {GUARDS['noCamera']} is reserved for casey")
            if s["gps"] and haversine_km(s["gps"], seed.CITIES[GUARDS["noCity"]]) < 100:
                problems.append(f"{s['name']}: near {GUARDS['noCity']}, which is reserved for casey")
        if s["owner"] == "alex":
            if utc_instant(s).year == GUARDS["alexNoYear"] or s["taken"].year == GUARDS["alexNoYear"]:
                problems.append(f"{s['name']}: alex must not get assets taken in {GUARDS['alexNoYear']}")
            if s["favourite"]:
                problems.append(f"{s['name']}: alex must not get favourites")
        for low, high in AMBIGUOUS_SIZE_BANDS:
            if low <= len(s["bytes"]) <= high:
                problems.append(f"{s['name']}: {len(s['bytes'])} bytes is between {low} and {high}; change its recipe")
        if s["daysAgo"] is not None or s["yearsAgo"] is not None:
            if s["gps"] or s["kind"] == "video":
                problems.append(f"{s['name']}: relative dates are for photos without GPS only")
    if sum(s["owner"] == "alex" for s in specs) > GUARDS["alexMaxAssets"]:
        problems.append(f"alex has more than {GUARDS['alexMaxAssets']} extras")
    album_keys = {a["key"] for a in ALBUMS}
    for s in specs:
        problems += [f"{s['name']}: unknown album {k}" for k in s["albums"] if k not in album_keys]
    if problems:
        raise SystemExit("catalogue problems:\n  - " + "\n  - ".join(problems))


def print_plan(specs: list[dict]) -> None:
    print(f"   {'file':46s} {'pixels':>11s} {'bytes':>9s}  taken (local time)")
    for s in specs:
        w, h = s["size"]
        rel = f" [today-{s['daysAgo']}d]" if s["daysAgo"] is not None else (" [on this day]" if s["yearsAgo"] is not None else "")
        print(f"   {s['name']:46s} {w:>5d}x{h:<5d} {len(s['bytes']):>9d}  {s['taken'].isoformat(sep=' ')}{s['tz'] if s['tz'] != '+00:00' else ''}{rel}")


# --------------------------------------------------------------------------- #
# Server interaction
# --------------------------------------------------------------------------- #


def fetch_extras(apis: dict[str, Api], users: dict) -> dict[str, dict]:
    """Every `adv_` asset of the four users as its owner sees it (any visibility, trash included), by id."""
    state: dict[str, dict] = {}
    for key in EXTRA_OWNERS:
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
            "the server already holds adv_ assets that do not match this catalogue:\n"
            + "".join(f"  - other content: {n}\n" for n in sorted(changed))
            + "".join(f"  - not in the catalogue: {n}\n" for n in sorted(unknown))
            + "Nothing was uploaded. Start from a clean server: ./reset.sh, python3 seed.py, python3 seed_extras.py"
        )


def album_members(api: Api, album_id: str) -> set[str]:
    ids: set[str] = set()
    page = 1
    while page:
        resp = api.post("/search/metadata", {"albumIds": [album_id], "withDeleted": True, "size": 1000, "page": page})["assets"]
        ids.update(item["id"] for item in resp["items"])
        page = int(resp["nextPage"]) if resp.get("nextPage") else 0
    return ids


def owned_album(api: Api, user_id: str, name: str) -> dict | None:
    found = [
        album
        for album in api.get("/albums")
        if album["albumName"] == name and any(u["role"] == "owner" and u["user"]["id"] == user_id for u in album["albumUsers"])
    ]
    if len(found) > 1:
        raise SystemExit(f"more than one album called {name!r}; remove the extra one(s) by hand")
    return found[0] if found else None


def apply_state(apis: dict[str, Api], users: dict, specs: list[dict], state: dict[str, dict]) -> list[str]:
    """Brings the server to the catalogue's API-side state. Only writes what differs; returns what it wrote."""
    done: list[str] = []
    by_name = {(s["owner"], s["name"]): s for s in specs}

    prefs = apis["owner"].get("/users/me/preferences")
    if not prefs["ratings"]["enabled"]:
        apis["owner"].put("/users/me/preferences", {"ratings": {"enabled": True}})
        done.append("enabled ratings in owner's preferences")

    for s in specs:
        api, item = apis[s["owner"]], state[s["id"]]
        exif = item.get("exifInfo") or {}
        update: dict = {}
        if (exif.get("description") or "") != s["description"]:
            update["description"] = s["description"]
        if exif.get("rating") != s["rating"]:
            update["rating"] = s["rating"]
        if bool(item["isFavorite"]) != s["favourite"]:
            update["isFavorite"] = s["favourite"]
        if s["archive"] and item["visibility"] != "archive":
            update["visibility"] = "archive"
        if (s["daysAgo"] is not None or s["yearsAgo"] is not None) and item["localDateTime"][:19] != s["taken"].isoformat()[:19]:
            # The script ran on an earlier day: move the relative date to where it belongs today.
            update["dateTimeOriginal"] = s["taken"].strftime("%Y-%m-%dT%H:%M:%S.000+00:00")
        if update:
            api.put(f"/assets/{s['id']}", update)
            done.append(f"{s['name']}: set {', '.join(sorted(update))}")
        if s["liveMotion"]:
            motion = by_name[(s["owner"], s["liveMotion"])]
            if item.get("livePhotoVideoId") != motion["id"]:
                api.put(f"/assets/{s['id']}", {"livePhotoVideoId": motion["id"]})
                done.append(f"{s['name']}: linked to {motion['name']} as a Live Photo")
        if s["crop"] and not item["isEdited"]:
            api.put(f"/assets/{s['id']}/edits", {"edits": [{"action": "crop", "parameters": s["crop"]}]})
            done.append(f"{s['name']}: cropped")

    # Stacks: the first asset of a group is the primary one.
    groups: dict[tuple[str, str], list[dict]] = {}
    for s in specs:
        if s["stack"]:
            groups.setdefault((s["owner"], s["stack"]), []).append(s)
    for (owner, group), members in groups.items():
        stack_of = {a["id"]: st for st in apis[owner].get("/stacks") for a in st["assets"]}
        current = [stack_of.get(m["id"]) for m in members]
        if all(c is None for c in current):
            apis[owner].post("/stacks", {"assetIds": [m["id"] for m in members]})
            done.append(f"stack '{group}': created from {len(members)} assets of {owner}")
        elif any(c is None for c in current) or len({c["id"] for c in current}) != 1 or current[0]["primaryAssetId"] != members[0]["id"]:
            raise SystemExit(f"stack '{group}' of {owner} is only partly there; unstack its assets in the web UI and run again")

    # Albums. Owner may add a partner's asset to an own album.
    for album in ALBUMS:
        api = apis[album["owner"]]
        wanted = [s["id"] for s in specs if album["key"] in s["albums"]]
        existing = owned_album(api, users[album["owner"]]["id"], album["name"])
        if existing is None:
            existing = api.post("/albums", {"albumName": album["name"], "description": "skylab test-env extras"})
            done.append(f"album '{album['name']}': created for {album['owner']}")
        missing = [i for i in wanted if i not in album_members(api, existing["id"])]
        if missing:
            results = api.put(f"/albums/{existing['id']}/assets", {"ids": missing})
            failed = [r for r in results if not r.get("success")]
            if failed:
                raise SystemExit(f"album '{album['name']}': could not add {failed}")
            done.append(f"album '{album['name']}': added {len(missing)} asset(s)")
        members_now = {u["user"]["id"] for u in existing["albumUsers"]}
        for user_key, role in album["sharedWith"]:
            if users[user_key]["id"] not in members_now:
                api.put(f"/albums/{existing['id']}/users", {"albumUsers": [{"userId": users[user_key]["id"], "role": role}]})
                done.append(f"album '{album['name']}': shared with {user_key} ({role})")

    # Trash last: everything else about the asset is in place by now.
    for s in specs:
        if s["trash"] and not state[s["id"]]["isTrashed"]:
            apis[s["owner"]].call("DELETE", "/assets", {"ids": [s["id"]]})
            done.append(f"{s['name']}: moved to the trash")
    return done


def intended_record(spec: dict, cities: dict) -> dict:
    w, h = spec["size"]
    sideways = spec["orientation"] in (5, 6, 7, 8)
    shown = (h, w) if sideways else (w, h)
    if spec["crop"]:
        shown = (spec["crop"]["width"], spec["crop"]["height"])
    exposure = spec["exposure"]
    nearest = None
    if spec["gps"]:
        city = min(cities, key=lambda c: haversine_km(spec["gps"], cities[c]))
        nearest = {"city": city, "km": round(haversine_km(spec["gps"], cities[city]), 3)}
    return {
        "note": spec["note"],
        "edge": spec["edge"],
        "format": spec["ext"],
        "pixelWidth": w,
        "pixelHeight": h,
        "width": shown[0],
        "height": shown[1],
        "fileSizeInByte": len(spec["bytes"]),
        "durationSeconds": spec["video"]["seconds"] if spec["video"] else None,
        "exif": "n/a (video)" if spec["kind"] == "video" else ("none" if exif_bytes(spec) is None else "yes"),
        "make": spec["camera"][0] if spec["camera"] else None,
        "model": spec["camera"][1] if spec["camera"] else None,
        "lensModel": spec["lens"],
        "iso": spec["iso"],
        "fNumber": spec["fNumber"][0] / spec["fNumber"][1] if spec["fNumber"] else None,
        "focalLength": spec["focal"][0] / spec["focal"][1] if spec["focal"] else None,
        "exposureTime": (str(exposure[0]) if exposure[1] == 1 else f"{exposure[0]}/{exposure[1]}") if exposure else None,
        "exifOrientation": spec["orientation"],
        "latitude": spec["gps"][0] if spec["gps"] else None,
        "longitude": spec["gps"][1] if spec["gps"] else None,
        "gpsNote": spec["gpsNote"],
        "nearestSeedCity": nearest,
        "takenLocal": spec["taken"].strftime("%Y-%m-%dT%H:%M:%S"),
        "takenUtcOffset": spec["tz"],
        "takenAt": seed.iso(utc_instant(spec)),
        "dateSource": "exif" if spec["exifDate"] and spec["kind"] == "image" else ("video creation_time" if spec["kind"] == "video" else "upload fields"),
        "relativeDate": {"daysAgo": spec["daysAgo"]} if spec["daysAgo"] is not None else ({"onThisDayYearsAgo": spec["yearsAgo"]} if spec["yearsAgo"] is not None else None),
        "description": spec["description"],
        "rating": spec["rating"],
        "isFavorite": spec["favourite"],
        "visibility": "archive" if spec["archive"] else ("hidden" if spec["hiddenMotion"] else "timeline"),
        "isTrashed": spec["trash"],
        "stack": spec["stack"],
        "albums": spec["albums"],
        "livePhotoMotion": spec["liveMotion"],
        "isEdited": bool(spec["crop"]),
    }


def server_record(item: dict, stack_of: dict[str, dict]) -> dict:
    exif = item.get("exifInfo") or {}
    stack = stack_of.get(item["id"])
    return {
        "type": item["type"],
        "originalMimeType": item.get("originalMimeType"),
        "width": item["width"],
        "height": item["height"],
        "duration": item["duration"],
        "fileCreatedAt": item["fileCreatedAt"],
        "localDateTime": item["localDateTime"],
        "createdAt": item["createdAt"],
        "visibility": item["visibility"],
        "isTrashed": item["isTrashed"],
        "isFavorite": item["isFavorite"],
        "isEdited": item["isEdited"],
        "livePhotoVideoId": item.get("livePhotoVideoId"),
        "stackId": stack["id"] if stack else None,
        "stackPrimaryAssetId": stack["primaryAssetId"] if stack else None,
        **{
            k: exif.get(k)
            for k in (
                "fileSizeInByte", "exifImageWidth", "exifImageHeight", "orientation", "timeZone", "make", "model", "lensModel",
                "iso", "fNumber", "focalLength", "exposureTime", "latitude", "longitude", "city", "state", "country",
                "description", "rating",
            )  # fmt: skip
        },
    }


def differences(intended: dict, server: dict) -> list[str]:
    """Where the server stored something else than the catalogue asked for (reported, not fatal)."""
    out = []
    pairs = [
        ("width", "width"), ("height", "height"), ("fileSizeInByte", "fileSizeInByte"), ("make", "make"), ("model", "model"),
        ("lensModel", "lensModel"), ("iso", "iso"), ("fNumber", "fNumber"), ("focalLength", "focalLength"),
        ("exposureTime", "exposureTime"), ("rating", "rating"), ("isFavorite", "isFavorite"), ("visibility", "visibility"),
        ("isTrashed", "isTrashed"), ("isEdited", "isEdited"), ("takenAt", "fileCreatedAt"),
    ]  # fmt: skip
    for want_key, got_key in pairs:
        want, got = intended[want_key], server[got_key]
        if want_key == "takenAt":
            want, got = want[:19], (got or "")[:19]
        if want != got:
            out.append(f"{want_key}: wanted {want!r}, server has {got!r}")
    if (server["description"] or "") != intended["description"]:
        out.append(f"description: wanted {intended['description']!r}, server has {server['description']!r}")
    if intended["durationSeconds"] is not None and server["duration"] != intended["durationSeconds"] * 1000:
        out.append(f"duration: wanted {intended['durationSeconds']} s, server has {server['duration']} ms")
    if intended["latitude"] is not None:
        if server["latitude"] is None or haversine_km((intended["latitude"], intended["longitude"]), (server["latitude"], server["longitude"])) > 0.05:
            out.append(f"position: wanted {intended['latitude']}, {intended['longitude']}, server has {server['latitude']}, {server['longitude']}")
        elif not server["city"]:
            out.append("position stored but not resolved to a city")
    elif server["latitude"] is not None:
        out.append("server has a position although none was written")
    return out


def check_guards_on_server(records: list[dict]) -> list[str]:
    """The same promises as check_design, checked against what the server actually stored."""
    problems = []
    for r in records:
        s = r["server"]
        if r["owner"] != "casey" and s["city"] == GUARDS["noCity"]:
            problems.append(f"{r['originalFileName']}: resolved to {GUARDS['noCity']}")
        if r["owner"] != "casey" and (s["make"], s["model"]) == GUARDS["noCamera"]:
            problems.append(f"{r['originalFileName']}: stored as {GUARDS['noCamera']}")
        if r["owner"] == "alex" and (s["fileCreatedAt"] or "").startswith(str(GUARDS["alexNoYear"])):
            problems.append(f"{r['originalFileName']}: taken in {GUARDS['alexNoYear']}")
        if r["owner"] == "alex" and s["isFavorite"]:
            problems.append(f"{r['originalFileName']}: is a favourite of alex")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="generate the files and print the plan; upload and change nothing (videos are still rendered in the server container)")
    parser.add_argument("--skip-wait", action="store_true", help="do not wait for background jobs (the manifest may then miss server-side facts)")
    parser.add_argument("--today", type=dt.date.fromisoformat, default=dt.date.today(), help="reference day for the relative dates (default: today on this host)")
    parser.add_argument("--drain-timeout", type=float, default=30, help="minutes to wait for all jobs after uploading")
    args = parser.parse_args()

    base = base_url()
    manifest = load_manifest()
    users = manifest["users"]
    apis = {key: Api(base, api_key=users[key]["apiKey"]) for key in EXTRA_OWNERS}
    admin = apis["owner"]

    print(f">> extras for {base} (reference day for relative dates: {args.today.isoformat()})")
    specs = catalogue(args.today)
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
    for key in EXTRA_OWNERS:
        try:
            me = apis[key].get("/users/me")
        except ApiError as e:
            raise SystemExit(f"the manifest's API key for {key} does not work ({e}); run seed.py first") from None
        if me["id"] != users[key]["id"]:
            raise SystemExit(f"the manifest's API key for {key} belongs to another user; run seed.py first")

    refuse_changed_files(specs, fetch_extras(apis, users), users)

    seed.wait_for_geodata(admin)
    for s in specs:
        s["originalFileName"] = s["name"]
        s["takenAt"] = seed.iso(utc_instant(s))
        s["isFavorite"] = False  # favourites are set afterwards, through the API
    seed.upload_all(base, users, specs)
    created = [s for s in specs if s["uploadStatus"] == "created"]
    print(f"   {len(created)} new, {len(specs) - len(created)} already on the server")

    if created and not args.skip_wait:
        # Like seed.py: API-side metadata goes in only after the first extraction, so it cannot be raced.
        seed.wait_for_queues(admin, "metadata extraction", ["metadataExtraction", "sidecar"], 30)

    state = fetch_extras(apis, users)
    missing = [s["name"] for s in specs if s["id"] not in state]
    if missing:
        raise SystemExit(f"uploaded but not found again on the server: {missing}")
    print(">> descriptions, ratings, favourites, albums, stack, Live Photo, edit, archive, trash")
    changes = apply_state(apis, users, specs, state)
    for line in changes:
        print(f"   {line}")
    if not changes:
        print("   nothing to do")

    drained = False
    if not args.skip_wait:
        drained = seed.wait_for_queues(admin, "all background jobs", None, args.drain_timeout)

    # Read everything back for the manifest.
    state = fetch_extras(apis, users)
    stack_of = {a["id"]: st for key in EXTRA_OWNERS for st in apis[key].get("/stacks") for a in st["assets"]}
    cities = seed.CITIES
    records = []
    notes: list[str] = []
    for s in specs:
        intended = intended_record(s, cities)
        server = server_record(state[s["id"]], stack_of)
        diff = differences(intended, server)
        notes += [f"{s['name']}: {d}" for d in diff]
        records.append(
            {
                "id": s["id"],
                "owner": s["owner"],
                "ownerId": users[s["owner"]]["id"],
                "originalFileName": s["name"],
                "code": s["code"],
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

    id_of = {(s["owner"], s["name"]): s["id"] for s in specs}
    albums_out = []
    for album in ALBUMS:
        api = apis[album["owner"]]
        on_server = owned_album(api, users[album["owner"]]["id"], album["name"])
        albums_out.append(
            {
                "key": album["key"],
                "name": album["name"],
                "id": on_server["id"] if on_server else None,
                "owner": album["owner"],
                "sharedWith": [{"user": k, "role": role} for k, role in album["sharedWith"]],
                "visibleToOwner": album["owner"] == "owner" or any(k == "owner" for k, _ in album["sharedWith"]),
                "assetIds": sorted(s["id"] for s in specs if album["key"] in s["albums"]),
                "assetNames": sorted(s["name"] for s in specs if album["key"] in s["albums"]),
            }
        )
    stacks_out = []
    for owner, group in sorted({(s["owner"], s["stack"]) for s in specs if s["stack"]}):
        members = [s for s in specs if s["owner"] == owner and s["stack"] == group]
        stack = stack_of.get(members[0]["id"])
        stacks_out.append(
            {
                "key": group,
                "owner": owner,
                "id": stack["id"] if stack else None,
                "primaryAssetId": stack["primaryAssetId"] if stack else None,
                "assetIds": [m["id"] for m in members],
                "assetNames": [m["name"] for m in members],
            }
        )
    tokyo = cities["Tokyo"]
    relative = [r for r in records if r["intended"]["relativeDate"]]
    counts: dict[str, int] = {}
    for r in records:
        counts[r["owner"]] = counts.get(r["owner"], 0) + 1

    manifest = load_manifest()  # re-read: nothing but `extras` is replaced
    manifest["extras"] = {
        "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "seed_extras.py",
        "fileNamePrefix": PREFIX,
        "ownerTags": TAGS,
        "counts": counts,
        "jobsDrained": drained,
        "referenceDay": args.today.isoformat(),
        "relativeDates": {r["originalFileName"]: {**r["intended"]["relativeDate"], "localDateTime": r["server"]["localDateTime"]} for r in relative},
        "ratingsEnabledFor": ["owner"],
        "cameras": [{"make": m, "model": n} for m, n in (APPLE, SONY, CANON_R5, CANON_R6, FUJI)],
        "lenses": [LENS_ZOOM, LENS_PRIME],
        "descriptionWord": WORD,
        "otherDescriptionWords": OTHER_WORDS,
        "radius": {
            "city": "Tokyo",
            "latitude": tokyo[0],
            "longitude": tokyo[1],
            "note": "extras at 0, 1.5 and 3 km (inside 5 km) and at 12 km (outside); see each asset's intended.gpsNote",
        },
        "albums": albums_out,
        "stacks": stacks_out,
        "livePhotos": [
            {"owner": s["owner"], "stillId": s["id"], "stillName": s["name"], "motionId": id_of[(s["owner"], s["liveMotion"])], "motionName": s["liveMotion"]}
            for s in specs
            if s["liveMotion"]
        ],
        "guards": {**GUARDS, "noCamera": list(GUARDS["noCamera"])},
        "serverDiffersFromIntended": notes,
        "assets": records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1))

    print(f"\n>> wrote `extras` to {MANIFEST_PATH}")
    print("   extras per owner: " + ", ".join(f"{k}={counts.get(k, 0)}" for k in EXTRA_OWNERS))
    print(f"   uploaded now: {len(created)}; changes made through the API: {len(changes)}")
    if not args.skip_wait:
        print(f"   jobs drained: {drained}")
        failed = {name: s["failed"] for name, s in seed.queue_snapshot(admin).items() if s["failed"]}
        print(f"   queues with failed jobs: {json.dumps(failed)}")
    if notes:
        print("   the server stored something else than asked for:")
        for line in notes:
            print(f"     - {line}")
    else:
        print("   the server stored everything as asked")
    if guard_problems:
        raise SystemExit("!! the extras disturb what the older tests assert on:\n  - " + "\n  - ".join(guard_problems))
    if not created and not changes:
        print("   nothing new: the server already had every extra in its final state")
    print("\nNext: python3 verify.py && python3 expectations.py")


if __name__ == "__main__":
    main()
