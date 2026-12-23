#!/usr/bin/env python3
"""Seed the disposable Immich test server with synthetic users, partner
shares and assets, then write .state/manifest.json.

Usage:  python3 seed.py [--skip-wait] [--no-videos] [--drain-timeout MIN]

Re-runnable: on a fresh server (after ./reset.sh) it creates everything; on an
already seeded server it reuses users/partners and uploads come back as
`duplicate`, so the manifest is simply rebuilt.

Needs Pillow + piexif. When they are missing it creates .venv next to this file
and re-executes itself inside it.
"""

from __future__ import annotations

import argparse
import base64
import colorsys
import datetime as dt
import hashlib
import io
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def ensure_venv() -> None:
    try:
        import piexif  # noqa: F401
        import PIL  # noqa: F401

        return
    except ImportError:
        pass
    venv_python = HERE / ".venv" / "bin" / "python"
    # (.venv/bin/python is a symlink to the system interpreter, so compare prefixes, not binaries.)
    if pathlib.Path(sys.prefix).resolve() == (HERE / ".venv").resolve() or os.environ.get("SKYLAB_SEED_REEXEC"):
        raise SystemExit("Pillow/piexif are missing inside .venv; run: .venv/bin/pip install -r requirements.txt")
    if not venv_python.exists():
        print(">> creating .venv (Pillow, piexif)")
        subprocess.check_call([sys.executable, "-m", "venv", str(HERE / ".venv")])
    subprocess.check_call([str(venv_python), "-m", "pip", "install", "-q", "-r", str(HERE / "requirements.txt")])
    os.environ["SKYLAB_SEED_REEXEC"] = "1"
    os.execv(str(venv_python), [str(venv_python), str(HERE / "seed.py"), *sys.argv[1:]])


ensure_venv()

import piexif  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from common import (  # noqa: E402
    CLIP_MODEL,
    COMPOSE_PROJECT,
    DOCKER_CONTEXT,
    EXPECTED_VERSION,
    GENERATED_DIR,
    MANIFEST_PATH,
    NEVER_VISIBLE_TO_OWNER,
    PASSWORD,
    SERVER_CONTAINER,
    STATE_DIR,
    USERS,
    VISIBLE_TO_OWNER,
    Api,
    ApiError,
    base_url,
    email_for,
    login,
)

# --------------------------------------------------------------------------- #
# Data design
# --------------------------------------------------------------------------- #

# Owners of the full themed set (12 images + 2 videos each).
THEMED_OWNERS = ["owner", "alex", "blake", "casey", "evan", "frankie"]
# Uploaders of the byte-identical files.
IDENTICAL_OWNERS = ["owner", "alex", "blake"]
# (owner key, count, year). Owner's are all in 2024; partners are older so a
# newest-first `bulk` search puts them after 1,000 owner assets (page 2).
BULK = [("owner", 1200, 2024), ("alex", 5, 2019), ("blake", 5, 2018)]

COLOURS = {
    "red": (220, 30, 30),
    "blue": (30, 80, 220),
    "yellow": (250, 210, 20),
    "green": (30, 160, 60),
    "purple": (130, 50, 180),
    "orange": (245, 130, 20),
    "pink": (250, 110, 170),
    "white": (250, 250, 250),
    "black": (20, 20, 20),
    "teal": (0, 150, 150),
}

# scene, colour, shape, background RGB, OCR caption (owner key is appended), description terms
THEMES = [
    ("beach", "red", "circle", (255, 255, 255), "INVOICE 4471", "holiday picnic"),
    ("beach", "blue", "square", (255, 244, 170), "RECEIPT 2093", "holiday picnic"),
    ("beach", "yellow", "star", (20, 30, 90), "TICKET 8810", "summer sunset"),
    ("mountain", "green", "triangle", (255, 255, 255), "INVOICE 5562", "hiking trip"),
    ("mountain", "red", "circle", (200, 225, 255), "PASSPORT 7781", "hiking trip"),
    ("city", "purple", "hexagon", (255, 255, 255), "RECEIPT 3345", "city break"),
    ("city", "orange", "diamond", (25, 25, 25), "MENU 1207", "birthday dinner"),
    ("forest", "green", "square", (245, 235, 215), "TICKET 6650", "family picnic"),
    ("forest", "blue", "circle", (255, 255, 255), "LABEL 9034", "autumn walk"),
    ("garden", "pink", "heart", (255, 255, 255), "INVOICE 2218", "birthday party"),
    ("garden", "white", "cross", (200, 30, 30), "NOTICE 4402", "spring flowers"),
    ("desert", "black", "arrow", (250, 215, 140), "BOARDING 7193", "road trip"),
]
FAVOURITE_THEMES = {1, 7}  # 1-based theme numbers marked as favourite for every owner

# 3 cameras reused across all owners.
CAMERAS = [("Canon", "EOS R5"), ("Apple", "iPhone 15 Pro"), ("SONY", "ILCE-7M4")]

# Coordinates are the GeoNames city points so reverse geocoding resolves cleanly.
CITIES = {
    "London": (51.50853, -0.12574),
    "Paris": (48.85341, 2.3488),
    "New York": (40.71427, -74.00597),
    "Tokyo": (35.6895, 139.69171),
}
CITY_CYCLE = ["London", "Paris", "New York", "Tokyo", None, None]

IDENTICAL = [
    # name, colour, shape, background, caption, taken, camera idx, city
    ("shared-duplicate-01.jpg", "teal", "circle", (255, 255, 255), "SHARED DUPLICATE 01", "2021-05-01T09:00:00", 0, "London"),
    ("shared-duplicate-02.jpg", "teal", "square", (255, 255, 255), "SHARED DUPLICATE 02", "2021-05-02T09:00:00", 1, "Paris"),
    ("shared-duplicate-03.jpg", "teal", "triangle", (255, 255, 255), "SHARED DUPLICATE 03", "2021-05-03T09:00:00", 2, None),
]

# name stem, lavfi source, description terms, 1-based index
VIDEOS = [
    ("beach-clip", "testsrc", "holiday picnic video", 1),
    ("city-clip", "smptebars", "city break video", 2),
]
VIDEO_BAR_COLOURS = {
    "owner": "red",
    "alex": "blue",
    "blake": "green",
    "casey": "yellow",
    "evan": "purple",
    "frankie": "orange",
}


def iso(d: dt.datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def themed_taken_at(theme_idx: int, owner_idx: int) -> dt.datetime:
    """Dates spread over 2016-2023, interleaved (overlapping) across owners."""
    year = 2016 + (theme_idx * 3 + owner_idx * 5) % 8
    month = 1 + (theme_idx * 5 + owner_idx) % 12
    day = 1 + (theme_idx * 3 + owner_idx * 7) % 28
    return dt.datetime(year, month, day, 8 + theme_idx, owner_idx * 7, theme_idx)


# --------------------------------------------------------------------------- #
# Image generation
# --------------------------------------------------------------------------- #

_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
_font_cache: dict[int, ImageFont.ImageFont] = {}


def font(size: int):
    if size not in _font_cache:
        for path in _FONT_CANDIDATES:
            if os.path.exists(path):
                _font_cache[size] = ImageFont.truetype(path, size)
                break
        else:
            _font_cache[size] = ImageFont.load_default(size=size)
    return _font_cache[size]


def draw_shape(d: ImageDraw.ImageDraw, shape: str, cx: float, cy: float, r: float, fill) -> None:
    def poly(points):
        d.polygon([(cx + x * r, cy + y * r) for x, y in points], fill=fill)

    def regular(n, rot=-90.0):
        return [(math.cos(math.radians(rot + i * 360 / n)), math.sin(math.radians(rot + i * 360 / n))) for i in range(n)]

    if shape == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
    elif shape == "square":
        d.rectangle([cx - r * 0.9, cy - r * 0.9, cx + r * 0.9, cy + r * 0.9], fill=fill)
    elif shape == "triangle":
        poly([(0, -1), (1, 0.85), (-1, 0.85)])
    elif shape == "hexagon":
        poly(regular(6, 0))
    elif shape == "diamond":
        poly([(0, -1), (0.72, 0), (0, 1), (-0.72, 0)])
    elif shape == "star":
        pts = []
        for i in range(10):
            radius = 1.0 if i % 2 == 0 else 0.42
            a = math.radians(-90 + i * 36)
            pts.append((radius * math.cos(a), radius * math.sin(a)))
        poly(pts)
    elif shape == "heart":
        pts = []
        for i in range(120):
            t = 2 * math.pi * i / 120
            x = 16 * math.sin(t) ** 3
            y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
            pts.append((x / 17, -(y + 2) / 17))
        poly(pts)
    elif shape == "cross":
        d.rectangle([cx - r * 0.3, cy - r, cx + r * 0.3, cy + r], fill=fill)
        d.rectangle([cx - r, cy - r * 0.3, cx + r, cy + r * 0.3], fill=fill)
    elif shape == "arrow":
        poly([(-1, -0.3), (0.2, -0.3), (0.2, -0.75), (1, 0), (0.2, 0.75), (0.2, 0.3), (-1, 0.3)])
    else:
        raise ValueError(shape)


def exif_bytes(taken: dt.datetime, camera: tuple[str, str] | None, city: str | None) -> bytes:
    stamp = taken.strftime("%Y:%m:%d %H:%M:%S").encode()
    zeroth = {piexif.ImageIFD.Software: b"skylab-test-env seed.py", piexif.ImageIFD.DateTime: stamp}
    if camera:
        zeroth[piexif.ImageIFD.Make] = camera[0].encode()
        zeroth[piexif.ImageIFD.Model] = camera[1].encode()
    exif = {
        piexif.ExifIFD.DateTimeOriginal: stamp,
        piexif.ExifIFD.DateTimeDigitized: stamp,
        # Explicit UTC offset: stops the server deriving a zone from the GPS position.
        piexif.ExifIFD.OffsetTimeOriginal: b"+00:00",
        piexif.ExifIFD.OffsetTimeDigitized: b"+00:00",
        piexif.ExifIFD.OffsetTime: b"+00:00",
    }
    gps = {}
    if city:
        lat, lon = CITIES[city]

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


def render_scene(scene: str, colour: str, shape: str, background, caption: str) -> Image.Image:
    size = 1024
    img = Image.new("RGB", (size, size), background)
    d = ImageDraw.Draw(img)
    luminance = 0.299 * background[0] + 0.587 * background[1] + 0.114 * background[2]
    header_fill = (20, 20, 20) if luminance > 140 else (245, 245, 245)
    d.text((size / 2, 70), scene.upper(), font=font(64), fill=header_fill, anchor="mm")
    draw_shape(d, shape, size / 2, 490, 320, COLOURS[colour])
    # High-contrast caption strip so OCR has an easy job.
    d.rectangle([0, 880, size, size], fill=(255, 255, 255))
    d.line([0, 880, size, 880], fill=(0, 0, 0), width=4)
    d.text((size / 2, 952), caption, font=font(72), fill=(0, 0, 0), anchor="mm")
    return img


def jpeg(img: Image.Image, exif: bytes, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, exif=exif)
    return buf.getvalue()


def render_bulk(key: str, n: int) -> Image.Image:
    """64x64, an 8x8 grid of seeded random colours around a per-image hue: every file is unique."""
    rng = random.Random(f"bulk-{key}-{n}")
    hue = rng.random()
    img = Image.new("RGB", (64, 64))
    d = ImageDraw.Draw(img)
    for gy in range(8):
        for gx in range(8):
            r, g, b = colorsys.hsv_to_rgb((hue + rng.uniform(-0.06, 0.06)) % 1, rng.uniform(0.35, 1), rng.uniform(0.45, 1))
            d.rectangle([gx * 8, gy * 8, gx * 8 + 7, gy * 8 + 7], fill=(int(r * 255), int(g * 255), int(b * 255)))
    return img


def make_video(key: str, stem: str, source: str, n: int, taken: dt.datetime) -> bytes:
    """Render a 3 s test clip with the server container's ffmpeg (none on the host). Cached on disk."""
    name = f"{stem}-{key}-{n:02d}.mp4"
    cached = GENERATED_DIR / key / name
    if cached.exists() and cached.stat().st_size > 0:
        return cached.read_bytes()
    bar = VIDEO_BAR_COLOURS.get(key, "white")
    script = (
        'set -e; d=$(mktemp -d); '
        f'ffmpeg -hide_banner -loglevel error -y -f lavfi -i "{source}=duration=3:size=640x360:rate=24" '
        f'-vf "drawbox=x=0:y=0:w=iw:h=70:color={bar}:t=fill" '
        "-c:v libx264 -preset veryfast -pix_fmt yuv420p -movflags +faststart "
        f'-metadata creation_time={taken.strftime("%Y-%m-%dT%H:%M:%SZ")} '
        f'-metadata title="{stem} {key} {n:02d}" -metadata comment="skylab test clip owner={key}" '
        '"$d/v.mp4"; cat "$d/v.mp4"; rm -rf "$d"'
    )
    out = subprocess.run(
        ["docker", "--context", DOCKER_CONTEXT, "exec", SERVER_CONTAINER, "sh", "-c", script],
        capture_output=True,
        timeout=180,
    )
    if out.returncode != 0 or len(out.stdout) < 1000:
        raise RuntimeError(f"ffmpeg in {SERVER_CONTAINER} failed: {out.stderr.decode('utf-8', 'replace')[:400]}")
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(out.stdout)
    return out.stdout


def build_assets(with_videos: bool) -> tuple[list[dict], dict]:
    """Returns (asset specs incl. bytes, video status)."""
    specs: list[dict] = []

    def add(owner, name, data, mime, set_name, theme, taken, city, camera, description, favourite, kind="IMAGE"):
        path = GENERATED_DIR / owner / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "IMAGE":
            path.write_bytes(data)
        sha1 = hashlib.sha1(data).digest()
        specs.append(
            {
                "owner": owner,
                "originalFileName": name,
                "bytes": data,
                "mime": mime,
                "checksum": base64.b64encode(sha1).decode(),
                "checksumSha1Hex": sha1.hex(),
                "set": set_name,
                "theme": theme,
                "takenAt": iso(taken),
                "city": city,
                "make": camera[0] if camera else None,
                "model": camera[1] if camera else None,
                "description": description,
                "type": kind,
                "isFavorite": favourite,
            }
        )

    def themed(owner: str, owner_idx: int, set_name: str, count: int):
        for ti, (scene, colour, shape, bg, caption, terms) in enumerate(THEMES[:count]):
            taken = themed_taken_at(ti, owner_idx)
            camera = CAMERAS[(ti + owner_idx) % len(CAMERAS)]
            city = CITY_CYCLE[(ti + owner_idx) % len(CITY_CYCLE)]
            img = render_scene(scene, colour, shape, bg, f"{caption} {owner.upper()}")
            add(
                owner,
                f"{scene}-{colour}-{shape}-{owner}-{ti + 1:02d}.jpg",
                jpeg(img, exif_bytes(taken, camera, city)),
                "image/jpeg",
                set_name,
                f"{scene}-{colour}-{shape}",
                taken,
                city,
                camera,
                f"{terms} owner={owner}",
                (ti + 1) in FAVOURITE_THEMES,
            )

    print(">> generating themed images")
    for oi, owner in enumerate(THEMED_OWNERS):
        themed(owner, oi, "themed", len(THEMES))
    # Dana (no partners in either direction) gets a handful of her own.
    themed("dana", len(THEMED_OWNERS), "solo", 4)

    print(">> generating identical-bytes images")
    for name, colour, shape, bg, caption, taken_s, cam_idx, city in IDENTICAL:
        taken = dt.datetime.fromisoformat(taken_s)
        data = jpeg(render_scene("shared", colour, shape, bg, caption), exif_bytes(taken, CAMERAS[cam_idx], city))
        for owner in IDENTICAL_OWNERS:
            add(owner, name, data, "image/jpeg", "identical", f"shared-{colour}-{shape}", taken, city, CAMERAS[cam_idx],
                f"shared duplicate owner={owner}", False)

    print(">> generating bulk pagination images")
    for owner, count, year in BULK:
        width = 4 if count > 99 else 2
        for n in range(1, count + 1):
            if count > 99:
                taken = dt.datetime(year, 1, 1) + dt.timedelta(hours=7 * n)  # 1200 * 7h = 350 days, all in `year`
            else:
                taken = dt.datetime(year, 3, n, 12, 0, 0)
            add(owner, f"bulk-{owner}-{n:0{width}d}.jpg", jpeg(render_bulk(owner, n), exif_bytes(taken, None, None), 85),
                "image/jpeg", "bulk", None, taken, None, None, f"bulk filler owner={owner}", False)

    video_status = {"requested": with_videos, "generated": 0, "error": None}
    if with_videos:
        print(f">> generating test videos with ffmpeg inside {SERVER_CONTAINER}")
        try:
            for oi, owner in enumerate(THEMED_OWNERS):
                for stem, source, terms, n in VIDEOS:
                    taken = dt.datetime(2020 + (oi + n) % 4, 2 + oi, 10 + n, 15, 30, 0)
                    data = make_video(owner, stem, source, n, taken)
                    add(owner, f"{stem}-{owner}-{n:02d}.mp4", data, "video/mp4", "video", stem, taken, None, None,
                        f"{terms} owner={owner}", False, kind="VIDEO")
                    video_status["generated"] += 1
        except Exception as e:  # docker/ffmpeg unavailable: carry on without videos
            video_status["error"] = str(e)
            specs[:] = [s for s in specs if s["type"] != "VIDEO"]
            video_status["generated"] = 0
            print(f"!! skipping videos: {e}")
    return specs, video_status


# --------------------------------------------------------------------------- #
# Server interaction
# --------------------------------------------------------------------------- #


def setup_users(base: str, previous: dict | None) -> dict:
    anon = Api(base)
    version = anon.get("/server/version")
    found = (version["major"], version["minor"], version["patch"])
    if found != EXPECTED_VERSION:
        raise SystemExit(f"server reports v{'.'.join(map(str, found))}, expected v{'.'.join(map(str, EXPECTED_VERSION))}")
    config = anon.get("/server/config")

    if not config["isInitialized"]:
        print(">> fresh server: admin sign-up as owner")
        anon.post("/auth/admin-sign-up", {"email": email_for("owner"), "name": dict(USERS)["owner"], "password": PASSWORD})
    try:
        owner_login = login(base, "owner")
    except ApiError as e:
        raise SystemExit(
            f"cannot log in as {email_for('owner')} ({e}). This server was not created by this tooling; refusing to touch it."
        ) from None
    admin = Api(base, token=owner_login["accessToken"])

    # Before anything is uploaded, so that every asset is embedded once, with this model.
    system = admin.get("/admin/config")
    if system["machineLearning"]["clip"]["modelName"] != CLIP_MODEL:
        print(f">> CLIP model: {system['machineLearning']['clip']['modelName']} -> {CLIP_MODEL}")
        system["machineLearning"]["clip"]["modelName"] = CLIP_MODEL
        admin.put("/admin/config", system)

    existing = {u["email"]: u for u in admin.get("/admin/users")}
    users: dict[str, dict] = {}
    for key, name in USERS:
        email = email_for(key)
        if email not in existing:
            created = admin.post(
                "/admin/users",
                {"email": email, "name": name, "password": PASSWORD, "shouldChangePassword": False, "notify": False},
            )
            existing[email] = created
            print(f"   created user {key} <{email}>")
        session = owner_login if key == "owner" else login(base, key)
        token = session["accessToken"]

        api_key = None
        old = (previous or {}).get("users", {}).get(key, {})
        if old.get("apiKey") and old.get("id") == existing[email]["id"]:
            try:
                if Api(base, api_key=old["apiKey"]).get("/users/me")["id"] == old["id"]:
                    api_key = old["apiKey"]
            except ApiError:
                pass
        if not api_key:
            api_key = Api(base, token=token).post("/api-keys", {"name": "skylab-seed", "permissions": ["all"]})["secret"]

        users[key] = {
            "key": key,
            "id": existing[email]["id"],
            "name": name,
            "email": email,
            "password": PASSWORD,
            "isAdmin": bool(existing[email].get("isAdmin")),
            "apiKey": api_key,
            "accessToken": token,
        }
        # Skip the web onboarding wizard for every account (cosmetic, non-fatal).
        try:
            Api(base, api_key=api_key).put("/users/me/onboarding", {"isOnboarded": True})
        except ApiError as e:
            print(f"   (user onboarding flag not set for {key}: {e})")
    try:
        Api(base, api_key=users["owner"]["apiKey"]).post("/system-metadata/admin-onboarding", {"isOnboarded": True})
    except ApiError as e:
        print(f"   (admin onboarding flag not set: {e})")
    return users


def setup_partners(base: str, users: dict) -> list[dict]:
    """sharer -> recipient. inTimeline is set by the *recipient* via PUT /partners/{sharerId}."""
    shares = [
        ("alex", "owner", True),
        ("blake", "owner", True),
        ("casey", "owner", False),  # shared, but owner leaves "show in timeline" off
        ("owner", "frankie", False),  # outgoing only; frankie neither shares back nor enables timeline
    ]
    api = {k: Api(base, api_key=u["apiKey"]) for k, u in users.items()}
    for sharer, recipient, in_timeline in shares:
        already = {p["id"] for p in api[sharer].get("/partners", direction="shared-by")}
        if users[recipient]["id"] not in already:
            api[sharer].post("/partners", {"sharedWithId": users[recipient]["id"]})
            print(f"   {sharer} now shares with {recipient}")
        if in_timeline:
            api[recipient].put(f"/partners/{users[sharer]['id']}", {"inTimeline": True})
            print(f"   {recipient} set inTimeline=true for {sharer}")

    result = []
    for sharer, recipient, _ in shares:
        seen = {p["id"]: p for p in api[recipient].get("/partners", direction="shared-with")}
        partner = seen.get(users[sharer]["id"])
        if partner is None:
            raise SystemExit(f"partner share {sharer} -> {recipient} is missing after setup")
        result.append({"sharedBy": sharer, "sharedWith": recipient, "inTimeline": bool(partner.get("inTimeline"))})
    return result


def upload_all(base: str, users: dict, specs: list[dict]) -> None:
    apis = {k: Api(base, api_key=u["apiKey"]) for k, u in users.items()}
    total = len(specs)
    done = [0]

    # What the server already has is not sent again. Immich v4 answers an upload whose checksum
    # it knows before it has read the file and closes the connection; a client that is still
    # writing a large file then sees a broken pipe instead of the answer "duplicate".
    for owner in sorted({spec["owner"] for spec in specs}):
        mine = [spec for spec in specs if spec["owner"] == owner]
        for start in range(0, len(mine), 500):
            part = mine[start : start + 500]
            answer = apis[owner].post(
                "/assets/bulk-upload-check",
                {"assets": [{"id": str(n), "checksum": spec["checksumSha1Hex"]} for n, spec in enumerate(part)]},
            )
            for result in answer["results"]:
                if result.get("action") == "reject" and result.get("reason") == "duplicate" and result.get("assetId"):
                    spec = part[int(result["id"])]
                    spec["id"] = result["assetId"]
                    spec["uploadStatus"] = "duplicate"
    known = sum(1 for spec in specs if spec.get("uploadStatus") == "duplicate")
    if known:
        print(f"   {known} of {total} are on the server already")
        done[0] = known

    def one(spec: dict):
        if spec.get("uploadStatus") == "duplicate":
            return
        fields = {
            "fileCreatedAt": spec["takenAt"],
            "fileModifiedAt": spec["takenAt"],
            "filename": spec["originalFileName"],
            "isFavorite": "true" if spec["isFavorite"] else "false",
        }
        last = None
        for attempt in range(4):
            try:
                _, body = apis[spec["owner"]].upload_asset(
                    spec["originalFileName"], spec["bytes"], spec["mime"], fields, spec["checksumSha1Hex"]
                )
                spec["id"] = body["id"]
                spec["uploadStatus"] = body["status"]
                break
            except Exception as e:  # transient hiccup under load: retry
                last = e
                time.sleep(1 + attempt * 2)
        else:
            raise RuntimeError(f"upload of {spec['originalFileName']} failed: {last}")
        done[0] += 1
        if done[0] % 200 == 0 or done[0] == total:
            print(f"   uploaded {done[0]}/{total}")

    print(f">> uploading {total} assets")
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(one, specs))
    for spec in specs:
        spec["ownerId"] = users[spec["owner"]]["id"]


def wait_for_geodata(admin: Api, timeout_s: int = 300) -> None:
    """A fresh server imports its reverse-geocoding data at boot; GPS assets extracted before that get no city."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if admin.get("/system-metadata/reverse-geocoding-state").get("lastUpdate"):
                return
        except ApiError:
            pass
        time.sleep(2)
    print("!! reverse-geocoding data not reported as imported; cities may be missing")


def queue_snapshot(admin: Api) -> dict[str, dict]:
    return {q["name"]: q["statistics"] for q in admin.get("/queues")}


def wait_for_queues(admin: Api, label: str, names: list[str] | None, timeout_min: float) -> bool:
    """Polls GET /queues until nothing is active/waiting/delayed/paused for 3 polls in a row."""
    print(f">> waiting for {label} (timeout {timeout_min:g} min)")
    deadline = time.time() + timeout_min * 60
    quiet = 0
    last_print = 0.0
    while time.time() < deadline:
        try:
            snap = queue_snapshot(admin)
        except Exception as e:
            print(f"   (queue poll failed: {e})")
            time.sleep(5)
            continue
        pending = {
            name: s["active"] + s["waiting"] + s["delayed"] + s["paused"]
            for name, s in snap.items()
            if names is None or name in names
        }
        busy = {k: v for k, v in pending.items() if v}
        if not busy:
            quiet += 1
            if quiet >= 3:
                print("   queues are idle")
                return True
        else:
            quiet = 0
            if time.time() - last_print > 30:
                print("   pending: " + ", ".join(f"{k}={v}" for k, v in sorted(busy.items())))
                last_print = time.time()
        time.sleep(4)
    print(f"!! timed out waiting for {label}")
    return False


def apply_descriptions(base: str, users: dict, specs: list[dict]) -> None:
    print(">> setting descriptions through the API")
    apis = {k: Api(base, api_key=u["apiKey"]) for k, u in users.items()}
    bulk: dict[tuple[str, str], list[str]] = {}
    singles = []
    for spec in specs:
        if spec["set"] == "bulk":
            bulk.setdefault((spec["owner"], spec["description"]), []).append(spec["id"])
        else:
            singles.append(spec)
    # PUT /assets (bulk) for the filler set, PUT /assets/{id} for everything else.
    for (owner, description), ids in bulk.items():
        for i in range(0, len(ids), 400):
            apis[owner].put("/assets", {"ids": ids[i : i + 400], "description": description})

    def one(spec):
        apis[spec["owner"]].put(f"/assets/{spec['id']}", {"description": spec["description"]})

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, singles))


def fetch_server_state(base: str, users: dict) -> dict[str, dict]:
    """All assets as the server sees them, fetched per user through POST /search/metadata."""
    state: dict[str, dict] = {}
    for key, user in users.items():
        api = Api(base, api_key=user["apiKey"])
        page = 1
        while page:
            resp = api.post("/search/metadata", {"withExif": True, "size": 1000, "page": page})["assets"]
            for item in resp["items"]:
                if item["ownerId"] == user["id"]:
                    state[item["id"]] = item
            page = int(resp["nextPage"]) if resp.get("nextPage") else 0
    return state


def check_features(base: str, users: dict, specs: list[dict], state: dict, queues: dict, video_status: dict) -> dict:
    owner = Api(base, api_key=users["owner"]["apiKey"])
    by_id = {s["id"]: s for s in specs}
    features: dict = {}

    # Smart search (CLIP)
    try:
        items = owner.post("/search/smart", {"query": "red circle", "page": 1, "size": 20})["assets"]["items"]
        top = [by_id[i["id"]]["originalFileName"] if i["id"] in by_id else i["originalFileName"] for i in items]
        features["smartSearch"] = {
            "works": len(items) > 0,
            "query": "red circle",
            "top10": top[:10],
            "redCircleInTop10": sum("red-circle" in n for n in top[:10]),
        }
    except Exception as e:
        features["smartSearch"] = {"works": False, "error": str(e)}

    # OCR
    try:
        probe = next(s for s in specs if s["owner"] == "owner" and s["set"] == "themed" and s["theme"] == "beach-red-circle")
        lines = [o["text"] for o in owner.get(f"/assets/{probe['id']}/ocr")]
        hits = owner.post("/search/metadata", {"ocr": "INVOICE", "page": 1, "size": 1000})["assets"]["items"]
        per_owner: dict[str, int] = {}
        for h in hits:
            k = by_id[h["id"]]["owner"] if h["id"] in by_id else "?"
            per_owner[k] = per_owner.get(k, 0) + 1
        features["ocr"] = {
            "works": any("INVOICE" in line.upper() for line in lines) and len(hits) > 0,
            "probeAsset": probe["originalFileName"],
            "probeText": lines,
            "searchOcrInvoiceByOwner": per_owner,
        }
    except Exception as e:
        features["ocr"] = {"works": False, "error": str(e)}

    # Reverse geocoding
    requested = [s for s in specs if s["city"]]
    resolved: dict[str, dict[str, int]] = {}
    matched = 0
    for s in requested:
        exif = (state.get(s["id"]) or {}).get("exifInfo") or {}
        label = f"{exif.get('city')}, {exif.get('country')}"
        resolved.setdefault(s["city"], {})
        resolved[s["city"]][label] = resolved[s["city"]].get(label, 0) + 1
        if exif.get("city"):
            matched += 1
    features["reverseGeocoding"] = {
        "works": bool(requested) and matched == len(requested),
        "assetsWithGps": len(requested),
        "assetsWithResolvedCity": matched,
        "requestedToResolved": resolved,
    }

    # Videos
    videos = [s for s in specs if s["type"] == "VIDEO"]
    features["videos"] = {
        "works": bool(videos) and all((state.get(v["id"]) or {}).get("type") == "VIDEO" for v in videos),
        "count": len(videos),
        "error": video_status.get("error"),
        "skipped": not video_status.get("requested"),
    }

    # Did what we asked for survive metadata extraction?
    mismatched_dates = []
    missing_descriptions = []
    checksum_mismatch = []
    for s in specs:
        item = state.get(s["id"])
        if not item:
            continue
        if item["fileCreatedAt"][:19] != s["takenAt"][:19]:
            mismatched_dates.append(s["originalFileName"])
        if ((item.get("exifInfo") or {}).get("description") or "") != s["description"]:
            missing_descriptions.append(s["originalFileName"])
        if item["checksum"] != s["checksum"]:
            checksum_mismatch.append(s["originalFileName"])
    features["metadata"] = {
        "assetsSeenOnServer": len([s for s in specs if s["id"] in state]),
        "assetsExpected": len(specs),
        "fileCreatedAtMismatches": len(mismatched_dates),
        "fileCreatedAtMismatchSample": mismatched_dates[:10],
        "descriptionMismatches": len(missing_descriptions),
        "descriptionMismatchSample": missing_descriptions[:10],
        "checksumMismatches": len(checksum_mismatch),
    }
    features["queues"] = {
        name: {"failed": s["failed"], "pending": s["active"] + s["waiting"] + s["delayed"] + s["paused"]}
        for name, s in queues.items()
        if s["failed"] or s["active"] + s["waiting"] + s["delayed"] + s["paused"]
    }
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-wait", action="store_true", help="do not wait for background jobs (features are not checked)")
    parser.add_argument("--no-videos", action="store_true", help="do not generate/upload test videos")
    parser.add_argument("--drain-timeout", type=float, default=90, help="minutes to wait for all jobs incl. ML model download")
    args = parser.parse_args()

    base = base_url()
    print(f">> seeding {base}")
    STATE_DIR.mkdir(exist_ok=True)
    previous = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else None

    users = setup_users(base, previous)
    admin = Api(base, api_key=users["owner"]["apiKey"])
    print(">> partner shares")
    partners = setup_partners(base, users)

    specs, video_status = build_assets(not args.no_videos)
    wait_for_geodata(admin)
    upload_all(base, users, specs)

    drained = False
    if not args.skip_wait:
        # Descriptions go in only after the first metadata extraction so they cannot be raced.
        wait_for_queues(admin, "metadata extraction", ["metadataExtraction", "sidecar"], 30)
    apply_descriptions(base, users, specs)
    if not args.skip_wait:
        drained = wait_for_queues(admin, "all background jobs (first run downloads the ML models)", None, args.drain_timeout)

    state = fetch_server_state(base, users)
    queues = queue_snapshot(admin)
    features = check_features(base, users, specs, state, queues, video_status) if not args.skip_wait else {"skipped": True}

    assets = []
    counts: dict[str, dict[str, int]] = {}
    for s in specs:
        item = state.get(s["id"]) or {}
        exif = item.get("exifInfo") or {}
        entry = {k: v for k, v in s.items() if k not in ("bytes", "mime")}
        entry["server"] = {
            "fileCreatedAt": item.get("fileCreatedAt"),
            "localDateTime": item.get("localDateTime"),
            "city": exif.get("city"),
            "state": exif.get("state"),
            "country": exif.get("country"),
            "make": exif.get("make"),
            "model": exif.get("model"),
            "description": exif.get("description"),
            "isFavorite": item.get("isFavorite"),
            "type": item.get("type"),
        }
        assets.append(entry)
        counts.setdefault(s["owner"], {})
        counts[s["owner"]][s["set"]] = counts[s["owner"]].get(s["set"], 0) + 1

    manifest = {
        "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "server": {
            "url": base,
            "version": "v" + ".".join(map(str, EXPECTED_VERSION)),
            "dockerContext": DOCKER_CONTEXT,
            "composeProject": COMPOSE_PROJECT,
            "serverContainer": SERVER_CONTAINER,
        },
        "password": PASSWORD,
        "users": users,
        "partners": partners,
        "expected": {"visibleToOwner": VISIBLE_TO_OWNER, "neverVisibleToOwner": NEVER_VISIBLE_TO_OWNER},
        "themes": [
            {"n": i + 1, "theme": f"{t[0]}-{t[1]}-{t[2]}", "caption": t[4], "descriptionTerms": t[5], "favourite": (i + 1) in FAVOURITE_THEMES}
            for i, t in enumerate(THEMES)
        ],
        "cameras": [{"make": m, "model": n} for m, n in CAMERAS],
        "cities": {k: {"latitude": v[0], "longitude": v[1]} for k, v in CITIES.items()},
        "counts": counts,
        "jobsDrained": drained,
        "features": features,
        "assets": assets,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1))

    print(f"\n>> wrote {MANIFEST_PATH}")
    print("   assets per owner/set:")
    for key, _ in USERS:
        if key in counts:
            print(f"     {key:8s} " + ", ".join(f"{k}={v}" for k, v in sorted(counts[key].items())))
    print("   partners: " + "; ".join(f"{p['sharedBy']}->{p['sharedWith']} inTimeline={p['inTimeline']}" for p in partners))
    if not args.skip_wait:
        print(f"   jobs drained: {drained}")
        for name in ("smartSearch", "ocr", "reverseGeocoding", "videos"):
            print(f"   {name}: {'OK' if features[name].get('works') else 'NOT WORKING'}  {json.dumps({k: v for k, v in features[name].items() if k != 'works'})[:300]}")
        print(f"   metadata: {json.dumps(features['metadata'])}")
        print(f"   queues with failures/pending: {json.dumps(features['queues'])}")
    print("\nNext: python3 verify.py")


if __name__ == "__main__":
    main()
