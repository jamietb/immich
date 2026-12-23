#!/usr/bin/env python3
"""Everyday photographs with known contents, for judging search relevance on libraries that
look like real ones (SL-005, second round).

Usage:  .venv/bin/python -I seed_realworld.py [--only ACCOUNT] [--skip-wait]

Run after seed.py. The labelled photographs of seed_relevance.py are clean pictures of one
thing each; a threshold chosen on them returned nothing on a real library. These are what a
library holds: several things in a picture, clutter, people everywhere, bad light, bursts of
nearly the same picture, screenshots, videos. Four accounts of their own (they share with
nobody the other tests know, so nothing those count changes):

  morgan   COCO val2017: 5,000 photographs of everyday scenes, 80 kinds of object marked in
           them with their outlines, five sentences describing each picture.
           (Lin et al.; annotations CC BY 4.0; the photographs are Flickr's under their own
           licences; https://cocodataset.org). What the settings are chosen on.
  val      Pascal VOC 2007 test: 4,952 photographs, 20 kinds of object marked with boxes
           (Everingham et al.; http://host.robots.ox.ac.uk/pascal/VOC/voc2007). Never used
           for choosing anything: what the settings are checked on. Shares its library with
           morgan, so morgan also has a partner's library to search.
  nico     Made from the first set: 700 photographs as they are, 40 scenes nine times over
           (bursts: nearly the same picture), 200 photographs in bad light, 240 screenshots,
           documents and receipts drawn here, 40 videos.
  toni     A library about one thing: every photograph of a train, a bus or an aeroplane in
           the first set, and a hundred others.

morgan also gets three albums: a small one, a large one, and one that is mostly cats.

The archives are downloaded once into .state/datasets (0.8 GB, 0.25 GB and 0.45 GB) and only
read from there; nothing of them is committed. What was uploaded, with what is in each
picture, is written to .state/realworld.json. The searches and their answers are in
realworld_queries.py.

Reads files that came from the internet: only regular .jpg members are taken from the
archives, each checked to be a JPEG and written under a name made here; annotation files are
read as data (JSON, and XML by pattern, never by an XML parser).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import pathlib
import random
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # also when Python is started with -I

from common import (  # noqa: E402
    CLIP_MODEL,
    DOCKER_CONTEXT,
    EMAIL_DOMAIN,
    EXPECTED_VERSION,
    PASSWORD,
    SERVER_CONTAINER,
    STATE_DIR,
    Api,
    ApiError,
    load_manifest,
)

try:
    from PIL import Image, ImageDraw, ImageEnhance, ImageFont
except ImportError:
    raise SystemExit("Pillow is needed: run this with .venv/bin/python -I seed_realworld.py") from None

STATE_PATH = STATE_DIR / "realworld.json"
COCO_DIR = STATE_DIR / "datasets" / "coco"
VOC_DIR = STATE_DIR / "datasets" / "voc2007"
MADE_DIR = STATE_DIR / "datasets" / "realworld-made"
COCO_IMAGES = ("http://images.cocodataset.org/zips/val2017.zip", COCO_DIR / "val2017.zip", 800_000_000)
COCO_LABELS = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    COCO_DIR / "annotations_trainval2017.zip",
    250_000_000,
)
VOC_ARCHIVE = ("https://data.pjreddie.com/files/VOCtest_06-Nov-2007.tar", VOC_DIR / "VOCtest_06-Nov-2007.tar", 450_000_000)

ACCOUNTS = [
    ("morgan", "Morgan Mixed"),
    ("val", "Val Validation"),
    ("nico", "Nico Nearly"),
    ("toni", "Toni Trains"),
]

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
    "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]  # fmt: skip


# --------------------------------------------------------------------------- #
# The archives
# --------------------------------------------------------------------------- #


def download(url: str, target: pathlib.Path, at_least: int) -> None:
    if target.exists() and target.stat().st_size >= at_least:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f">> downloading {url}")
    urllib.request.urlretrieve(url, target)  # noqa: S310 (fixed URLs above)


def is_jpeg(data: bytes) -> bool:
    return data[:2] == b"\xff\xd8"


def coco() -> list[dict]:
    """Every photograph of COCO val2017: file, what is in it and how much of the picture it
    takes, and its five sentences."""
    photos = COCO_DIR / "photos"
    index = COCO_DIR / "index.json"
    if index.exists():
        entries = json.loads(index.read_text())
        if all((photos / e["file"]).exists() for e in entries[:50]) and len(list(photos.glob("*.jpg"))) >= len(entries):
            return entries
    download(*COCO_IMAGES)
    download(*COCO_LABELS)
    print(">> reading the COCO annotations")
    with zipfile.ZipFile(COCO_LABELS[1]) as archive:
        instances = json.loads(archive.read("annotations/instances_val2017.json"))
        sentences = json.loads(archive.read("annotations/captions_val2017.json"))
    names = {c["id"]: str(c["name"]) for c in instances["categories"]}
    images = {i["id"]: i for i in instances["images"]}
    labels: dict[int, dict[str, float]] = {i: {} for i in images}
    for a in instances["annotations"]:
        image = images[a["image_id"]]
        share = float(a["area"]) / (image["width"] * image["height"])
        of = labels[a["image_id"]]
        of[names[a["category_id"]]] = min(1.0, of.get(names[a["category_id"]], 0.0) + share)
    captions: dict[int, list[str]] = {i: [] for i in images}
    for c in sentences["annotations"]:
        captions[c["image_id"]].append(" ".join(str(c["caption"]).split())[:300])

    print(">> unpacking the COCO photographs")
    photos.mkdir(parents=True, exist_ok=True)
    wanted = {f"val2017/{i['file_name']}": i for i in images.values() if re.fullmatch(r"\d{12}\.jpg", i["file_name"])}
    entries = []
    with zipfile.ZipFile(COCO_IMAGES[1]) as archive:
        for info in archive.infolist():
            image = wanted.get(info.filename)
            if image is None or info.is_dir():
                continue
            data = archive.read(info)
            if not is_jpeg(data):
                raise SystemExit(f"{info.filename} is not a JPEG")
            name = f"coco_{image['id']:012d}.jpg"
            (photos / name).write_bytes(data)
            entries.append({
                "file": name,
                "labels": {k: round(v, 4) for k, v in sorted(labels[image["id"]].items())},
                "captions": captions[image["id"]],
            })  # fmt: skip
    entries.sort(key=lambda e: e["file"])
    index.write_text(json.dumps(entries))
    return entries


def voc() -> list[dict]:
    """Every photograph of Pascal VOC 2007 test, with the share of the picture each kind of
    object's boxes cover."""
    photos = VOC_DIR / "photos"
    index = VOC_DIR / "index.json"
    if index.exists():
        entries = json.loads(index.read_text())
        if all((photos / e["file"]).exists() for e in entries[:50]) and len(list(photos.glob("*.jpg"))) >= len(entries):
            return entries
    download(*VOC_ARCHIVE)
    print(">> unpacking Pascal VOC 2007 test")
    photos.mkdir(parents=True, exist_ok=True)
    pictures: dict[str, bytes] = {}
    notes: dict[str, str] = {}
    with tarfile.open(VOC_ARCHIVE[1]) as tar:
        for member in tar:
            parts = pathlib.PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) != 4 or parts[:2] != ("VOCdevkit", "VOC2007"):
                continue
            stem = pathlib.PurePosixPath(parts[3]).stem
            if not re.fullmatch(r"\d{6}", stem):
                continue
            if parts[2] == "JPEGImages" and parts[3].endswith(".jpg"):
                pictures[stem] = tar.extractfile(member).read()
            elif parts[2] == "Annotations" and parts[3].endswith(".xml") and member.size < 200_000:
                notes[stem] = tar.extractfile(member).read().decode("utf-8", "replace")
    entries = []
    number = r"<{0}>\s*(\d+)\s*</{0}>"
    for stem in sorted(pictures):
        data, xml = pictures[stem], notes.get(stem)
        if xml is None or not is_jpeg(data):
            continue
        size = re.search(r"<size>(.*?)</size>", xml, re.S)
        width = int(re.search(number.format("width"), size.group(1)).group(1))
        height = int(re.search(number.format("height"), size.group(1)).group(1))
        labels: dict[str, float] = {}
        for thing in re.findall(r"<object>(.*?)</object>", xml, re.S):
            name = re.search(r"<name>\s*([a-z]+)\s*</name>", thing)
            box = re.search(r"<bndbox>(.*?)</bndbox>", thing, re.S)
            if name is None or box is None or name.group(1) not in VOC_CLASSES:
                continue
            edge = {k: int(re.search(number.format(k), box.group(1)).group(1)) for k in ("xmin", "ymin", "xmax", "ymax")}
            share = max(0, edge["xmax"] - edge["xmin"]) * max(0, edge["ymax"] - edge["ymin"]) / (width * height)
            labels[name.group(1)] = min(1.0, labels.get(name.group(1), 0.0) + share)
        name = f"voc_{stem}.jpg"
        (photos / name).write_bytes(data)
        entries.append({"file": name, "labels": {k: round(v, 4) for k, v in sorted(labels.items())}, "captions": []})
    index.write_text(json.dumps(entries))
    return entries


# --------------------------------------------------------------------------- #
# Pictures made here
# --------------------------------------------------------------------------- #

WORDS = (
    "the meeting moved to thursday please confirm invoice total amount due payment received thank you for "
    "your order delivery expected between nine and five settings account privacy notifications storage "
    "battery general about update available chapter section figure table results method summary draft "
    "report quarterly budget forecast review agenda minutes action items next steps see attached"
).split()


def font(size: int):
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def sentence(rng: random.Random, low: int, high: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(low, high))).capitalize()


def draw_document(rng: random.Random) -> Image.Image:
    """A page of text: a heading and paragraphs, black on white."""
    img = Image.new("RGB", (850, 1100), (252, 252, 250))
    d = ImageDraw.Draw(img)
    d.text((70, 60), sentence(rng, 2, 4), fill=(20, 20, 20), font=font(34))
    y = 130
    body = font(17)
    while y < 1010:
        for _ in range(rng.randint(3, 7)):
            d.text((70, y), sentence(rng, 9, 13)[:95], fill=(35, 35, 35), font=body)
            y += 26
        y += 22
    return img


def draw_chat(rng: random.Random) -> Image.Image:
    """A phone screenshot of a conversation: a bar at the top, bubbles left and right."""
    img = Image.new("RGB", (590, 1280), (245, 245, 247))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 590, 96), fill=(250, 250, 250))
    d.text((24, 16), "9:41", fill=(0, 0, 0), font=font(18))
    d.text((230, 50), sentence(rng, 1, 2), fill=(0, 0, 0), font=font(22))
    y = 130
    text = font(18)
    while y < 1150:
        mine = rng.random() < 0.5
        line = sentence(rng, 2, 6)[:36]
        width = 40 + int(d.textlength(line, font=text))
        left = 590 - 24 - width if mine else 24
        d.rounded_rectangle((left, y, left + width, y + 46), radius=20, fill=(10, 132, 255) if mine else (229, 229, 234))
        d.text((left + 20, y + 12), line, fill=(255, 255, 255) if mine else (0, 0, 0), font=text)
        y += rng.choice((58, 58, 84))
    d.rounded_rectangle((20, 1200, 570, 1250), radius=24, outline=(200, 200, 205), width=2)
    return img


def draw_receipt(rng: random.Random) -> Image.Image:
    """A till receipt: a narrow strip of items and prices."""
    img = Image.new("RGB", (420, 900), (248, 247, 242))
    d = ImageDraw.Draw(img)
    mono = font(18)
    d.text((110, 30), sentence(rng, 1, 2).upper(), fill=(20, 20, 20), font=font(26))
    y, total = 110, 0.0
    for _ in range(rng.randint(8, 18)):
        price = rng.randint(80, 2500) / 100
        total += price
        d.text((30, y), rng.choice(WORDS)[:16].upper(), fill=(30, 30, 30), font=mono)
        d.text((310, y), f"{price:7.2f}", fill=(30, 30, 30), font=mono)
        y += 30
    d.line((30, y + 8, 390, y + 8), fill=(30, 30, 30), width=2)
    d.text((30, y + 22), "TOTAL", fill=(0, 0, 0), font=font(24))
    d.text((290, y + 22), f"{total:7.2f}", fill=(0, 0, 0), font=font(24))
    return img


def as_jpeg(img: Image.Image, quality: int = 88) -> bytes:
    out = io.BytesIO()
    img.convert("RGB").save(out, "JPEG", quality=quality)
    return out.getvalue()


def nearly(source: bytes, rng: random.Random) -> bytes:
    """Nearly the same picture, as the next one of a burst is: moved a little, a little
    lighter or darker, saved again."""
    img = Image.open(io.BytesIO(source)).convert("RGB")
    w, h = img.size
    keep = rng.uniform(0.9, 0.98)
    left = int(rng.uniform(0, w * (1 - keep)))
    top = int(rng.uniform(0, h * (1 - keep)))
    img = img.crop((left, top, left + int(w * keep), top + int(h * keep)))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.92, 1.08))
    return as_jpeg(img, rng.randint(72, 92))


def in_bad_light(source: bytes, rng: random.Random) -> bytes:
    """The same picture taken with far too little light: dark, flat and noisy."""
    img = Image.open(io.BytesIO(source)).convert("RGB")
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.18, 0.35))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 0.85))
    noise = Image.effect_noise(img.size, rng.uniform(10, 22)).convert("RGB")
    return as_jpeg(Image.blend(img, noise, 0.12), 80)


def make_video(still: bytes, name: str, seconds: int) -> bytes:
    """A still shown for `seconds`, rendered by the server container's ffmpeg. Kept on disk."""
    cached = MADE_DIR / name
    if cached.exists() and cached.stat().st_size > 1000:
        return cached.read_bytes()
    script = (
        "set -e; d=$(mktemp -d); cat > $d/s.jpg; "
        f'ffmpeg -hide_banner -loglevel error -y -loop 1 -framerate 2 -i "$d/s.jpg" -t {seconds} '
        '-vf "scale=480:360:force_original_aspect_ratio=decrease,pad=480:360:(ow-iw)/2:(oh-ih)/2,format=yuv420p" '
        '-c:v libx264 -preset veryfast -tune stillimage -r 2 -movflags +faststart "$d/v.mp4"; cat "$d/v.mp4"; rm -rf "$d"'
    )
    out = subprocess.run(
        ["docker", "--context", DOCKER_CONTEXT, "exec", "-i", SERVER_CONTAINER, "sh", "-c", script],
        input=still,
        capture_output=True,
        timeout=900,
    )
    if out.returncode != 0 or len(out.stdout) < 1000:
        raise RuntimeError(f"ffmpeg in {SERVER_CONTAINER} failed: {out.stderr.decode('utf-8', 'replace')[:400]}")
    MADE_DIR.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(out.stdout)
    return out.stdout


# --------------------------------------------------------------------------- #
# What goes into which account
# --------------------------------------------------------------------------- #


def spec(name: str, kind: str, source: dict, load, made: str | None = None, seconds: int = 0) -> dict:
    return {
        "name": name, "kind": kind, "made": made, "of": source["file"] if made else None,
        "labels": source["labels"], "captions": source["captions"], "durationMs": seconds * 1000, "load": load,
    }  # fmt: skip


def plan(first: list[dict], second: list[dict]) -> dict[str, list[dict]]:
    rng = random.Random(20261223)
    coco_dir, voc_dir = COCO_DIR / "photos", VOC_DIR / "photos"

    def read(folder: pathlib.Path, entry: dict):
        return lambda: (folder / entry["file"]).read_bytes()

    accounts: dict[str, list[dict]] = {
        "morgan": [spec(e["file"], "photo", e, read(coco_dir, e)) for e in first],
        "val": [spec(e["file"], "photo", e, read(voc_dir, e)) for e in second],
    }

    # nico: the same kind of photographs, and what makes a library awkward.
    shuffled = first[:]
    rng.shuffle(shuffled)
    plain, rest = shuffled[:700], shuffled[700:]
    nico = [spec("nico_" + e["file"], "photo", e, read(coco_dir, e)) for e in plain]
    # Scenes with something that fills a good part of the picture: a burst is of a subject.
    scenes = [e for e in rest if e["labels"] and max(e["labels"].values()) >= 0.2][:40]
    for e in scenes:
        for n in range(9):
            seed = rng.random()
            nico.append(spec(
                f"nico_burst{n + 1}_{e['file']}", "photo", e, made="burst",
                load=lambda e=e, seed=seed: nearly((coco_dir / e["file"]).read_bytes(), random.Random(seed)),
            ))  # fmt: skip
    used = {e["file"] for e in plain} | {e["file"] for e in scenes}
    dark = [e for e in rest if e["file"] not in used and e["labels"]][:200]
    for e in dark:
        seed = rng.random()
        nico.append(spec(
            "nico_dark_" + e["file"], "photo", e, made="dark",
            load=lambda e=e, seed=seed: in_bad_light((coco_dir / e["file"]).read_bytes(), random.Random(seed)),
        ))  # fmt: skip
    for kind, draw in (("document", draw_document), ("chat", draw_chat), ("receipt", draw_receipt)):
        for n in range(80):
            seed = rng.random()
            nothing = {"file": None, "labels": {kind: 1.0, "screen or paper": 1.0}, "captions": []}
            item = spec(f"nico_{kind}_{n + 1:03d}.jpg", "photo", nothing, load=lambda draw=draw, seed=seed: as_jpeg(draw(random.Random(seed))))
            item["made"] = kind
            nico.append(item)
    used |= {e["file"] for e in dark}
    stills = [e for e in rest if e["file"] not in used and e["labels"] and max(e["labels"].values()) >= 0.15][:40]
    lengths = [5, 8, 12, 15, 20, 25, 30, 40, 45, 60, 75, 90, 120, 150, 180, 240, 300, 420, 600, 900]
    for n, e in enumerate(stills):
        seconds = lengths[n % len(lengths)]
        name = f"nico_video_{n + 1:02d}_{seconds}s.mp4"
        nico.append(spec(
            name, "video", e, made="video", seconds=seconds,
            load=lambda e=e, name=name, seconds=seconds: make_video((coco_dir / e["file"]).read_bytes(), name, seconds),
        ))  # fmt: skip
    accounts["nico"] = nico

    # toni: mostly trains, buses and aeroplanes.
    def has(e: dict, label: str) -> bool:
        return e["labels"].get(label, 0) >= 0.02

    trains = [e for e in first if has(e, "train")]
    buses = [e for e in first if has(e, "bus") and not has(e, "train")][:120]
    planes = [e for e in first if has(e, "airplane") and not has(e, "train")][:80]
    chosen = {e["file"] for e in trains + buses + planes}
    others = [e for e in shuffled if e["file"] not in chosen and not any(k in e["labels"] for k in ("train", "bus", "airplane"))][:100]
    accounts["toni"] = [spec("toni_" + e["file"], "photo", e, read(coco_dir, e)) for e in trains + buses + planes + others]
    return accounts


# --------------------------------------------------------------------------- #
# The server
# --------------------------------------------------------------------------- #


def accounts_on(base: str, admin: Api, previous: dict) -> dict[str, dict]:
    existing = {u["email"]: u for u in admin.get("/admin/users")}
    result: dict[str, dict] = {}
    for key, name in ACCOUNTS:
        email = f"{key}@{EMAIL_DOMAIN}"
        if email not in existing:
            existing[email] = admin.post(
                "/admin/users",
                {"email": email, "name": name, "password": PASSWORD, "shouldChangePassword": False, "notify": False},
            )
            print(f"   created user {key} <{email}>")
        old = previous.get(key, {})
        api_key = None
        if old.get("apiKey") and old.get("id") == existing[email]["id"]:
            try:
                if Api(base, api_key=old["apiKey"]).get("/users/me")["id"] == old["id"]:
                    api_key = old["apiKey"]
            except ApiError:
                pass
        if not api_key:
            token = Api(base).post("/auth/login", {"email": email, "password": PASSWORD})["accessToken"]
            api_key = Api(base, token=token).post("/api-keys", {"name": "skylab-seed", "permissions": ["all"]})["secret"]
        try:
            Api(base, api_key=api_key).put("/users/me/onboarding", {"isOnboarded": True})
        except ApiError:
            pass
        result[key] = {"key": key, "id": existing[email]["id"], "name": name, "email": email, "password": PASSWORD, "apiKey": api_key}
    return result


def upload(api: Api, specs: list[dict], known: dict[str, str], start: dt.datetime) -> None:
    """Uploads what is not there yet. `known` maps names to asset ids from an earlier run."""
    todo = [s for s in specs if s["name"] not in known]
    for s in specs:
        if s["name"] in known:
            s["id"] = known[s["name"]]
    if not todo:
        return
    print(f"   uploading {len(todo)} of {len(specs)}")
    order = {s["name"]: n for n, s in enumerate(specs)}

    def one(item: dict) -> None:
        data = item["load"]()
        # Spread over seven years, a few a day, so that dates and "newest first" mean something.
        taken = start + dt.timedelta(minutes=order[item["name"]] * (7 * 365 * 24 * 60 // max(len(specs), 1)))
        stamp = taken.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        mime = "video/mp4" if item["kind"] == "video" else "image/jpeg"
        fields = {"fileCreatedAt": stamp, "fileModifiedAt": stamp, "filename": item["name"], "isFavorite": "false"}
        last: Exception | None = None
        for attempt in range(5):
            try:
                _, body = api.upload_asset(item["name"], data, mime, fields, hashlib.sha1(data).hexdigest())  # noqa: S324
                item["id"] = body["id"]
                return
            except Exception as error:  # a hiccup under load: try again
                last = error
                time.sleep(1 + attempt * 3)
        raise RuntimeError(f"upload of {item['name']} failed: {last}")

    for item in todo:
        if item["kind"] == "video":  # one at a time: each runs ffmpeg in the server's container
            one(item)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(one, [s for s in todo if s["kind"] != "video"]))


def embedded(owner_id: str) -> int:
    """How many of an account's assets the server has an embedding for."""
    if not re.fullmatch(r"[0-9a-f-]{36}", owner_id):
        raise ValueError(owner_id)
    out = subprocess.run(
        ["docker", "--context", DOCKER_CONTEXT, "exec", "skylab-immich-postgres", "psql", "-U", "postgres", "-d", "immich", "-At", "-c",
         f"select count(*) from smart_search s join asset a on a.id = s.\"assetId\" where a.\"ownerId\" = '{owner_id}' and a.\"deletedAt\" is null"],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    return int(out.stdout.strip() or 0)


def wait_until_embedded(admin: Api, accounts: dict[str, dict], expected: dict[str, int], timeout_min: float) -> None:
    print(f">> waiting for the server to index (timeout {timeout_min:g} min)")
    deadline = time.time() + timeout_min * 60
    quiet, last = 0, 0.0
    while time.time() < deadline:
        stats = {q["name"]: q["statistics"] for q in admin.get("/queues") if q["name"] != "notifications"}
        busy = {n: s["active"] + s["waiting"] + s["delayed"] for n, s in stats.items() if s["active"] + s["waiting"] + s["delayed"]}
        quiet = 0 if busy else quiet + 1
        if quiet >= 3:
            break
        if time.time() - last > 60:
            print("   pending: " + ", ".join(f"{k}={v}" for k, v in sorted(busy.items())), flush=True)
            last = time.time()
        time.sleep(5)
    for key, count in expected.items():
        found = embedded(accounts[key]["id"])
        if found != count:
            raise SystemExit(f"{key}: the server has embedded {found} of {count} assets")
        print(f"   {key}: all {count} embedded")


def albums_for(api: Api, specs: list[dict]) -> list[dict]:
    rng = random.Random(7)
    by_label = lambda label, least: [s for s in specs if s["labels"].get(label, 0) >= least]  # noqa: E731
    without = lambda label: [s for s in specs if label not in s["labels"]]  # noqa: E731
    wanted = [
        ("rw small album", by_label("dog", 0.05)[:8] + rng.sample(without("dog"), 17)),
        ("rw large album", rng.sample(specs, 1500)),
        ("rw mostly cats", by_label("cat", 0.03)[:150] + rng.sample(without("cat"), 30)),
    ]
    existing = {a["albumName"]: a for a in api.get("/albums")}
    result = []
    for name, members in wanted:
        album = existing.get(name)
        if album is None:
            album = api.post("/albums", {"albumName": name})
            ids = [s["id"] for s in members]
            for i in range(0, len(ids), 500):
                api.put(f"/albums/{album['id']}/assets", {"ids": ids[i : i + 500]})
            print(f"   album {name!r}: {len(ids)} assets")
            result.append({"name": name, "id": album["id"], "assetIds": ids})
        else:
            # Already there from an earlier run: what the server says is in it.
            page, ids = 1, []
            while True:
                found = api.post("/search/metadata", {"albumIds": [album["id"]], "size": 1000, "page": page})["assets"]
                ids += [a["id"] for a in found["items"]]
                if not found.get("nextPage"):
                    break
                page += 1
            result.append({"name": name, "id": album["id"], "assetIds": ids})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=[k for k, _ in ACCOUNTS], action="append", help="seed only this account (repeatable)")
    parser.add_argument("--skip-wait", action="store_true", help="do not wait for the server to index the assets")
    args = parser.parse_args()

    manifest = load_manifest()
    base = manifest["server"]["url"]
    admin = Api(base, api_key=manifest["users"]["owner"]["apiKey"])
    version = admin.get("/server/version")
    found = (version["major"], version["minor"], version["patch"])
    if found != EXPECTED_VERSION:
        raise SystemExit(f"server reports v{'.'.join(map(str, found))}, expected v{'.'.join(map(str, EXPECTED_VERSION))}")

    state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}
    accounts = accounts_on(base, admin, state.get("accounts", {}))
    plans = plan(coco(), voc())
    chosen = args.only or [k for k, _ in ACCOUNTS]

    # Faces, text recognition and duplicate detection are not what this data is for, and they
    # take most of the time of indexing 12,000 photographs. Off while these are uploaded.
    config = admin.get("/admin/config")
    before = json.loads(json.dumps(config))
    config["machineLearning"]["facialRecognition"]["enabled"] = False
    config["machineLearning"]["ocr"]["enabled"] = False
    config["machineLearning"]["duplicateDetection"]["enabled"] = False
    config["job"]["smartSearch"]["concurrency"] = 4
    config["job"]["thumbnailGeneration"]["concurrency"] = 4
    admin.put("/admin/config", config)
    try:
        known = {key: {a["name"]: a["id"] for a in state.get("assets", {}).get(key, [])} for key, _ in ACCOUNTS}
        for n, key in enumerate(chosen):
            print(f">> {key}: {len(plans[key])} assets")
            upload(Api(base, api_key=accounts[key]["apiKey"]), plans[key], known[key], dt.datetime(2016 + n, 1, 1, 8, 0, 0))
            state["accounts"] = accounts
            state.setdefault("assets", {})[key] = [
                {k: s[k] for k in ("id", "name", "kind", "made", "of", "labels", "captions", "durationMs")} for s in plans[key]
            ]
            STATE_PATH.write_text(json.dumps(state))
        if not args.skip_wait:
            wait_until_embedded(admin, accounts, {key: len(plans[key]) for key in chosen}, timeout_min=240)
    finally:
        now = admin.get("/admin/config")
        now["machineLearning"] = before["machineLearning"] | {"clip": now["machineLearning"]["clip"]}
        now["job"] = before["job"]
        admin.put("/admin/config", now)

    if "morgan" in chosen:
        morgan = Api(base, api_key=accounts["morgan"]["apiKey"])
        state["albums"] = albums_for(morgan, plans["morgan"])
        if "val" in state.get("assets", {}):
            val = Api(base, api_key=accounts["val"]["apiKey"])
            if accounts["morgan"]["id"] not in {p["id"] for p in val.get("/partners", direction="shared-by")}:
                val.post("/partners", {"sharedWithId": accounts["morgan"]["id"]})
                morgan.put(f"/partners/{accounts['val']['id']}", {"inTimeline": True})
                print("   val now shares with morgan")
            state["partners"] = [{"sharedBy": "val", "sharedWith": "morgan"}]
    try:
        state["clipModel"] = admin.get("/admin/config")["machineLearning"]["clip"]["modelName"]
    except ApiError:
        state["clipModel"] = CLIP_MODEL
    state["server"] = base
    state["sources"] = {
        "morgan": "COCO val2017, https://cocodataset.org (annotations CC BY 4.0)",
        "val": "Pascal VOC 2007 test, http://host.robots.ox.ac.uk/pascal/VOC/voc2007",
        "nico": "made from COCO val2017 by seed_realworld.py",
        "toni": "chosen from COCO val2017 by seed_realworld.py",
    }
    STATE_PATH.write_text(json.dumps(state))
    print(">> real-world sets: " + ", ".join(f"{k} {len(v)}" for k, v in state["assets"].items()))


if __name__ == "__main__":
    main()
