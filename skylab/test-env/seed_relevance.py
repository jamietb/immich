#!/usr/bin/env python3
"""Labelled photographs and videos for judging search relevance (SL-005).

Usage:  python3 seed_relevance.py [--skip-wait]

Run after seed.py. Adds, to the account `riley` (who shares with nobody, so nothing the other
tests count changes):

  * 30 photographs of each of 36 categories of Caltech-101 (Fei-Fei, Fergus, Perona; CC BY 4.0;
    https://data.caltech.edu/records/mzrjq-6wc02). The category is the label: what a search for
    "a motorbike" should find is known, and so is what it should not.
  * 17 videos, each a still of one category shown for a known time. Immich searches a video by
    one frame, so a video of a sunflower is as unrelated to "a motorbike" as a photograph of
    one. Their lengths are chosen to show the fault this data set is for: relevant videos of 30
    seconds, 2 and 10 minutes, unrelated ones of 30 and 60 minutes. Ordered longest first, an
    unrelated video comes first unless relevance is decided before the order.

The archive is downloaded once (137 MB) into .state/datasets/caltech-101 and only read from
there. Nothing of it is committed. The manifest gains `relevance`: the account, every asset with
its category, and the queries with the categories that are right for them.

Reads files that came from the internet: only regular .jpg members of the archive are taken,
each under a name made here.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import pathlib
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
    DOCKER_CONTEXT,
    EXPECTED_VERSION,
    MANIFEST_PATH,
    SERVER_CONTAINER,
    STATE_DIR,
    Api,
    ApiError,
    load_manifest,
)

DATASET_URL = "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1"
DATASET_DIR = STATE_DIR / "datasets" / "caltech-101"
ARCHIVE = DATASET_DIR / "caltech-101.zip"
INNER = "caltech-101/101_ObjectCategories.tar.gz"
PHOTOS_DIR = DATASET_DIR / "photos"
VIDEOS_DIR = DATASET_DIR / "videos"

USER = "riley"
PER_CATEGORY = 30

# Caltech-101's folder names. Each is one thing a search can ask for.
CATEGORIES = [
    "Motorbikes", "airplanes", "sunflower", "grand_piano", "dalmatian", "pizza", "laptop", "helicopter",
    "elephant", "butterfly", "ketch", "schooner", "watch", "stop_sign", "soccer_ball", "chair", "cup", "crab",
    "dolphin", "flamingo", "kangaroo", "lamp", "llama", "lotus", "pagoda", "panda", "pyramid", "rooster",
    "saxophone", "starfish", "strawberry", "umbrella", "wheelchair", "camera", "ferry", "Leopards",
]  # fmt: skip

# (category, seconds). The still of a video is a picture of the category that is not among the
# photographs. Motorbikes and airplanes have short and long ones; the longest videos of all are
# of other things.
VIDEOS = [
    ("Motorbikes", 30), ("Motorbikes", 120), ("Motorbikes", 600),
    ("airplanes", 40), ("airplanes", 300), ("airplanes", 1500),
    ("sunflower", 1800), ("grand_piano", 3600),
    ("pizza", 900), ("elephant", 45), ("laptop", 1200), ("helicopter", 180), ("dalmatian", 480),
    ("butterfly", 75), ("ketch", 2400), ("panda", 20), ("stop_sign", 2700),
]  # fmt: skip

# What a person would type, and the categories that are right for it. The last four ask for
# things the data set does not hold: a strict search should find next to nothing for them.
QUERIES = [
    ("a motorbike", ["Motorbikes"]),
    ("an airplane", ["airplanes"]),
    ("a sunflower", ["sunflower"]),
    ("a piano", ["grand_piano"]),
    ("a dalmatian dog", ["dalmatian"]),
    ("a pizza", ["pizza"]),
    ("a laptop computer", ["laptop"]),
    ("a helicopter", ["helicopter"]),
    ("an elephant", ["elephant"]),
    ("a butterfly", ["butterfly"]),
    ("a sailing boat", ["ketch", "schooner"]),
    ("a wrist watch", ["watch"]),
    ("a stop sign", ["stop_sign"]),
    ("a football", ["soccer_ball"]),
    ("a panda", ["panda"]),
    ("a flamingo", ["flamingo"]),
    ("a pagoda", ["pagoda"]),
    ("a strawberry", ["strawberry"]),
    ("an umbrella", ["umbrella"]),
    ("a leopard", ["Leopards"]),
    ("a chair", ["chair", "wheelchair"]),
    ("a bird", ["flamingo", "rooster"]),
    ("a boat on the water", ["ketch", "schooner", "ferry"]),
    ("a wedding cake", []),
    ("a snowy mountain", []),
    ("a red double-decker bus", []),
    ("a christmas tree", []),
]


def download() -> None:
    if ARCHIVE.exists() and ARCHIVE.stat().st_size > 100_000_000:
        return
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    print(f">> downloading Caltech-101 (137 MB) to {ARCHIVE}")
    urllib.request.urlretrieve(DATASET_URL, ARCHIVE)  # noqa: S310 (fixed https URL)


def extract() -> dict[str, list[pathlib.Path]]:
    """The first PER_CATEGORY photographs of each category, plus the stills of the videos."""
    need = {c: PER_CATEGORY + sum(1 for v in VIDEOS if v[0] == c) for c in CATEGORIES}
    have = {c: sorted((PHOTOS_DIR / c).glob("*.jpg")) for c in CATEGORIES}
    if all(len(have[c]) >= need[c] for c in CATEGORIES):
        return have
    print(">> unpacking the photographs")
    with zipfile.ZipFile(ARCHIVE) as outer, outer.open(INNER) as inner:
        with tarfile.open(fileobj=io.BytesIO(inner.read()), mode="r:gz") as tar:
            members: dict[str, list[tarfile.TarInfo]] = {c: [] for c in CATEGORIES}
            for member in tar:
                parts = pathlib.PurePosixPath(member.name).parts
                # 101_ObjectCategories/<category>/image_0001.jpg, regular files only
                if member.isfile() and len(parts) == 3 and parts[1] in members and parts[2].lower().endswith(".jpg"):
                    members[parts[1]].append(member)
            for category, infos in members.items():
                infos.sort(key=lambda m: m.name)
                if len(infos) < need[category]:
                    raise SystemExit(f"Caltech-101 has only {len(infos)} pictures of {category}, {need[category]} needed")
                target = PHOTOS_DIR / category
                target.mkdir(parents=True, exist_ok=True)
                for n, info in enumerate(infos[: need[category]], start=1):
                    data = tar.extractfile(info).read()
                    if data[:2] != b"\xff\xd8":
                        raise SystemExit(f"{info.name} is not a JPEG")
                    (target / f"{n:03d}.jpg").write_bytes(data)
    return {c: sorted((PHOTOS_DIR / c).glob("*.jpg")) for c in CATEGORIES}


def video_name(category: str, seconds: int) -> str:
    return f"rel_video_{category.lower()}_{seconds}s.mp4"


def make_video(still: pathlib.Path, name: str, seconds: int, taken: dt.datetime) -> bytes:
    """A still shown for `seconds`, rendered by the server container's ffmpeg. Kept on disk."""
    cached = VIDEOS_DIR / name
    if cached.exists() and cached.stat().st_size > 1000:
        return cached.read_bytes()
    script = (
        "set -e; d=$(mktemp -d); cat > $d/s.jpg; "
        f'ffmpeg -hide_banner -loglevel error -y -loop 1 -framerate 2 -i "$d/s.jpg" -t {seconds} '
        '-vf "scale=480:360:force_original_aspect_ratio=decrease,pad=480:360:(ow-iw)/2:(oh-ih)/2,format=yuv420p" '
        "-c:v libx264 -preset veryfast -tune stillimage -r 2 -movflags +faststart "
        f'-metadata creation_time={taken.strftime("%Y-%m-%dT%H:%M:%SZ")} "$d/v.mp4"; cat "$d/v.mp4"; rm -rf "$d"'
    )
    out = subprocess.run(
        ["docker", "--context", DOCKER_CONTEXT, "exec", "-i", SERVER_CONTAINER, "sh", "-c", script],
        input=still.read_bytes(),
        capture_output=True,
        timeout=900,
    )
    if out.returncode != 0 or len(out.stdout) < 1000:
        raise RuntimeError(f"ffmpeg in {SERVER_CONTAINER} failed: {out.stderr.decode('utf-8', 'replace')[:400]}")
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(out.stdout)
    return out.stdout


def build(files: dict[str, list[pathlib.Path]]) -> list[dict]:
    specs: list[dict] = []
    start = dt.datetime(2019, 1, 1, 9, 0, 0)
    for c_index, category in enumerate(CATEGORIES):
        for n, path in enumerate(files[category][:PER_CATEGORY], start=1):
            taken = start + dt.timedelta(days=c_index * 40 + n, minutes=n)
            specs.append({
                "name": f"rel_{category.lower()}_{n:03d}.jpg", "category": category, "kind": "photo",
                "durationMs": 0, "path": path, "mime": "image/jpeg", "taken": taken,
            })  # fmt: skip
    used: dict[str, int] = {}
    for v_index, (category, seconds) in enumerate(VIDEOS):
        still = files[category][PER_CATEGORY + used.get(category, 0)]
        used[category] = used.get(category, 0) + 1
        taken = dt.datetime(2022, 6, 1, 12, 0, 0) + dt.timedelta(days=v_index)
        specs.append({
            "name": video_name(category, seconds), "category": category, "kind": "video",
            "durationMs": seconds * 1000, "path": still, "mime": "video/mp4", "taken": taken,
        })  # fmt: skip
    return specs


def upload(api: Api, specs: list[dict]) -> None:
    print(f">> rendering {sum(1 for s in specs if s['kind'] == 'video')} videos and uploading {len(specs)} assets")

    def one(spec: dict) -> None:
        if spec["kind"] == "video":
            data = make_video(spec["path"], spec["name"], spec["durationMs"] // 1000, spec["taken"])
        else:
            data = spec["path"].read_bytes()
        stamp = spec["taken"].strftime("%Y-%m-%dT%H:%M:%S.000Z")
        fields = {"fileCreatedAt": stamp, "fileModifiedAt": stamp, "filename": spec["name"], "isFavorite": "false"}
        last: Exception | None = None
        for attempt in range(4):
            try:
                _, body = api.upload_asset(spec["name"], data, spec["mime"], fields, hashlib.sha1(data).hexdigest())  # noqa: S324
                spec["id"] = body["id"]
                return
            except Exception as error:  # a hiccup under load: try again
                last = error
                time.sleep(1 + attempt * 2)
        raise RuntimeError(f"upload of {spec['name']} failed: {last}")

    # Videos one at a time (each runs ffmpeg in the server's container), photographs six at a time.
    for spec in specs:
        if spec["kind"] == "video":
            one(spec)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(one, [s for s in specs if s["kind"] == "photo"]))


def wait_until_searchable(admin: Api, api: Api, expected: int, timeout_min: float) -> None:
    """Until the queues are idle and a smart search of the account reaches every asset."""
    print(f">> waiting for the server to index {expected} assets (timeout {timeout_min:g} min)")
    deadline = time.time() + timeout_min * 60
    quiet = 0
    while time.time() < deadline:
        # Notifications are held back for minutes on purpose and have nothing to do with indexing.
        stats = {q["name"]: q["statistics"] for q in admin.get("/queues") if q["name"] != "notifications"}
        busy = {n: s["active"] + s["waiting"] + s["delayed"] for n, s in stats.items() if s["active"] + s["waiting"] + s["delayed"]}
        quiet = 0 if busy else quiet + 1
        if quiet >= 3:
            break
        if int(time.time()) % 30 < 4:
            print("   pending: " + ", ".join(f"{k}={v}" for k, v in sorted(busy.items())))
        time.sleep(4)
    found, cursor = 0, None
    while True:
        body = {"query": "a photograph", "size": 1000, "filter": {"visibility": {"eq": "timeline"}}}
        if cursor:
            body["cursor"] = cursor
        page = api.post("/search/smart", body)["assets"]
        found += len(page["items"])
        cursor = page.get("nextCursor")
        if not cursor:
            break
    if found != expected:
        raise SystemExit(f"smart search reaches {found} of riley's {expected} assets: the server has not embedded them all")
    print(f"   smart search reaches all {found}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-wait", action="store_true", help="do not wait for the server to index the assets")
    args = parser.parse_args()

    manifest = load_manifest()
    base = manifest["server"]["url"]
    users = manifest["users"]
    if USER not in users:
        raise SystemExit(f"no account {USER!r} in the manifest: run seed.py again (it creates it)")
    api = Api(base, api_key=users[USER]["apiKey"])
    admin = Api(base, api_key=users["owner"]["apiKey"])
    version = api.get("/server/version")
    found = (version["major"], version["minor"], version["patch"])
    if found != EXPECTED_VERSION:
        raise SystemExit(f"server reports v{'.'.join(map(str, found))}, expected v{'.'.join(map(str, EXPECTED_VERSION))}")

    download()
    specs = build(extract())
    upload(api, specs)
    if not args.skip_wait:
        wait_until_searchable(admin, api, len(specs), timeout_min=45)

    try:
        clip_model = admin.get("/admin/config")["machineLearning"]["clip"]["modelName"]
    except ApiError:
        clip_model = None
    manifest["relevance"] = {
        "user": USER,
        "source": "Caltech-101 (CC BY 4.0), https://data.caltech.edu/records/mzrjq-6wc02",
        "clipModel": clip_model,
        "perCategory": PER_CATEGORY,
        "categories": CATEGORIES,
        "assets": [
            {"id": s["id"], "name": s["name"], "category": s["category"], "kind": s["kind"], "durationMs": s["durationMs"]}
            for s in specs
        ],
        "queries": [{"text": text, "relevant": relevant} for text, relevant in QUERIES],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1))
    photos = sum(1 for s in specs if s["kind"] == "photo")
    print(f">> relevance set: {photos} photographs in {len(CATEGORIES)} categories, {len(specs) - photos} videos, {len(QUERIES)} queries")


if __name__ == "__main__":
    main()
