# Skylab test environment: Immich v3.4.2 with partner libraries

A disposable, isolated Immich server seeded with synthetic users, partner shares
and assets. It exists to test the mobile feature "filter search results by
library owner" (own library vs. specific shared partner libraries).

Everything here is dummy data. Never point these scripts at a real server:
`common.py` refuses any URL that is not loopback, and `seed.py` refuses a server
whose admin is not `owner@skylab.test`.

## Isolation

| Thing | Value |
|---|---|
| Colima profile | `immich-test` (4 CPU, 5 GB RAM, 30 GB disk), started with `--activate=false` |
| Docker context | `colima-immich-test` (never the active one; every script passes it explicitly) |
| Compose project | `skylab-immich-test` |
| Containers | `skylab-immich-server`, `skylab-immich-ml`, `skylab-immich-postgres`, `skylab-immich-redis` |
| Volumes | `skylab-immich-test_upload-data`, `skylab-immich-test_db-data`, `skylab-immich-test_model-cache` (named volumes, no host bind mounts) |
| Server URL | `http://127.0.0.1:2283` (API under `/api`) |
| Images | `ghcr.io/immich-app/immich-server:v3.4.2`, `immich-machine-learning:v3.4.2` (pinned in `.env`) |

The port is published on `127.0.0.1` only, which is what the iOS simulator needs.
For a physical device set `IMMICH_HOST_BIND=0.0.0.0` in `.env` and run `./up.sh`
again (not tried here). `IMMICH_HOST_PORT` changes the host port; the scripts
read it from `.env`.

If you run docker by hand, always add the context:
`docker --context colima-immich-test ps`.

Do **not** `export DOCKER_CONTEXT=colima-immich-test` in a shell where you also
run `colima stop --profile immich-test` (or `./down.sh --vm`). `colima stop`
runs `docker context rm --force colima-immich-test`; with that variable set,
docker treats it as the current context and resets the configured active
context to `default`. The scripts pass `--context` explicitly, strip
`DOCKER_CONTEXT` from colima's environment, and on exit check that the active
context is what it was at start (restoring it with a warning if not).
`colima stop` removes the `colima-immich-test` context; `./up.sh` brings it back.

## Commands

```sh
./up.sh              # start Colima profile if needed, start the stack, wait for /api/server/ping
python3 seed.py      # create users, partner shares, assets; wait for jobs; write .state/manifest.json
python3 verify.py    # what does `owner` see? prints results grouped by owner key, exit 1 on failure
./down.sh            # stop + remove containers (data kept)
./down.sh --vm       # same, and stop the Colima VM (frees its RAM)
./reset.sh           # wipe uploads + database, start an empty server (ML model cache kept)
./reset.sh --all     # same, and wipe the ML model cache too
```

After `./reset.sh` run `python3 seed.py` again. User ids, asset ids and API keys
change on every reset, so always read them from the manifest.

`seed.py` needs Pillow and piexif; it creates `.venv/` and re-executes itself
there when they are missing. `verify.py` is standard library only.

A full `seed.py` run on a fresh server takes about 4-5 minutes on this Mac:
uploads and metadata are done within the first minute, the rest is the server
working through smart search (CLIP), OCR and face detection for the 1,307
assets (the very first run also downloads the ML models into `model-cache`). Running it again without a reset is harmless and takes about
30 seconds (same users, same asset ids, uploads come back as `duplicate`).

Files: `docker-compose.yml` + `.env` (stack), `env.sh` (shared by the shell
scripts), `common.py` (API client + constants shared by `seed.py` / `verify.py`),
`requirements.txt`. Generated output lives in `.state/` (manifest and the
generated JPEG/MP4 files), which is gitignored.

`seed.py` options: `--skip-wait` (do not wait for background jobs; filename,
description, city and camera searches work about a minute after upload, smart
search and OCR do not), `--no-videos`, `--drain-timeout MINUTES`.

## Accounts

Password for every account: `skylab-test-password`

| key | email | name | relation to `owner` |
|---|---|---|---|
| owner | owner@skylab.test | Olivia Owner (admin) | the account the app logs in as |
| alex | alex@skylab.test | Alex Partner | shares with owner, owner set `inTimeline=true` (Partner A) |
| blake | blake@skylab.test | Blake Partner | shares with owner, owner set `inTimeline=true` (Partner B) |
| casey | casey@skylab.test | Casey Hidden | shares with owner, `inTimeline=false`: shared but not searchable |
| frankie | frankie@skylab.test | Frankie Outgoing | owner shares WITH frankie; frankie does not share back |
| evan | evan@skylab.test | Evan Stranger | no sharing at all |
| dana | dana@skylab.test | Dana Solo | no partners in either direction; log in as dana for the "no partners" case |

Search as `owner` must return assets of **owner, alex, blake** only.

## Manifest

`.state/manifest.json` (gitignored) is written by `seed.py`:

- `users.<key>`: `id`, `email`, `password`, `apiKey` (all permissions, send as `x-api-key`), `accessToken`
- `partners[]`: `sharedBy`, `sharedWith`, `inTimeline` (as reported by the server to the recipient)
- `assets[]`: `id`, `ownerId`, `owner`, `originalFileName`, `checksum` (base64 SHA-1, same form as the API),
  `checksumSha1Hex`, `set`, `theme`, `takenAt`, `city` (requested), `make`, `model`, `description`, `type`,
  `isFavorite`, `uploadStatus`, and `server{}` with what the server actually stored
  (`fileCreatedAt`, `city`, `state`, `country`, `make`, `model`, `description`, ...)
- `counts`, `features` (did smart search / OCR / reverse geocoding / videos work), `jobsDrained`

## Assets

| set | who | files | notes |
|---|---|---|---|
| `themed` | owner, alex, blake, casey, evan, frankie | 12 JPEG each, 1024x1024 | same 12 themes for everyone |
| `video` | same six | 2 MP4 each, 3 s, 640x360 | `beach-clip-<key>-01.mp4`, `city-clip-<key>-02.mp4` |
| `identical` | owner, alex, blake | 3 JPEG each | byte-identical across the three owners: `shared-duplicate-0N.jpg` |
| `bulk` | owner 1200, alex 5, blake 5 | 64x64 JPEG | `bulk-owner-NNNN.jpg` (2024), `bulk-alex-0N.jpg` (2019), `bulk-blake-0N.jpg` (2018) |
| `solo` | dana | 4 JPEG | first four themes |

Themed file names are `<scene>-<colour>-<shape>-<key>-<NN>.jpg`. Each image shows the
shape, the scene word at the top and a caption strip for OCR at the bottom
(`<CAPTION> <KEY>`, e.g. `INVOICE 4471 ALEX`). The description is
`<terms> owner=<key>`, set through `PUT /assets/{id}`.

| NN | file stem | caption | description terms | favourite |
|---|---|---|---|---|
| 01 | beach-red-circle | INVOICE 4471 | holiday picnic | yes |
| 02 | beach-blue-square | RECEIPT 2093 | holiday picnic | |
| 03 | beach-yellow-star | TICKET 8810 | summer sunset | |
| 04 | mountain-green-triangle | INVOICE 5562 | hiking trip | |
| 05 | mountain-red-circle | PASSPORT 7781 | hiking trip | |
| 06 | city-purple-hexagon | RECEIPT 3345 | city break | |
| 07 | city-orange-diamond | MENU 1207 | birthday dinner | yes |
| 08 | forest-green-square | TICKET 6650 | family picnic | |
| 09 | forest-blue-circle | LABEL 9034 | autumn walk | |
| 10 | garden-pink-heart | INVOICE 2218 | birthday party | |
| 11 | garden-white-cross | NOTICE 4402 | spring flowers | |
| 12 | desert-black-arrow | BOARDING 7193 | road trip | |

Other metadata:

- **Dates**: themed images are spread over 2016-2023 and interleave across owners;
  videos 2020-2023; identical set May 2021. EXIF carries `OffsetTimeOriginal=+00:00`,
  so `fileCreatedAt` on the server equals `takenAt` in the manifest.
- **Cameras** (EXIF Make / Model, 4 themed images each per owner): `Canon` / `EOS R5`,
  `Apple` / `iPhone 15 Pro`, `SONY` / `ILCE-7M4`. Bulk images and videos have none.
- **GPS**: 8 of the 12 themed images per owner, 2 per city. The server resolves them to
  `London` (England, United Kingdom), `Paris` (Île-de-France, France),
  `New York City` (New York, United States; requested as "New York"), `Tokyo` (Tokyo, Japan).
- **Descriptions**: `picnic` is in themes 01, 02, 08 and in video 01 (`holiday picnic video owner=<key>`);
  identical set `shared duplicate owner=<key>`; bulk `bulk filler owner=<key>`.
- **Favourites**: themes 01 and 07 for every owner, set by the uploader. The flag lives on the
  asset, so `isFavorite: true` searched as owner also returns alex's and blake's favourites
  (owner 2, alex 2, blake 2).
- **Matching**: `originalFileName` and `description` are case-insensitive substring matches;
  `city`, `make` and `model` are exact and case-sensitive (`city: "New York"` returns nothing,
  `"New York City"` does).

What `owner` should get (page size 1000 unless noted):

| query | owner | alex | blake |
|---|---|---|---|
| `originalFileName: "beach"` | 4 | 4 | 4 |
| `originalFileName: "bulk"` page 1 | 1000 | 0 | 0 |
| `originalFileName: "bulk"` page 2 | 200 | 5 | 5 |
| `originalFileName: "shared-duplicate"` | 3 | 3 | 3 |
| `description: "picnic"` | 4 | 4 | 4 |
| `city: "Paris"` | 3 | 3 | 3 |
| `make: "Canon", model: "EOS R5"` | 5 | 5 | 5 |

## Verified state (2026-12-01, after `./reset.sh` + `seed.py` + `verify.py`)

All default server settings; nothing in the system config was changed. No failed jobs.

- **Smart search (CLIP `ViT-B-32__openai`)**: works. `query: "red circle"` returns every visible
  asset ranked by similarity (it never runs out: page 3 still has `nextPage=4`), so the 64x64
  bulk swatches are interleaved with the themed images. The six `*red-circle*` files visible to
  owner rank 1 (alex), 2 (owner), 11 (blake), 14 (owner), 36 (alex), 70 (blake). First hit per
  owner: alex rank 1, owner rank 2, blake rank 6 (`bulk-blake-01.jpg`). Per page of 100:
  page 1 owner 90 / alex 5 / blake 5, page 2 95 / 2 / 3, page 3 97 / 1 / 2.
- **OCR (`PP-OCRv5_mobile`)**: works. Both text lines of a themed image are recognised
  (`BEACH`, `INVOICE 4471 OWNER`). `ocr: "INVOICE"` as owner returns owner 3, alex 3, blake 3;
  `ocr: "ALEX"` returns alex 12.
- **Reverse geocoding**: works, all 58 GPS-tagged assets got a city.
- **Videos**: work, 12 uploaded (`type: "VIDEO"` as owner returns owner 2, alex 2, blake 2).
- **Dates / descriptions / checksums**: all 1,307 assets match what was requested.
- `verify.py`: all checks pass; casey, frankie, evan and dana never appear for owner.

## API notes for v3.4.2 (things that differ from older Immich)

- `POST /assets` (multipart): required fields are only `assetData`, `fileCreatedAt`, `fileModifiedAt`.
  `deviceAssetId` / `deviceId` are no longer in the DTO (still tolerated if sent). Returns
  `201 {id, status: "created"}` or `200 {id, status: "duplicate"}` (duplicate = same owner + same SHA-1).
- `POST /api-keys` body `{name, permissions: ["all"]}`; the key is in the top-level `secret` field.
- `POST /partners` body `{sharedWithId}` (called by the sharer). `POST /partners/{id}` still exists but is deprecated.
- `PUT /partners/{sharerId}` body `{inTimeline}` is called by the **recipient**.
- `GET /partners?direction=shared-with` = users sharing with me; `direction=shared-by` = users I share with.
- Job status: `GET /queues` (admin) returns `[{name, isPaused, statistics{active, waiting, delayed, paused, failed, completed}}]`.
  `GET /jobs` is the legacy shape.
- `POST /search/metadata` and `POST /search/smart`: the flat filter fields and `page` are marked deprecated
  since v3.2.0 (replaced by `filter{}` / `cursor` / `orderBy`) but still work, and are what the mobile app sends.
  Responses carry `assets.items[].ownerId`, `assets.nextPage` (string or null) and `assets.nextCursor`.
- Metadata search orders by `fileCreatedAt` descending, then `id`.
- `PUT /assets` (bulk) accepts `description`, used here for the bulk set.
