# Skylab test environment: Immich v4.0.1 with partner libraries

A disposable, isolated Immich server seeded with synthetic users, partner shares
and assets. It exists to test the mobile feature "filter search results by
library owner" (own library vs. specific shared partner libraries). An optional
second data set, the [extras](#extras-library-choice-saved-searches-advanced-filters),
adds what the app-wide library choice, saved searches and advanced filters need,
together with a ground-truth file that says what each filter must find. A third
one, the [saved set](#saved-searches-in-albums-with-sorting), adds videos of
different lengths, pictures of different sizes and three albums for saved
searches that are restricted to albums and sorted, with the expected results in
order. A fourth, the [labelled photographs](#labelled-photographs-for-search-relevance),
is an account of its own with real photographs of known subjects, for measuring
how well a smart search separates what fits from what does not. A fifth,
[large libraries](#large-libraries-sl-006), is made on demand: 10,000 to 250,000 assets in
five accounts, for seeing what the app does with a library of that size.

Everything here is dummy data. Never point these scripts at a real server:
`common.py` refuses any URL that is not loopback, and `seed.py` refuses a server
whose admin is not `owner@skylab.test`.

## Large libraries (SL-006)

`big-library.py` gives the server a library of 10,000 to 250,000 assets, to see what the app
does with one. Run it on a seeded server (it borrows the files of the photographs that
`seed_realworld.py` and `seed_relevance.py` uploaded).

```sh
python3 big-library.py up 150k      # 10k, 50k, 100k, 150k, 250k, or any number (2k, 30000); about 20 seconds
python3 big-library.py status
python3 big-library.py grow 150k 2000 | touch 150k 3000 | remove 150k 500   # changes, for an incremental sync
python3 big-library.py down 150k    # or `down all`
```

| Account | Share | What it is |
|---|---|---|
| `big150k@skylab.test` | 60 % | The account to sign in to (password as every test account) |
| `big150k-a`, `-b` | 20 %, 12 % | Partners shown in the timeline (the account also shares its own library with `-a`) |
| `big150k-c` | 6 % | A partner not shown in the timeline |
| `big150k-x` | 2 % | No partner: seen through an album that `-a` shares |

An asset is a full set of rows (asset, EXIF, thumbnail and preview files, album memberships,
faces, text in pictures, stacks) with the files of a real upload. Dates run over sixteen years
in events; 6 % videos, 3 % archived, a few in the bin, 2 % without EXIF, a third without a
position; albums of up to 20,000 and several hundred small ones; memories.

**The files are borrowed.** Never delete one of these assets through the API or the web
interface: the server would delete the file of the photograph it was borrowed from. `remove`
and `down` delete rows only.

The probe (`mobile/integration_test/skylab/big_library_probe_test.dart`) runs the real app
against such a library:

```sh
python3 count-proxy.py &            # 127.0.0.1:2290: counts requests and how many were under way at once
python3 big-control.py &            # 127.0.0.1:2292: changes the library when the probe asks
./big-probe.sh 150k <simulator id>                       # first sync, starts, scrolling, jumps, changes
./big-probe.sh 150k <simulator id> first,start,soak      # thirty rounds of long use instead
./big-probe.sh 150k <simulator id> first <other checkout>/mobile   # the same probe on another checkout (upstream)
SKYLAB_BIG_PROFILE=1 ./big-probe.sh 150k <simulator id> first     # what the main isolate spent the sync on
SKYLAB_BIG_SLOW=1 ./big-probe.sh 150k <simulator id> first        # the app on the Mac's efficiency cores only
./big-locate.sh 150k <simulator id>                      # SL-007: "View in timeline" from newest to oldest, and a partner outside the timeline
```

`count-proxy.py` also answers `GET /__outage?seconds=20`: for that long every connection to
the server is dropped (`performance_ui_test.dart` uses it). Results and what they mean:
`docs/skylab/large-library.md`.

## Isolation

| Thing | Value |
|---|---|
| Colima profile | `immich-test` (4 CPU, 5 GB RAM, 30 GB disk), started with `--activate=false` |
| Docker context | `colima-immich-test` (never the active one; every script passes it explicitly) |
| Compose project | `skylab-immich-test` |
| Containers | `skylab-immich-server`, `skylab-immich-ml`, `skylab-immich-postgres`, `skylab-immich-redis` |
| Volumes | `skylab-immich-test_upload-data`, `skylab-immich-test_db-data`, `skylab-immich-test_model-cache` (named volumes, no host bind mounts) |
| Server URL | `http://127.0.0.1:2283` (API under `/api`) |
| Images | `ghcr.io/immich-app/immich-server:v4.0.1`, `immich-machine-learning:v4.0.1` (pinned in `.env`), Postgres 19 with VectorChord 1.5.0 |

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
python3 seed_extras.py   # after seed.py: add the `adv_` assets, albums, stack, ratings ...; adds `extras` to the manifest
python3 seed_saved.py    # after seed_extras.py: add the `sav_` videos, pictures and albums; adds `saved` to the manifest
python3 -I -u seed_relevance.py  # after seed_saved.py: the labelled photographs (downloads 137 MB once); adds `relevance` to the manifest
.venv/bin/python -I -u seed_realworld.py   # after seed_relevance.py: four libraries of everyday photographs (downloads 1.5 GB once, uploads 12,000 assets, about 15 minutes); writes .state/realworld.json
python3 -I judge_realworld.py    # the answers of the test searches, for relevance_quality_test.dart; writes .state/realworld-judged.json
python3 big-index.py up|down|status   # the search index of a 107,000-asset library, and back (about two minutes each way)
python3 delay-proxy.py --delay-ms 60 [--kbps 4000]   # the server from further away: 127.0.0.1:2291
python3 clip-model.py [MODEL]    # search with another CLIP model and embed everything again (about 45 minutes with the everyday photographs); without MODEL: back to the usual one
python3 expectations.py  # after seed_saved.py: read the server, write .state/expectations.json, print the case tables
python3 e2e-defines.py > .state/e2e-defines.json   # values for the simulator tests (--dart-define-from-file)
python3 count-proxy.py   # optional: 127.0.0.1:2290 -> 2283, counts the app's requests (GET /__count); see docs/skylab/performance.md
./ui-tests.sh        # the simulator tests of the real app, one at a time (see ui-tests.sh for single tests)
./rehearse.sh up vX.Y.Z  # a newer Immich on a COPY of the data (stop the test server first); `down`, `drop`
./down.sh            # stop + remove containers (data kept)
./down.sh --vm       # same, and stop the Colima VM (frees its RAM)
./reset.sh           # wipe uploads + database, start an empty server (ML model cache kept)
./reset.sh --all     # same, and wipe the ML model cache too
```

`e2e-defines.py` also writes `SKYLAB_E2E_ALEX_API_KEY`: an API key of the test server's partner
account, for the simulator test in which somebody else stops sharing an album
(`mobile/integration_test/skylab/saved_search_ui_test.dart`). That test changes albums on the
server (adds and removes a video, renames an album, creates and deletes two throwaway albums) and
puts everything back; run `python3 expectations.py` again after a run that was interrupted.

After `./reset.sh` run `python3 seed.py` again. User ids, asset ids and API keys
change on every reset, so always read them from the manifest.

The full order is `seed.py`, `seed_extras.py`, `seed_saved.py`, `seed_relevance.py`,
`expectations.py`, `e2e-defines.py`. `seed.py` rewrites the manifest without the
`extras`, `saved` and `relevance` keys, so run the other three after it every time
(about 15 seconds each when nothing is new). Run `expectations.py` again whenever the
server's data may have changed (a test that creates an album, for example) and on
every new day: three of its cases depend on today's date. On a new day run
`seed_extras.py` first: it moves the extras' relative dates.

`seed.py`, `seed_extras.py` and `seed_saved.py` need Pillow and piexif; they create
`.venv/` and re-execute themselves there when they are missing. `verify.py`,
`expectations.py` and `e2e-defines.py` are standard library only.

A full `seed.py` run on a fresh server takes about 4-5 minutes on this Mac:
uploads and metadata are done within the first minute, the rest is the server
working through smart search (CLIP), OCR and face detection for the 1,307
assets (the very first run also downloads the ML models into `model-cache`). Running it again without a reset is harmless and takes about
30 seconds (same users, same asset ids, uploads come back as `duplicate`).

Files: `docker-compose.yml` + `.env` (stack), `env.sh` (shared by the shell
scripts), `common.py` (API client + constants shared by the Python scripts),
`seed_extras.py` + `expectations.py` (the extras, see below), `seed_saved.py`
(the saved set, see below), `e2e-defines.py`, `requirements.txt`. Generated output lives in `.state/` (manifest,
`expectations.json`, `e2e-defines.json` and the generated image and video
files), which is gitignored.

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
| evan | evan@skylab.test | Evan Stranger | no partner sharing at all; after `seed_saved.py` a member of owner's `sav album videos` |
| dana | dana@skylab.test | Dana Solo | no partners in either direction; log in as dana for the "no partners" case |
| riley | riley@skylab.test | Riley Relevance | no partners; holds the labelled photographs of `seed_relevance.py` and nothing else |
| morgan, val, nico, toni | …@skylab.test | Morgan Mixed, Val Validation, Nico Nearly, Toni Trains | none with `owner`; the everyday photographs of `seed_realworld.py` (val shares with morgan). Kept in `.state/realworld.json`, not in the manifest |
| filler | filler@skylab.test | Filler Rows | none; exists only while `big-index.py up` is in force, and holds rows without files |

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
- `extras` (written by `seed_extras.py`, absent until it has run): `assets[]` with `id`, `owner`, `ownerId`,
  `originalFileName`, `intended{}` (what the file was made to be and what was done to it through the API),
  `server{}` (what the server stored) and `serverDiffersFromIntended[]`; plus `albums[]`, `stacks[]`,
  `livePhotos[]`, `relativeDates{}`, `referenceDay`, `cameras`, `lenses`, `descriptionWord`, `radius`, `guards`.
  The extras are deliberately **not** in `assets[]` or `counts`: older tests compare search results with those.
- `saved` (written by `seed_saved.py`, absent until it has run): `albumIds{videos, mixed, shared}`,
  `assetIds{<file name>: id}`, `nonPartnerMember{user, userId, name}`, `albums{<key>: id, name, owner, sharedWith[],
  assetIds[], assetNames[]}`, `assets[]` (like the extras': `intended{}`, `server{}`, `serverDiffersFromIntended[]`),
  `uploadOrder[]`, `guards`, `checkedOnServer{}` (what the script asked the server at the end). Not in `assets[]`
  or `counts` either.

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
  (owner 2, alex 2, blake 2; the extras add three more for owner in the timeline and none for alex or blake).
  The asset itself always comes back with `isFavorite: false` for anyone but its owner.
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

## Extras: library choice, saved searches, advanced filters

`seed_extras.py` adds 63 assets for owner, alex, blake and casey. Every file name
starts with `adv_` followed by the owner's tag (`ow`, `ax`, `bk`, `cy`) and a
number; the same code is printed on the picture (`ADV OW-15`). The script is
idempotent: files are recognised by checksum, and API-side state is only written
where the server does not have it yet. The catalogue is the `catalogue()`
function; `python3 seed_extras.py --dry-run` prints it with file sizes.

| who | files | notes |
|---|---|---|
| owner | 35 | 32 in the timeline (28 photos, 4 videos), 1 archived, 1 in the trash, 1 hidden (the Live Photo's motion video) |
| alex | 12 | 10 photos, 2 videos |
| blake | 8 | 7 photos, 1 video |
| casey | 8 | 6 photos, 2 videos; synced to owner's app but never returned by the server's search |

What is in it:

- **Formats**: `.jpg`, `.jpeg`, `.png`, `.webp`, `.tif` (uncompressed) and `.mp4` of 2, 4, 8 and 20 seconds.
- **Dimensions**: 640x480 up to 4032x3024 and 3024x4032 (12 MP), 3000x3000 (9 MP), squares, 16:9, 21:9 and
  9:16; one photo that is portrait only through its EXIF orientation; portrait videos.
- **File size**: 4 kB to 6.5 MB, independent of the pixel count (a 0.3 MP PNG of noise is 0.9 MB, a 12 MP
  gradient is 0.2 MB). Nothing lies between 100,000 and 102,400 bytes or between 1,000,000 and 1,048,576 bytes.
- **EXIF**: `Apple / iPhone 15 Pro`, `SONY / ILCE-7M4`, `Canon / EOS R5` (casey only), `Canon / EOS R6` and
  `FUJIFILM / X-T5`; lenses `FE 24-70mm F2.8 GM II` and `XF 23mm F1.4 R LM WR`; ISO 100 / 800 / 6400, f/1.8 / 4 / 11,
  24 / 50 / 200 mm, 1/1000 s / 1/60 s / 2 s. Some assets have everything, some a camera only, some nothing at
  all (PNG, WEBP and stripped JPEG).
- **GPS**: London, New York and Tokyo (Paris for casey only), no position on most; around Tokyo one asset
  1.5 km and one 3 km from the city point and one 12 km away (resolved as `Sumiyoshi`), one 10 km north of
  London (`Wood Green`), one 2 km from New York; one video with a QuickTime location.
- **Screenshot-like**: `adv_Screenshot_<date>_<tag>_NN.png`, plain PNG files without camera data, a PNG *with*
  camera data, and a JPEG with camera data whose name contains `screenshot`.
- **Dates**: 2015 to this week, the last and first hours of several years, one photo whose local date (1 January 2024, UTC+9)
  is not its UTC date, and dates relative to the day the script runs: 2, 3, 4, 5, 12, 20, 25 and 45 days
  ago and "on this day" 3 to 6 years ago. Relative dates are not written into the files; on a later day
  `seed_extras.py` moves them through the API (`extras.relativeDates` in the manifest has the actual dates).
- **Set through the API**: descriptions (words `lantern`, `quartz`, `harbour`; most extras have none),
  ratings 1 to 5 on owner's assets (plus two of alex's, one of blake's, one of casey's), favourites (owner 4,
  casey 1), one archived and one trashed asset, a stack of three, a Live Photo, a cropped (edited) photo, and
  the albums `adv album A` and `adv album B` (owner's; A holds one asset of alex), `adv album shared`
  (alex's, shared with owner) and `adv album private` (alex's, invisible to owner).
  Ratings are switched on in owner's preferences: the only setting the script changes.

Assets that are awkward on purpose carry an `edge` value in the manifest and in the expectations:
`exif-orientation`, `local-date-differs-from-utc`, `edited`, `video-local-time-from-gps`.

**What the extras stay away from.** The older checks (`verify.py`, `mobile/test/skylab/e2e`, the simulator
tests) compare search results with `assets[]` in the manifest, so the extras add no hit to any of their
queries: no `beach`, `bulk`, `shared-duplicate` or user name in a file name, none of the old description
words, no asset in Paris and no `Canon / EOS R5` for owner, alex or blake, and for alex also nothing taken
in 2019, no favourite and at most 12 assets. `seed_extras.py` refuses a catalogue that breaks these rules
(`GUARDS`) and checks them again against what the server stored. After `seed_extras.py`, `verify.py` prints
exactly what it printed before. The timeline counts in `e2e-defines.json` do change: regenerate that file.

### Expectations

`expectations.py` reads every asset owner's app can sync (owner's, alex's, blake's and casey's, each asked
with its owner's API key), the albums owner can see, the stacks and the partner list, and writes
`.state/expectations.json`:

- `assets`: one record of server facts per asset id (plus a few values derived from them);
- `owners`, `timelinePartners`, `ownerSets`, `albums`, `stacks`, `stackChildIds`;
- `cases`: 67 named filter cases, each computed for five sets of libraries (`owner`, `alex`, `owner+alex`,
  `timeline` = owner + partners shown in the timeline, `casey`), with the filter as a small JSON object and
  the `expectedIds`.

The file format, the filter format and the rules (inclusive bounds, a missing value never matches, "taken"
means the calendar date of `localDateTime`, stacks are not collapsed, favourites as owner sees them) are in
the header of `expectations.py`; every case's `description` states its own assumptions. The expected ids are
computed in plain Python from the server's data, never from the app's code. The script prints the case
table and exits with 1 when a case finds nothing in any library set, or when its results disagree with the
server: the timeline counts of each library (also with stacks collapsed, the archive and the trash), and the
server's own search for the filters the server also has (type, make, model, lens, place, rating,
description, file name, Live Photo).

`e2e-defines.py` passes the file's absolute path to the simulator tests as `SKYLAB_E2E_EXPECTATIONS`.

## Saved searches in albums, with sorting

`seed_saved.py` adds 19 assets whose file names start with `sav_` (tags `ow`, `ax`, `BK`, `ev`) and three
albums. It is idempotent like `seed_extras.py`; `python3 seed_saved.py --dry-run` prints the catalogue with
sizes, dates and albums. The catalogue is the `catalogue()` function.

| file | who | what | taken (UTC) | albums |
|---|---|---|---|---|
| `sav_ow_v2_22s.mp4` | owner | 22 s, 320x180 | 2012-03-04 | videos, mixed |
| `sav_ax_v2_17s.mp4` | alex | 17 s, 320x240 | 2022-08-19 | videos, shared |
| `sav_ow_v4_14s.mp4` | owner | 14 s, 426x240 | 2025-02-11 | videos |
| `sav_BK_v1_11s.mp4` | blake | 11 s, 240x426 | 2017-10-23 | videos, shared |
| `sav_ow_v1_8s.mp4` | owner | 8 s, 480x270 | 2020-04-27 | videos, mixed |
| `sav_ev_v1_6s.mp4` | evan | 6 s, 640x360 | 2023-06-18 | videos |
| `sav_ax_v1_4s.mp4` | alex | 4 s, 256x144 | 2018-01-16 | videos, shared |
| `sav_ow_v5_3s.mp4` | owner | 3 s, 320x180 | 2024-03-09 | videos, mixed |
| `sav_ow_v3_2s.mp4` | owner | 2 s, 480x270 | 2026-05-21 | videos |
| `sav_ow_p1_red_circle.jpg` | owner | 1600x1200, 60 kB | 2022-07-01 16:00 (2 July at UTC+9) | mixed |
| `sav_ow_p2_blue_square.jpg` | owner | 1280x960, 25 kB | 2022-07-01 20:00 | mixed |
| `sav_ow_p3_red_circle.webp` | owner | 900x900, 9 kB | 2022-07-01 09:00 | mixed |
| `sav_ow_p4_blue_square.tif` | owner | 600x450, 810 kB | 2019-05-05 | videos |
| `sav_ow_p5_red_circle.jpeg` | owner | 2048x1536, 115 kB | 2016-09-12 | none |
| `sav_ow_p6_blue_square.webp` | owner | 1000x750, 2 kB | 2025-08-30 | none |
| `sav_ax_p1_red_circle.jpg` | alex | 1200x900, 31 kB | 2021-03-17 | shared, videos |
| `sav_ax_p2_blue_square.tif` | alex | 1100x1100, 3.6 MB | 2023-11-02 | shared |
| `sav_BK_p1_blue_square.jpg` | blake | 1920x1080, 45 kB | 2018-10-07 | shared |
| `sav_BK_p2_red_circle.webp` | blake | 720x720, 7 kB | 2024-06-21 | shared |

- **Videos**: nine durations, each at least a second from the next. The longest is owner's and is the oldest
  asset on the server, so it is first in "longest first" and last in a newest-first listing of owner's
  1,260 assets; the shortest is owner's and the newest of the nine. The dates in between do not follow the
  durations. Some videos share a pixel count (a landscape and a portrait one among them).
- **Pictures**: ten pixel counts and ten clearly different file sizes that do not follow the pixel counts.
  A red circle or a blue square on plain white and nothing else, for smart search inside an album.
- **Albums**: `sav album videos` (owner's; alex is a viewer, evan an editor) holds all nine videos, of four
  owners, and two pictures. `sav album mixed` (owner's, not shared) holds three of owner's videos that are
  also in the videos album and three pictures that are in no other album. `sav album shared` (alex's; owner
  is a viewer, blake an editor) holds every `sav_` asset of alex and blake. Two of owner's pictures are in
  no album.
- **evan** is the member who is no partner of owner: no partner share in either direction (frankie receives
  owner's library; dana's assets are counted by `verify.py`). His video can only be added by himself, which
  is why he is an editor; the same goes for blake's assets in alex's album.
- **Made awkward on purpose**: blake's tag is upper case (`sav_BK_`), so a name order that looks at case
  differs from the case-insensitive one. `sav_ow_p1` is newer than `sav_ow_p2` by calendar day (UTC+9) and
  older by instant. Every file has a `fileModifiedAt` of its own (the upload's modified time), and the files
  are uploaded one at a time in an order that follows neither date, duration nor name, so "uploaded" and
  "modified" are orders of their own.

**What the saved set stays away from.** No `sav_` asset has a description, a rating, a favourite flag, a
position or camera data; none is a PNG; no file name contains a word the older checks search for (`GUARDS`
in `seed_saved.py`, which takes over those of `seed_extras.py` and adds `adv`, `lantern`, `quartz` and
`harbour`); alex gets nothing taken in 2019; no video is 1 or 5 seconds long and no file is close to 100 kB
or 1 MB. The script checks all of this against what the server stored, and also that the first 200 smart
results for `red circle` still hold fewer of alex's assets than `assets[]` lists for alex (an older test
needs that). What does change: the 67 older cases of `expectations.py` are computed from the server, so the
generic ones (`all`, `type-video`, `in-any-album`, `no-camera` ...) gain the `sav_` assets that match them;
`uploaded-recently` is about the day of the newest upload and therefore about the `sav_` assets alone once
they are the newest; the timeline counts in `e2e-defines.json` grow (regenerate it); and `verify.py` still
passes every check, but the smart-search ranks it prints are different, because the new red circles are
the best matches for `red circle`.

`seed_saved.py` waits for every job queue except `notifications`: sharing an album queues e-mail jobs that
the server holds back for several minutes and that change no asset. A `seed_extras.py` or `seed.py` run
started within those minutes waits for them.

### `saved` in expectations.json

`expectations.py` finds the three albums by name, the non-partner member by comparing the album's users
with owner's partner lists, and writes under the top-level key `saved`:

- `albums.{videos,mixed,shared}`: `id`, `name`, `ownerId`, `ownerKey`, `users[]`, `assetIds[]`;
- `nonPartnerMember`: `userId`, `name`, `key`, `assetIds[]`;
- `assets`: the facts of the 19 `sav_` assets by id, evan's video included (it is not in the top-level
  `assets`, which holds the libraries owner's app syncs), with the values the sort orders use;
- `sorts`: the sixteen sort names;
- `cases`: 50 cases `{name, what, ownerSet, ownerIds, filter, sort, expectedCount, expectedIds}`, where
  `expectedIds` is the complete result in order. `filter` is the filter format of the older cases plus
  `albumsAny` and `albumsNone` (lists of album ids). `ownerSet` is one of the older owner sets or
  `album-members`: every asset in the chosen albums whoever owns it (`ownerIds` is `null`);
- `smart`: `query` (`red circle`), `albumKey` (`mixed`), `albumId`, `circleIds`, `squareIds`, and the same for
  the other two albums in `otherAlbums`. No ranking is expected: a smart search inside the album must return
  every circle before every square, which the script checks on the server on every run;
- `serverBehaviour`: what the server answered to searches with `albumIds` on this run.

The sort orders and their rules (an asset without the value comes last in both directions, a picture has
no duration, ties go by capture instant newest first and then by id, "taken" goes by the calendar day of
`localDateTime`) are in the header of `expectations.py`. The cases cover: the videos of the videos album
by duration for everybody in it and for `owner`, `alex`, `owner+alex` and `timeline`; a shortest and a
longest duration; two albums at once (an asset in either counts) by file size, pixels, date and name; in
one album and not in another; outside an album and in no album; alex's shared album (empty for `owner`
alone); every video and every asset of owner by duration without any album; and the remaining orders.
The script exits with 1, and lists the reason in `problems`, when the data is not what `seed_saved.py`
makes, when the server's own search with `albumIds` disagrees, or when a circle does not rank before a square.

## Labelled photographs for search relevance

`seed_relevance.py` gives the account `riley` real photographs whose subject is known, so
that "how many of the results show what was searched for" has an answer
(SL-005, `docs/skylab/search-relevance.md`).

- **Source**: Caltech-101 (Fei-Fei, Fergus, Perona; CC BY 4.0), downloaded once (137 MB) to
  `.state/datasets/caltech-101/`, which is not committed. Only regular `.jpg` members of the
  archive are extracted; run the script with `python3 -I`.
- **What is uploaded**: 30 photographs of each of 36 categories as `rel_<category>_<nnn>.jpg`
  (1,080 photographs), and 17 videos `rel_video_<category>_<seconds>s.mp4`, each a still of a
  category shown for a known time (rendered by the server container's ffmpeg): motorbikes for
  30 s, 2 min and 10 min; aeroplanes for 40 s, 5 min and 25 min; an hour of a grand piano, 45
  minutes of a stop sign, 40 minutes of a ketch, and others between 20 s and 30 min.
- **Searches**: 23 texts with the categories that answer them, and four texts the library has
  nothing for ("a wedding cake", "a snowy mountain", "a red double-decker bus", "a christmas
  tree").
- **In the manifest**: `relevance` = `{user, source, clipModel, perCategory, categories,
  assets: [{id, name, category, kind, durationMs}], queries: [{text, relevant}]}`.
  `e2e-defines.py` writes the assets to `.state/relevance.json` for the simulator test.
- **The CLIP model** is `ViT-B-32__openai` (`common.CLIP_MODEL`, set by `seed.py`).
  `clip-model.py 'ViT-B-16-SigLIP2__webli'` makes the server search with another one and
  embeds everything again; the script waits ten seconds after changing the model, because a
  job started while the server rebuilds its vector table fails on a deadlock and leaves the
  table empty, and restarts the server container at the end, because its database connections
  keep plans for vectors of the old size (a search by picture then fails with HTTP 500, "cached
  plan must not change result type"). No other test should run meanwhile. Run it once more without an argument
  afterwards: the other tests are written for the usual model.
- **Used by**: `mobile/test/skylab/e2e/relevance_server_test.dart` (the reported fault, precision
  and recall of every preset, search by picture, what it costs) and
  `mobile/integration_test/skylab/relevance_ui_test.dart` (the same case through the app).

## Everyday photographs for search relevance

The labelled photographs above are clean pictures of one thing each. A relevance rule chosen
on them returned nothing for most searches of a real library (release 4.0.1-002). These are
what a library holds: several things in a picture, clutter, people everywhere, bad light,
bursts of nearly the same picture, screenshots, videos.

- **`seed_realworld.py`** (run with `.venv/bin/python -I`: it draws pictures with Pillow and
  reads archives from the internet). Four accounts, 11,943 assets:

  | account | what | assets |
  |---|---|---|
  | morgan | COCO val2017: everyday scenes, 80 kinds of object marked with their outlines, five sentences per picture. **What the settings are chosen on.** Three albums: `rw small album` (25), `rw large album` (1,500), `rw mostly cats` (180) | 5,000 |
  | val | Pascal VOC 2007 test: 20 kinds of object marked with boxes. **Never used for choosing anything.** Shares its library with morgan | 4,952 |
  | nico | Made from COCO: 700 photographs as they are, 40 scenes nine times over (bursts), 200 in bad light, 240 screenshots, documents and receipts drawn by the script, 40 videos of 5 s to 15 min | 1,540 |
  | toni | A library about one thing: every COCO photograph of a train, a bus or an aeroplane, and a hundred others | 451 |

  The archives (0.8 GB, 0.25 GB, 0.45 GB) are downloaded once to `.state/datasets/` and are
  not committed; COCO's annotations are CC BY 4.0, the photographs are Flickr's under their own
  licences, and nothing of either leaves the test server. While it uploads, the script turns
  face detection, text recognition and duplicate detection off (they take most of the time of
  indexing and are not what the data is for) and puts the settings back afterwards. Running
  it again uploads only what is missing.
- **`realworld_queries.py`**: 86 search texts for COCO libraries, 4 for the drawn pictures,
  29 for Pascal VOC, each with the rule that judges a picture: *yes* (the thing is marked and
  takes enough of the picture, or two of the five sentences say so), *maybe* (marked but tiny,
  or one sentence: neither a right nor a wrong result) or *no*. Each search is in one of two
  halves, **calibration** (the settings were chosen on these) or **validation** (they are only
  checked on these); val and riley are validation as a whole. Kinds: one thing, broad
  ("food", "people", "at night"), specific ("a dog catching a frisbee") and nothing of the
  kind in the library ("a submarine").
- **`judge_realworld.py`** writes the answers of every search of every account to
  `.state/realworld-judged.json`, which
  `mobile/test/skylab/e2e/relevance_quality_test.dart` reads: it runs each search through the
  app's engine at every named strictness, and through the engine of release 4.0.1-002 beside
  it, and prints precision, recall, how many searches with answers came back empty, requests
  and time. `SKYLAB_E2E_ACCOUNTS=morgan,val` limits it; `SKYLAB_E2E_VIA=http://127.0.0.1:2291`
  sends it through `delay-proxy.py`.
- **`big-index.py up`** makes the server's search index the one of a large library. Immich
  keeps one vector index for every account of a server; from 128,000 embedded assets on it
  builds it with 256 lists or more and looks at an eighth of them per search, so that a
  search reaches only the part of the library nearest to it. The script adds 93,000 rows that
  stand for assets of an account of their own (no files; each with the embedding of a real
  asset moved a little), builds the index with 256 lists and restarts the server, which then
  searches 32 of them, exactly as with a real library of that size. The labelled accounts
  hold what they held; what changes is how much of a search the server's ranking reaches
  (about a sixth). **`big-index.py down` before anything else is tested**, and before
  `clip-model.py`: the other tests expect a ranking of everything, and the filler rows have no
  files to embed again.
- **`delay-proxy.py`** forwards to the test server with every piece of data held back for a
  time in each direction, and optionally at a limited rate: what a search costs on a network
  instead of on the same Mac.
- **`dump_distances.py`** records the true distance of every labelled asset to every test
  search (the server's own embedding of the text, and the database's own distance), in
  `.state/distances-<model>.json`. For looking at what the distances of a search really are
  when a rule is thought about; the app can ask for none of it.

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

### Extras (2026-12-04, on the same server, after `seed.py` + `seed_extras.py` + `expectations.py`)

- All 63 extras were stored exactly as the catalogue asks (`extras.serverDiffersFromIntended` is empty), no
  failed jobs. A second `seed_extras.py` run uploads nothing and changes nothing.
- `verify.py` prints the same output as before the extras, smart-search ranks included; none of the extras is
  among the first 200 results for `red circle`.
- `expectations.py`: 67 cases for 5 library sets, none empty everywhere; its results agree with the server's
  timeline counts for all four libraries and with the server's own search for the 14 filters the server also has.
- Moving the relative dates was tried with `seed_extras.py --today 2026-12-10` and back.

### Saved set (2026-12-09, on the same server, after `seed_extras.py` + `seed_saved.py` + `expectations.py`)

- All 19 files were stored as the catalogue asks (`saved.serverDiffersFromIntended` is empty), no failed
  jobs; the server let evan add his video to owner's album and blake add his assets to alex's. A second
  `seed_saved.py` run uploads nothing and changes nothing, and so does `seed_extras.py` after it.
- `expectations.py`: 67 older cases and 50 saved cases, `problems` empty. The older cases changed only by
  the `sav_` assets that match them, except `uploaded-recently` (see above) and the cases that follow the
  day (`on-this-day`, `taken-december` through a relative date).
- Smart search for `red circle` as owner inside an album: `mixed` returns circle, circle, square, then the
  three videos; `shared` circle, circle, square, square, then the videos; `videos` alex's circle, a video,
  owner's square, then the other videos, without evan's.
- `verify.py`: all checks pass and everything but the smart-search part prints as before. For `red circle`
  the five `sav_` red circles are now results 1 to 5 (blake, alex, owner, owner, owner), the six older
  `*red-circle*` files moved from ranks 1, 2, 11, 14, 36, 70 to 6, 7, 16, 19, 41, 75, and page 1 holds
  owner 88 / alex 6 / blake 6. The first 200 results hold 8 assets of alex (the older e2e test needs fewer than 22)
  and no blue square.
- `e2e-defines.json`: timeline 1329, owner 1258, alex 38, blake 33.

## API notes written for v3.4.2 (things that differ from older Immich)

What Immich v4 changed for the app is in `docs/skylab/upstream-maintenance.md` and
`docs/skylab/search-relevance.md` (the structured smart-search request and its cursor).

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

Found while building the extras (2026-12-04):

- `PUT /assets/{id}`: `rating` (1-5, `null` clears it) is stored whether or not `ratings.enabled` is set in the
  user's preferences (`PUT /users/me/preferences {"ratings": {"enabled": true}}`); the preference only matters to
  the clients. `visibility: "archive"` archives, `dateTimeOriginal` moves the taken date, `livePhotoVideoId`
  links a video of the same user as the motion part and sets that video to `hidden`.
- `PUT /assets/{id}/edits` body `{edits: [{action: "crop", parameters: {x, y, width, height}}]}` (also `rotate`,
  `mirror`) sets `isEdited` and changes the asset's `width` / `height`; `exifImageWidth/Height` keep the original.
- `POST /stacks {assetIds}`: the first id becomes the primary asset. `GET /stacks` returns each stack with all its
  assets. Search results carry no stack information; `GET /assets/{id}` does (`stack`).
- Albums: `GET /albums` returns the user's own albums and the ones shared with the user; `GET /albums/{id}` no
  longer lists the assets, ask `POST /search/metadata {albumIds: [id]}`. A user may add a partner's asset to an
  own album (`PUT /albums/{id}/assets {ids}`). Share with `PUT /albums/{id}/users {albumUsers: [{userId, role}]}`.
- `DELETE /assets {ids}` moves to the trash: `isTrashed: true`, `visibility` unchanged. Searches skip trashed
  assets unless `withDeleted: true`. Uploading the same bytes again still answers `duplicate`.
- `POST /search/metadata` without `visibility` returns timeline, archived and hidden assets (not locked ones).
- Metadata: EXIF in PNG, WEBP and TIFF files is read like JPEG EXIF (camera, lens, exposure, GPS, date).
  `exposureTime` is text (`1/1000`, `1/60`, `2`); `duration` is in milliseconds. The asset's `width` / `height`
  have the EXIF orientation applied, `exifImageWidth/Height` do not. A file without any date gets the upload's
  `fileCreatedAt`. A video with a location gets its time zone, and so its `localDateTime`, from the position.
- A partner's favourite flag is never shown to another user: `isFavorite` is `false` on the asset as read by
  anyone else, and the mobile sync sends `false` for partner assets (`server/src/repositories/sync.repository.ts`).
  A rating set by the partner is visible.
Found while building the saved set (2026-12-09), all with the flat fields and as the album's owner or a member:

- `POST /search/metadata` with `albumIds` returns the assets of **every** owner in the album, also of a user
  who is no partner (the server skips its usual "own and timeline partners" restriction when `albumIds` is
  set and checks album access instead). `POST /search/smart` with `albumIds` keeps that restriction: it
  returns the album's assets of the user and of the partners shown in the timeline only.
- Two ids in `albumIds` mean "in both albums", for both endpoints. "In either" needs one request per album.
- Album roles: `PUT /albums/{id}/users` accepts a user who is no partner. An `editor` can add own assets with
  `PUT /albums/{id}/assets`; the album's owner cannot add an asset of somebody who does not share with them
  (`success: false, error: "no_permission"`).
- `fileModifiedAt` stays what the upload sent, also after metadata extraction; `duration` is `null` for a picture.
- Sharing an album and adding assets to a shared album queue `notifications` jobs that stay `delayed` for
  several minutes.

- `POST /sync/stream` (what the app syncs from) wants a session token, not an API key, according to the server
  source. Tried once with owner's session token: it sent the partner rows and then nothing for two minutes, so
  `expectations.py` reads the REST API instead. Not investigated further.
