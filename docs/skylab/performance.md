# Performance

How the fork's speed is checked, and what the check found for each release. The question is always
the same: is the new build slower than the released one at anything a user does, and are the new
features cheap enough?

## How it is measured

Two tools, both in the repository.

**1. The probe: the real app on a simulator** (`mobile/integration_test/skylab/perf_ui_test.dart`)

It signs in to the disposable test server, then measures: first sign-in with the first sync,
starting the app signed in (three times), scrolling the timeline (UI-thread time of every frame in
which the list moved), six searches (five samples each), and opening the Albums tab. The app talks
to the server through `skylab/test-env/count-proxy.py`, which counts the requests by kind.

```sh
cd skylab/test-env && ./up.sh && python3 count-proxy.py &          # proxy on 127.0.0.1:2290
python3 e2e-defines.py | sed 's#127.0.0.1:2283#127.0.0.1:2290#' > .state/perf-defines.json
xcrun simctl uninstall <simulator> app.futo.immich.debug           # every run starts empty
cd ../../mobile && flutter test integration_test/skylab/perf_ui_test.dart -d <simulator> \
  --dart-define-from-file=../skylab/test-env/.state/perf-defines.json | grep SKYLAB_PERF
```

To compare with a released version, check out its tag, copy the probe into that checkout if it is
not there, and run the same command. The probe only uses what release 001 already had, so it runs
unchanged on every release. Run each version at least twice.

**2. The database benchmark** (`mobile/test/skylab/perf/database_benchmark_test.dart`)

It fills an in-memory database with 150,000 assets in three libraries and times upstream's own
timeline queries next to the fork's, the searches the device answers, and prints the query plans.

```sh
cd mobile && SKYLAB_BENCH=1 flutter test test/skylab/perf/database_benchmark_test.dart | grep SKYLAB_BENCH
```

**What the numbers are, and are not.** The probe runs a debug build on a simulator and the
benchmark runs on the Mac's SQLite. Both compare two versions, or two queries, under the same
conditions. Neither says how fast the app is on an iPhone, and memory in a debug build swings by
hundreds of megabytes between two runs of the same version. A difference smaller than the spread
between runs of one version is not a difference.

The feature test (`features_ui_test.dart`) also prints `SKYLAB_PERF` lines for the three things
only the fork has: limiting the timeline to a library, applying advanced filters, and opening a
smart collection.

## Release 002 next to release 001

Measured on 4 December 2026: simulator "SkyLab Photos Test" (iPhone 17, iOS 27.0), test server with
1,311 assets in the timeline (1,247 own, 34 and 30 from two partners), three to five runs per
version. The sign-out fixes made afterwards (see project-status.md) are not in these runs; they
touch sign-out and what the timeline's fork widgets watch, not the paths measured here.

### What both releases do

| What | Release 001 | Release 002 | Verdict |
|---|---|---|---|
| First sign-in and first sync | 10.2–11.6 s, 51 requests | 10.2–11.1 s, 51 requests (one run 58: seven more thumbnails) | Same |
| Start, signed in, until the timeline is drawn (9 starts each) | 219–399 ms, median 302 ms | 257–435 ms, median 288 ms | Same |
| Requests at a start | 9 | 9 | Same |
| Scrolling: UI-thread time per frame, average | 4.5–4.8 ms | 4.1–5.0 ms | Same |
| Scrolling: UI-thread time per frame, 90th percentile | 7.0–8.3 ms | 6.7–8.3 ms | Same |
| Thumbnail requests while scrolling the same distance | 259 | 259 | Same |
| Albums tab until drawn | 92–174 ms | 104–164 ms | Same |
| Resident memory at the end (debug build) | 402–776 MB | 348–574 MB | No difference detectable |
| Peak resident memory (debug build) | 868–898 MB | 867–943 MB | No difference detectable |

Scrolling was a point to watch, because release 002 puts an owner badge on other people's
thumbnails and wraps the scoped timelines in one more widget. It does not show.

### Searches (median of five; range in brackets)

| Search | Release 001 | Release 002 | Search requests |
|---|---|---|---|
| File name, all libraries (12 results) | 96 ms (55–215) | 118 ms (68–131) | 1 → 1 |
| File name, all libraries (first 1,000 results) | 194 ms (149–253) | 164 ms (138–228) | 1 → 1 |
| Smart search, all libraries (first 100) | 142 ms (108–191) | 112 ms (108–174) | 1 → 1 |
| File name, one partner (4 results) | 51 ms (44–84) | 55 ms (47–95) | 1 → **0** |
| File name, one partner, 5 matches behind 1,210 of other libraries | 183 ms (127–276) | 78 ms (46–79) | 2 → **0** |
| Smart search, one partner (34 results; the whole ranking of 1,313 read) | 212 ms (152–258) | 241 ms (209–307) | 3 → 3 |

- A search with no fork feature in use sends exactly the request it sent before: same count, same
  time.
- A search limited to chosen libraries that the device can answer no longer asks the server at
  all. Release 001 read the server's results page by page and threw away what belonged to other
  libraries; the more of those there are, the bigger the gain (here 183 → 78 ms, and it grows with
  the library). It also works offline now.
- A smart search within chosen libraries is the same code path as before and measures the same
  within the spread of one run.
- Every search limited to chosen libraries first asks the server for the partner list (one small
  request, in both releases). That is how an ended share is noticed before results are shown.

### What only release 002 has (one run each)

| What | Time | Requests |
|---|---|---|
| Limit the app to one partner: until the timeline shows that library | 226 ms | none (6 thumbnails) |
| Apply advanced filters (videos of 5 seconds or more, one partner): until the results are there | 188 ms | partner list only; no search request |
| Open a smart collection from the Albums tab: until its results are there | 169 ms | partner list, 1 thumbnail; no search request |

Opening the Albums tab with smart collections on it sends no request for them: the cards show the
cover and count remembered from each collection's last refresh. Nothing in the fork polls or runs
in the background.

### Database queries on 150,000 assets

100,000 own assets and 30,000 + 20,000 from two partners. Median of five, on the Mac.

| Query | Time |
|---|---|
| Upstream: main timeline, day buckets, all libraries | 136 ms |
| Upstream: main timeline, first 1,024 assets | 91 ms |
| Upstream: main timeline, 1,024 assets from position 75,000 | 186 ms |
| Upstream: one library (the partner screen), day buckets / first 1,024 assets | 44 ms / 10 ms |
| Fork: timeline of one partner, day buckets / first 1,024 assets | 19 ms / 10 ms |
| Fork: timeline of my library, day buckets / first 1,024 assets | 63 ms / 10 ms |
| Fork: timeline of my library and one partner, day buckets / first 1,024 assets | 88 ms / 84 ms |
| Fork: timeline of my library, 1,024 assets from position 75,000 | 50 ms |
| Upstream: videos of my library, day buckets | 73 ms |
| Fork: videos of all three libraries, day buckets | 82 ms |

With all libraries shown the app runs upstream's own timeline query, as release 001 did. The fork's
query for chosen libraries is as fast as upstream's for the same amount of data.

| Search answered by the database (all three libraries) | Found | First 500 | Exact count |
|---|---|---|---|
| Taken in the last 30 days | 1,119 | 6 ms | 0.2 ms |
| On this day in earlier years | 310 | 70 ms | 9 ms |
| File name contains "Screenshot" | 3,450 | 87 ms | 89 ms |
| City is one of two, with GPS position | 58,947 | 48 ms | 46 ms |
| Videos longer than 5 minutes | 8,096 | 73 ms | 72 ms |
| Within 50 km of a place | 729 | 144 ms | 62 ms |
| Camera make one of two, ISO from 1600 | 30,533 | 152 ms | 70 ms |
| Rated 4 or more, highest first | 1,945 | 155 ms | 65 ms |
| Likely screenshots that are in no album | 3,450 | 160 ms | 178 ms |
| File size from 30 MB, largest first | 33,417 | 162 ms | 63 ms |
| Description contains "receipt" | 738 | 182 ms | 61 ms |

| Other | Time |
|---|---|
| 1,000 smart-search candidates checked against the database (one query per server page) | 74 ms |
| Lists for the filter sheet (cameras, lenses, places, file types), once when the sheet opens | 448 ms |
| Places in chosen libraries | 94 ms |

**Indexes.** Every statement starts from the allowed owners and uses an index upstream already
has: `idx_remote_asset_group` (owner, visibility, deleted, day) for timelines and date searches,
`idx_remote_asset_owner_visibility_deleted_created` for the rest; EXIF values are reached by
primary key. No index was added. A new index would be a change to upstream's database schema, with
a migration to carry through every upstream release, and no query here is slow enough to justify
that. The slowest one a user waits for is the filter sheet's lists, once per opening.

## Release 003 (saved searches with albums and an order)

Measured on 9 December 2026 with the database benchmark (150,000 assets; a small album of 500
assets of three owners and a large one of 20,000). The simulator probe was not repeated: release
003 changes how a search is ordered and what an album search asks, not how the app starts,
scrolls or pages.

| Search limited to an album | Found | First 500 | Exact count |
|---|---|---|---|
| Small album, videos, longest first | 39 | 0.7 ms | 0.3 ms |
| Small album, everything, largest file first | 497 | 4.8 ms | 0.3 ms |
| Large album, videos, shortest first | 1,633 | 12.7 ms | 7.6 ms |
| Not in the large album, newest first | 127,360 | 104 ms | 35 ms |

- **An album search starts from the album.** As first written, the statement went through every
  asset of the libraries and asked "is this one in the album?": 68 ms to find 39 videos among
  150,000 assets. It now lists the album's assets and looks those up (the owner condition is
  written so that SQLite does not start from its index on owners): 0.7 ms. The index used is
  upstream's `idx_remote_album_asset_album_asset`; none was added.
- Excluding an album still goes through the libraries, as it must.
- Album names, and the owners of what an album holds, are read once per album search: 0.1 ms and
  0.2 ms.
- Ordering a smart search by file size, rating or modification time reads those values for the
  results at hand from the database: 8.5 ms for 500 results.
- Every other number of the tables above is unchanged within the spread of a run (for example
  the fork's timeline of one partner: 17 ms for the buckets, 9 ms for 1,024 assets; "camera make
  one of two, ISO from 1600": 128 ms; the filter sheet's lists: 369 ms).
- Ordering by another field costs what the field costs to read: orders on the asset itself
  (date, name, resolution, duration) need no extra table; file size and rating read the EXIF row.

## Release 004 (an ordered server search is fetched as a whole)

A smart search in an order of its own now asks for its 1,500 best matches in three requests of
500 before it shows anything, where release 003 asked for 100 and then for 100 more each time the
list was scrolled to its end. Measured on 11 December 2026 against the test server (1,331 assets the
smart search covers, loopback):

| Request | Time | Size of the answer |
|---|---|---|
| Smart search, 100 results (release 003, per page) | 11 ms | 86 kB |
| Smart search, 500 results (release 004, one of three) | 15 ms | 432 kB |
| The three requests of an ordered smart search, one after another (1,333 results here) | 70 to 95 ms | 1.15 MB |

- Three requests instead of fifteen for the same 1,500 results, and about 1.3 MB to receive. On a
  real server the time of a request is mostly that of turning the text into a vector, which is
  the same for any size.
- With chosen libraries or advanced filters the scan goes on, 500 at a time, until 1,500 matches
  are found or 10,000 results were looked at; the screen then says how far it got.
- Text in pictures and tags in an order of their own are read to the end, 1,000 per request, up
  to 20,000 before the screen asks whether to go on.
- Searches the device answers are unchanged: the database returns them in order.

## Release 4.0.1-002 (search relevance, SL-005)

A smart search with a relevance setting is read by the relevance engine instead of as its 1,500
best matches. Measured on 22 December 2026 with the app's own engine against the test server on
the same Mac (`relevance_server_test.dart`, "what it costs"; the account of labelled
photographs, 1,097 assets, ViT-B-32; loopback, so the times compare the two ways and are not
those of a phone on a network):

| Search for "a motorbike" | Results | Requests | Time |
|---|---|---|---|
| Whole library, before (no setting; the "whole" of a smart search) | 1,097 | 3 | 195 ms |
| Whole library, Strict | 29 | 30 | 199 ms |
| Whole library, Balanced | 36 | 30 | 186 ms |
| Whole library, Unrestricted (automatic limit) | 500 | 7 | 85 ms |
| Videos only, before | 17 | 1 | 8 ms |
| Videos only, Strict or Balanced | 3 | 31 | 81 to 106 ms |
| Videos only, Unrestricted | 17 | 2 | 9 ms |
| Any of them again in another order | the same | 0 | under 1 ms |

- **More requests, less data, the same time here.** 27 of the 30 requests are probes of 12 to 40
  results that measure where the distances of the text lie (three rounds, each sent together);
  they carry about 0.5 MB, where the 1,500 best matches of before were about 1.3 MB.
- **Not the same on a slow server.** Every request has the server encode the text again. A new
  text waits for about seven round trips in a row (best match, three rounds, the cut, one or
  two pages) instead of one to three. Not measured on a real network or a NAS: watch for it in
  acceptance testing; the number of probes is the thing to lower if it matters.
- **A change of order, preset, limit, type or album within three minutes re-uses what was
  read**: an order alone asks nothing; another preset asks for the new cut (one request) and
  perhaps a page; another type or album reads its own ranking but not the bulk again.
- Searches the device answers, and searches saved without a setting, are unchanged.
- On the simulator the whole flow of `relevance_ui_test.dart` (sign-in, first sync of 1,097
  assets, eight searches, a save, a saved search opened) takes 27 seconds of test time.

## Release 4.0.1-003 (search relevance measured on a sample)

The 27 probes of release 4.0.1-002 are gone. A new text asks for the best match, the first
hundred results and three readings of a sample of the library, all five together, and then
for where the results end. Measured on 23 December 2026 with the app's engine and the engine
of release 4.0.1-002 on the same searches against the test server (`relevance_quality_test.dart`;
ViT-B-32; a text read for the first time at Very strict; release 4.0.1-002 second, so with the
text already known to the server):

| Library | Requests | Requests, release 4.0.1-002 |
|---|---|---|
| 9,952 assets (own and a partner's) | 5.7 | 25.7 |
| 4,952 | 6.1 | 29.7 |
| 1,540 | 5.5 | 28.9 |
| 1,097 | 6.1 | 29.9 |
| 451 | 5.7 | 28.7 |

Through a simulated network (`skylab/test-env/delay-proxy.py` between the engine and the test
server; the library of 1,097 assets; median and slowest of 27 new texts):

| Connection | Release 4.0.1-003 | Release 4.0.1-002 |
|---|---|---|
| Loopback | 37 ms, 258 ms | 115 ms, 161 ms |
| 80 ms there and back | 227 ms, 748 ms | 678 ms, 783 ms |
| 200 ms there and back, answers at 4 Mbit/s | 691 ms, 1,826 ms | 1,769 ms, 1,977 ms |

- **A third of the waiting of release 4.0.1-002 at the median**, because a new text waits for
  two or three round trips in a row instead of about seven. With the same requests sent one
  after another, as the engine first had them, the medians were 434 ms and 1,158 ms: sending
  them together is where most of the gain is.
- **The slowest search is no faster.** A search with many results reads further pages (100,
  200, 400, then 500 at a time), and a page of 500 assets is about 0.4 MB to receive.
- **On the index of a large server** (`big-index.py`) the first hundred results of a small
  account take longer than a probe did: 131 ms at the median against 63 ms for the library of
  1,097 assets, 140 ms against 121 ms for the one of 9,952, on loopback.
- **Through the whole executor** (`relevance_server_test.dart`, "what it costs", the first
  search of an account, which also asks how much the server has embedded and how far its
  ranking reaches): "a motorbike" at Strict or Balanced 9 requests and 60 ms (release
  4.0.1-002: 30 and 186 to 199 ms); videos only 9 requests and 50 ms; Unrestricted 5 requests
  and 46 ms; any of them again in another order 0 requests.
- A change of order asks nothing, a change of setting the new end of the results and perhaps
  a page, as before. The sample is kept for half an hour per account.
- Not measured: a phone, a mobile network, and a server that takes longer than the Mac the
  test server runs on to turn a text into a vector (every request with a new text waits for
  that; the five that go out together wait for it at once).

## Release 4.0.1-004 (performance with large libraries, SL-006)

This release is about speed itself, and has a document of its own with the causes, the
changes and every table: [large-library.md](large-library.md). In short, measured on 27
December 2026 with the new probe (`big_library_probe_test.dart`, a library of 150,000 assets
in five accounts on the test server, iPad simulator, debug builds):

| What | Upstream v4.0.1 | Release 4.0.1-003 | Release 4.0.1-004 |
|---|---|---|---|
| Interface stood still during the first sync | 40 times, 28.5 s | 38 times, 25.7 s | once, 0.7 s |
| A start with the library on the device: thumbnails after (median of three) | 2.3 s | 1.5 s | 0.29 s |
| A jump over years: tiles after (median, slowest of ten) | 0.67 s, 0.87 s | 0.59 s, 0.84 s | 0.25 s, 0.77 s |
| Thumbnail requests under way at once | 64 | 64 | 12 in these runs, 16 in the release |
| Most of a sync's answer held in memory | 186 MB of 293 MB | the same | 24 MB |
| The server away for 20 s during the first sync | | the library stays a third loaded | whole after 74 s |
| Scrolling: the app's thread per frame, 95th percentile | 7 to 8 ms | 7 ms | 7 ms |

- **Upstream and release 003 measure the same**: what was slow is upstream's, and the fork's
  features cost nothing that shows at this size either.
- **The gains grow with the library**: at 10,000 assets the three versions differ little; at
  250,000 a start shows thumbnails after 0.32 s instead of 2.3 s.
- **The tools of this document still stand** for comparing two versions on the small library
  (`perf_ui_test.dart`) and for the searches the device answers (`database_benchmark_test.dart`);
  the probe above is what says something about a large one.

## Limits of this check

1. No measurement on a real iPhone. That belongs to acceptance testing on the device.
2. The engine's own frame timings (which include the raster thread) did not arrive in this test
   setup, so scrolling is judged by UI-thread time only.
3. The "start" is the app's own start-up inside an already running test process. It leaves out
   launching the process, which the fork does not change.
4. The test library of `perf_ui_test.dart` has 1,311 assets. Since release 4.0.1-004 the whole
   app is also run against libraries of 10,000 to 250,000 assets (`big-library.py`,
   `big_library_probe_test.dart`; see [large-library.md](large-library.md)), still in a debug
   build on a simulator.
