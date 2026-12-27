# SL-006: performance, stability and large libraries

Release 4.0.1-004. The app was slow, stood still or did not show the library on an older iPad
Pro with a very large library. This document says what was found, what was changed, how a
large library is tested, and what only the device itself can answer.

**What is not known.** Nothing here was measured on the iPad the report came from, and nothing
of the real library or server was seen. Every cause below was reproduced on the disposable test
server with a simulator. Which of them the iPad met is answered by the diagnostics of this
release (see "Diagnostics" and "Acceptance on the device"), not by this document.

## What upstream knows (26 December 2026)

Upstream has no release after v4.0.1, and nothing merged to its main branch since then
addresses loading a large library, thumbnail bursts or memory: the files that matter
(`URLSessionManager.swift`, `RemoteImagesImpl.swift`, `thumbnail.widget.dart`,
`timeline.widget.dart`, the indexes of the remote asset table, `sync_api.repository.dart`) are
identical on main and in v4.0.1.

| Issue | State | What it says | Root cause established upstream |
|---|---|---|---|
| #24312 timeline reloads at every launch, thumbnail cache not used (iOS, 100k assets, app 2.3.0) | closed 3 Dec 2025 | 5 to 10 s of grey placeholders at launch | A maintainer put it down to that reporter's server (file watchers exhausted). No fix, the caching claim was never confirmed |
| #34108 thumbnail request bursts and slow loading after timeline jumps (iOS) | open since 15 Dec 2026 | 127 to 250 thumbnail requests per jump, up to 128 at once, 3 to 13 s of blurred tiles; a second reporter has 282k assets and partner sharing | None. No maintainer comment, no pull request |
| #16348 app unusable with 90k+ items (iOS, app 1.126) | closed as duplicate of #19370 | Freezes during backup with a large iCloud library | "Poor optimization rather than a hardware limitation"; answered by the new sync and timeline of v1.136, long before v4.0.1 |
| #33899 first sync of a large library gets the app killed by iOS | open since 6 Dec 2026 | 1.19M assets, iPhone 14 Pro and iPad mini 6, killed at about 2.8 GB | None. The reporter suspects the sync stream arriving faster than the app works through it |
| #32516 photo grid slow to appear (Android; an iOS user with 805k assets reports 35 s to 2 min) | open | The bucket query of the timeline: 3.1 s at 490k assets | None; a wider index was proposed and not merged |
| #29853 crash scrolling search results (iOS) | closed, fixed by #29965 | Thumbnails decoded at the server's size, killed at 3.5 GB | Yes; the fix is in v4.0.1 |

Already in v4.0.1, so already in the fork: the timeline index on remote assets (#28264),
thumbnails decoded at the displayed size (#29965), leaner thumbnail tiles (#33378), placeholders
by scroll speed (#29443), the handling of very large originals (#33481 and others), the frozen
sync on resume (#29870), a start that does not wait for an unreachable server (#32652).

Merged upstream after v4.0.1 and taken into this release (small, self-contained, no change to
the server API or to the app's database):

| Upstream | What it fixes |
|---|---|
| #34398 (be9eefbcbe) | One asset whose `mobile-app` metadata another API client wrote in an unexpected form stopped every later sync at the same row |
| #33816 (1fa8929f0c) | A resume waited about 30 s for the server's version when the server was unreachable |
| #33960 (0a780285b2) | The timeline kept an old layout when a new list had the same number of days and the same length |

Not taken: #29276 (prunes assets of former partners at the end of every sync: it moves
upstream's database schema to v38 and deletes exactly the rows the fork's rules about former
partners reason about; it comes with the next upstream release), and features.

## What was found, and what was done about it

Every cause is upstream's: unmodified Immich v4.0.1 and release 4.0.1-003 measure the same
(see "Measurements"). The fork's own features add nothing that shows; what of them needed
changing is at the end of this section.

### 1. The interface stood still while a sync filled the timeline

**Found.** During the first sync of the 150,000-asset test library the interface did not
answer for 10 to 12.5 of the 16 to 23 seconds in which the timeline filled, in stalls of 0.45
to 0.85 s, and again after every later reload. A profile of the main isolate showed 90 % of its
time in one place: turning the rows of the bucket query into dates. Upstream builds a date
format and parses with it for every day of the library (3,900 days here) at every reload, and
did so twice per reload, because the service that loads the assets and the layout each ran the
bucket query for themselves.

**Done.** A day is parsed once and remembered. The service and the layout share one run of
the query (`shareLatest`). No stall of a quarter of a second is left in the same run.

**Caveat.** In the simulator most of that time went to the system call that reads the time
zone, which is slower there than on a device. The parsing is real work on any device; how
long the stalls were on the iPad is not known.

### 2. A timeline that shows nothing while the database is written to, and a slow query for its days

**Found (in the code, reproduced in a test, not seen in the simulator).** The timeline's
bucket query is a drift `watch()`. drift answers every commit to a table the query reads by
abandoning the query under way and starting it again. A first sync commits a batch every
fraction of a second for minutes; so do the sync of the device's own photo library and the
comparing of its photographs with the server's, because upstream's query also reads three
tables of the device's library. A query that takes longer than the gap between two commits is
restarted before it ever finishes, and the timeline shows nothing until the writing stops. On
the Mac the query takes 0.1 s and finishes between commits; on a slower device with a larger
library it does not have to (upstream issue #32516 measures 3.1 s for it at 490,000 assets).
The unit test `steady_watch_test.dart` shows the starvation with a query of 0.4 s and a
commit every 50 ms.

**Done.** The main timeline's buckets come from a query that is never abandoned
(`steady_watch.dart`): one run at a time, to the end; any number of changes during a run mean
one more run; and a rest between runs of twice the time the query took. In the test above the
first result is there after 0.4 s instead of never, and the query runs about 50 times in a
minute instead of 1,200 times. The fork's own timelines (a choice of partner libraries) use
the same.

The query itself is also made faster. It reads the day and the stack of every asset in the
timeline; upstream's index holds the day but not the stack, so SQLite goes to the table for
each asset (0.23 to 0.27 s for the 150,000-asset library on the Mac, 1.2 to 2.3 s the first
time after the database is opened). The fork makes one index of its own that holds both
(`timeline_index.dart`): 0.03 s. It is made after the database is open, if it is not there;
it is no part of upstream's schema or migrations.

### 3. Every page of the timeline sorted the whole library

**Found.** A page of 1,024 assets is read as "everything in the timeline, by day and time,
from position n". With one owner the order comes from an index (2 ms). With partners in the
timeline it cannot: SQLite reads every asset of every owner and sorts them all, for each
page, wherever the page is. On the app's own database of the 150,000-asset library: 0.21 to
0.30 s per page on the Mac, at the top as at the bottom. Every jump with the scrubber, every
scroll past what is loaded and every reload during a sync waits for it; requests that queue
up behind each other are not cancelled.

**Done.** The timeline knows how many assets each day holds. A page is asked for as "the
assets of these days, from position m among them": upstream's statement with two conditions
on the day, which the index answers (2 to 9 ms). `timeline_window_test.dart` compares every
page with upstream's, field by field, grouped by day and by month, with stacks, partners,
strangers and photographs of the device, so that a change of upstream's statement is noticed.

### 4. A sync whose answer piles up in memory

**Found.** The app asks the server for everything that changed in one request and works
through the answer as it comes. On iOS the answer cannot be slowed down: the system hands
over what the network delivers whether or not the app has caught up. The first sync of the
150,000-asset library is 293 MB of text; **186 MB of it waited in memory at once**, on a Mac
that works through it in under a minute. A slower device holds more of it, a larger library
has more of it (about 2 kB per asset, with partners' assets, faces and text in pictures).
Upstream issue #33899, an app killed by iOS at 2.8 GB during the first sync of 1.19 million
assets, fits this.

**Done.** What has arrived and is not worked through yet is counted. Past 24 MB the request
is ended; what arrived is still written and acknowledged, and the next request continues
after the last acknowledgement (the server sends what comes after the acknowledgements it
has). In the same sync: 24 MB waiting at most, five requests ended early, every change read
once (`sync_watch_test.dart` checks that nothing is read twice or skipped, and that a real
failure of the network is still a failure).

### 5. Thumbnail requests all at once, in no order

**Found.** A tile asks for its thumbnail the moment it is built, and upstream builds two
screens above and below the visible one. A jump to another year asked for 85 to 104
thumbnails in the same instant on the iPad simulator, with 53 to 64 requests on the wire
together (64 is the limit of connections), next to the sync and every other request. This is
upstream issue #34108.

**Done.** A thumbnail for the grid now goes through a scheduler on the native side
(`SkylabImageScheduler.swift`): what is in the disk cache is answered from it without a
request; what has to be fetched goes out sixteen at a time (eight or thirty-two in the other
profiles), the newest burst of requests first and each burst from its middle outwards, which
is where the screen is; a request cancelled while it waits is never sent. How far ahead a
timeline builds its rows follows how many tiles a screen holds (about 120 tiles in all,
between half a screen and two) instead of always two screens. What this does to a slow line
is under "Measurements".

### 6. No answer to a memory warning, and budgets that do not know the device

**Found.** Nothing in the app reacted to a memory warning of iOS beyond what Flutter does by
itself. The cache of decoded images allows 100 MB for thumbnails plus two caches of five
large images each, on every device.

**Done.** A memory warning lets decoded images that are not on screen go, drops search
results that could be read again, and halves the image budget (and decodes thumbnails at
three quarters of their size, where the setting allows) until the app next comes to the
front. The budget itself follows what iOS allows the process (`os_proc_available_memory`): a
thirtieth of it, between 64 and 128 MB, in the automatic profile (100 MB where iOS allows
3 GB, which is upstream's fixed number; less on a device that is allowed less).

### 7. A failed sync reported as complete, and tried again only at the next start

**Found.** Upstream sets its sync status to "success" whatever the result, and after a
failure tries again only when the app is next opened or the server sends an event. One
failure (a server restarting, a network change) left the library stale without a word.

**Done.** The fork's sync manager (`sync_manager.dart`) says what happened, tries again by
itself with pauses of 15 s, 30 s, 1 min, 2 min and then 5 min while the app is in front,
ends and restarts a sync that has reported nothing for two minutes (three times at most), and
can be paused. The timeline says in one line when the sync failed or is paused, and how far
a long first sync is. In the simulator test the server is taken away for 22 seconds: the sync
is said to have failed, the timeline stays usable, and it is in sync again 45 seconds after
the failure without a tap.

### 8. The device's own photo library, on a device that only shows the server's

**Found (in the code).** Every start reads the device's whole photo library (a full sync),
every return to the app reads its changes, photographs of albums chosen for backup are
compared with the server's (which can fetch originals from iCloud), and every one of these
writes to tables the timeline's query reads. None of it can be turned off; backup "disabled"
only stops the uploads. On an iPad that shares an iCloud library of a hundred thousand
photographs with a phone this is work for nothing. It could not be reproduced here: the
simulator's library has six photographs, and its permission prompt cannot be answered by a
test.

**Done.** Browse-only mode (see below).

### The fork's own features

Looked at for work done without being asked for: none was found. Smart collections read a
file and show remembered covers; no saved search runs when the Albums tab opens. Relevance
sampling, the lists of the filter sheet and search candidates are read only when a search
needs them. The owner badge asks the database nothing per tile. With all libraries shown the
main timeline is upstream's own.

Changed: the results a ranked search had read were kept until the next search, the last six
of them for as long as the app ran. They are now let go three minutes after they were read,
and at once on a memory warning.

## Browse-only mode

*Settings > Performance > Browse-only mode*, off unless a person turns it on, after a question
that says what it does. For a device that only shows the library:

- The device's own photo library is not enumerated, compared with the server's or matched with
  iCloud, at a start, on return to the app or in the background.
- Nothing is backed up by itself. A background run syncs with the server and nothing else.
- The main timeline is read from the server's library alone: two tables instead of five, so
  that nothing the device does makes it read again. Photographs that are only on the device are
  not shown.
- The sync with the server, albums, partners, the choice of libraries, search, smart
  collections, viewing, sharing and downloading are unchanged.

Upstream's backup settings are not written to: the mode is a setting of its own
(`skylab/performance.json` in the app's support directory, per device, not per account), and
turning it off has the device's library read again as at a start.

## Performance settings

*Settings > Performance*. Each choice changes numbers that are in force
(`PerformanceBudget`; the diagnostics page shows them):

| Setting | What it governs |
|---|---|
| Profile: Automatic | Decoded thumbnails kept: a thirtieth of what iOS allows the process, 64 to 128 MB. Thumbnail requests at once: 16. Rows built ahead: about 120 tiles in all. Cache on the device: a tenth of the free storage, 1 to 4 GB |
| Profile: Memory-efficient | 48 MB of decoded thumbnails, 8 requests at once, half a screen ahead, thumbnails decoded at three quarters of their size, 1 GB on the device |
| Profile: High performance | A twelfth of what iOS allows (128 to 384 MB), 32 requests at once, two screens ahead, a fifth of the free storage (2 to 8 GB) on the device |
| Thumbnails loaded ahead | Automatic, only around the screen, one screen, two screens |
| Smaller thumbnails when memory is short | Whether a memory warning (and the memory-efficient profile) may decode thumbnails smaller. A photograph that is opened is never reduced |
| Cache on this device | Automatic, or 512 MB to 8 GB for thumbnails and previews on disk (upstream: 1 GB) |

## Diagnostics

*Settings > Performance > Performance diagnostics*; also a tap on the sync line of the
timeline, and a card that comes over a timeline that has shown nothing for eight seconds
(with *Try again*). The page reads what the app wrote down and what the system says, asks the
server for nothing and needs no timeline.

What it shows: the device and the app's build; the memory the process uses, the most it has
used, what iOS allows and how many memory warnings came; how the session before this one ended
(in use or in the background, after how long, with how much memory, with a sync running or
not); the start in steps (process to code, first screen, days of the timeline, first page,
first thumbnail); what the device's copy of the library holds (assets, own, per partner
library, from albums only, days, photographs of the device, albums, people and faces, lines
of text); the sync (state, last complete one, changes and megabytes received, requests ended
early, restarts); thumbnails (from the cache, downloaded, the hit rate, under way and waiting
now and at most, the cache's size); how long the timeline's queries and the syncs took and
how many were slow; frames built and slow, and how often and how long the interface stood
still; the fork's settings; errors by kind; the last 80 events.

*Copy diagnostics* and *Share diagnostics* hand it over as text. Every value is a number, a
duration, a device model or a word of the code. The record behind it (`perf_log.dart`) can
only hold names that are written in the code; an error is recorded as the name of its logger
and the type of the error, never its text. The simulator test checks that what is copied
holds no server address, account, person's name, file name or ID.

Troubleshooting on the same page: synchronise now; pause and resume the sync; load the
timeline again; free thumbnail memory; empty the cache on the device (after a question that
says no photo or video is deleted); and a way to upstream's own sync status page. Nothing
there resets the app's data or signs out.

## How a large library is tested

`skylab/test-env/big-library.py` gives the test server a library of 10,000 to 250,000 assets
in twenty seconds: an account with 60 % of the assets, three partner accounts (two shown in
the timeline, one not) and one that is seen through a shared album only. An asset is a full
set of rows in the server's database (asset, EXIF, files, album memberships, faces, text in
pictures, stacks) that borrows the thumbnail, preview and original of one of the 14,000
photographs really uploaded, so that the server answers for it with a real WebP of a real
photograph and the app downloads, caches and decodes 150,000 different thumbnails. Dates run
over sixteen years in events; 6 % are videos; there are albums of 20,000 and of five, 300
people, 50,000 faces and 50,000 lines of text in the 150,000 tier. The first sync of that
tier is 545,000 changes and 293 MB.

`mobile/integration_test/skylab/big_library_probe_test.dart` (`./big-probe.sh 150k
<simulator>`) runs the real app against it: the first sign-in and sync, three starts with the
library on the device, scrolling at the top and four fifths down, ten jumps over years, and
syncs of 2,000 new, 3,000 changed and 500 deleted assets with the timeline on screen. It
counts how long the interface stood still, the memory of the process, and (through
`count-proxy.py`) the requests and how many were under way at once. It uses nothing of the
fork, so the same file measures unmodified upstream.

`performance_ui_test.dart` covers the settings, Browse-only mode, the diagnostics and a
server that goes away.

## Measurements

Measured on 27 December 2026 with the probe: debug builds on the simulator "iPad Pro 13-inch
(M5)" (iOS 27.0) on the build Mac, the test server on the same Mac, one run per cell unless
said otherwise, nothing else running. "Release 003" is the tag `skylab-v4.0.1-003` (build
40001003), "upstream" the tag `v4.0.1` of Immich, both with the same probe. Times of the first
sync include about ten seconds of signing in through the login screen.

**What the numbers are, and are not.** They compare versions under the same conditions and
show what grows with a library. They are not the speed of an iPad: a simulator runs on the
Mac's processor and storage, and a debug build is several times slower than a release build
at some things and no slower at others (the database is the same code in both).

### Every library size, this release next to release 003

| Assets (of them in the timeline) | Interface stood still during the first sync | A start: thumbnails after (median of three) | Stood still at a start | A jump over years: tiles after (median, slowest of ten) | Thumbnail requests at once |
|---|---|---|---|---|---|
| 10,000 (8,800) | 003: never. Now: never | 003: 0.35 s. Now: 0.27 s | never; never | 003: 0.21 s, 0.59 s. Now: 0.18 s, 0.23 s | 003: 64. Now: 12 |
| 50,000 (43,900) | 003: 12 times, 4.9 s. Now: never | 003: 0.75 s. Now: 0.28 s | 003: 0.35 to 0.40 s each time. Now: never | 003: 0.27 s, 0.60 s. Now: 0.24 s, 0.37 s | 64; 12 |
| 100,000 (87,600) | 003: 27 times, 15.3 s. Now: never | 003: 1.00 s. Now: 0.27 s | 003: 0.6 s each time. Now: never | 003: 0.40 s, 1.18 s. Now: 0.26 s, 0.44 s | 64; 12 |
| 150,000 (137,000 on 3,900 days) | 003: 38 times, 25.7 s. Now: once, 0.7 s | 003: 1.48 s. Now: 0.29 s | 003: 0.7 to 0.8 s each time. Now: never | 003: 0.59 s, 0.84 s. Now: 0.25 s, 0.77 s | 64; 12 |
| 250,000 (219,200) | 003: 52 times, 41.0 s. Now: never | 003: 2.31 s. Now: 0.32 s | 003: 0.9 s each time. Now: never | 003: 1.07 s, 1.61 s. Now: 0.39 s, 0.96 s | 64; 12 |

(These runs were made with twelve requests at once and a larger image budget; the release
has sixteen and at most 128 MB.) **The code as released**, once more on 150,000 assets: no
stall of a quarter of a second during the first sync, at the three starts or when assets
arrive, change and are deleted; starts 0.35, 0.30 and 0.30 s; a jump 0.26 s at the median and
0.29 s at the slowest; the first twenty pictures of a jump after 0.36 s and all of them after
0.48 s; 16 requests at once; 24 MB of the sync's 289 MB waiting at most.

What does not change with the release: scrolling. The app's own thread spends 6 to 8 ms on
a frame at the 95th percentile in every version and at every size, at the top of the library
and four fifths down; one to six frames of 1,650 take longer than 16.7 ms.

### The two largest, with upstream

| 150,000 assets | Upstream v4.0.1 | Release 003 | This release |
|---|---|---|---|
| First sync: the whole timeline after | 33 s | 31 s | 27 s |
| First sync: all of it done after | 59 s | 54 s | 56 s |
| Interface stood still until the timeline was whole | 20 times, 13.5 s | 20 times, 12.8 s | never |
| …and from then to the end of the sync | 20 times, 15.1 s | 18 times, 12.9 s | once, 0.7 s |
| Most of the server's answer waiting in memory | not bounded (186 MB measured) | not bounded | 24 MB |
| Most memory of the process (debug build) | 1,188 MB | 1,181 MB | 1,119 MB |
| A start: thumbnails after (three starts) | 2.8, 1.4, 2.3 s | 1.5, 1.6, 1.3 s | 1.9, 0.29, 0.28 s |
| Interface stood still at a start | 0.7 to 0.8 s | 0.7 to 0.8 s | never |
| A jump: tiles after (median, slowest) | 0.67 s, 0.87 s | 0.59 s, 0.84 s | 0.25 s, 0.77 s |
| A jump: every picture asked for loaded | 0.89 s, 1.22 s | 0.77 s, 1.11 s | 0.51 s, 0.86 s |
| 2,000 new assets arrive: stood still | twice, 1.3 s | twice, 1.3 s | once, 0.7 s |
| 3,000 assets change: stood still | once, 0.7 s | once, 0.7 s | never |
| 500 assets are deleted: stood still | once, 0.8 s | once, 0.7 s | never |

| 250,000 assets | Upstream v4.0.1 | Release 003 | This release |
|---|---|---|---|
| First sync: the whole timeline after | 54 s | 53 s | 44 s |
| First sync: all of it done after | 94 s | 104 s | 97 s |
| Interface stood still until the timeline was whole | 34 times, 26.4 s | 35 times, 25.7 s | never |
| …and from then to the end of the sync | 14 times, 12.7 s | 17 times, 15.3 s | never |
| Server's answer: megabytes, most waiting, requests ended early | | | 450 MB, 24 MB, 10 |
| Most memory of the process (debug build) | 1,201 MB | 1,333 MB | 1,153 MB |
| A start: thumbnails after (three starts) | 2.6, 2.0, 2.2 s | 3.7, 2.3, 1.9 s | 1.0, 0.32, 0.28 s |
| Interface stood still at a start | 1.0, 1.0, 2.3 s | 0.9 s each | never |
| A jump: tiles after (median, slowest) | 0.96 s, 2.58 s | 1.07 s, 1.61 s | 0.39 s, 0.96 s |
| A jump: every picture asked for loaded | 1.17 s, 2.81 s | 1.29 s, 1.81 s | 0.63 s, 1.22 s |
| 2,000 new assets arrive: stood still | 3 times, 2.8 s | 3 times, 2.4 s | once, 0.4 s |
| 3,000 assets change: stood still | once, 0.9 s | once, 0.9 s | never |

The first start after the first sync is slower than the ones after it in every version (the
database is opened with the whole sync still in its log).

### The same on an iPhone simulator

150,000 assets, "iPhone 17" (iOS 27.0), this release: no stall during the first sync or at a
start; starts 2.4, 0.27 and 0.23 s; jumps 0.36 s at the median and 0.60 s at the slowest;
thumbnail requests while scrolling 645 for the same flings (a phone shows more, smaller
tiles); at most 12 at once.

### The server away during the first sync

150,000 assets; ten seconds after signing in, a third of the timeline is there and every
connection to the server is dropped for 20 seconds. Nothing is touched afterwards.

| | Release 003 | This release |
|---|---|---|
| The timeline | Stays at 60,384 of 140,343 assets for the five minutes the test waits | Whole after 74 s |
| The sync | Ended with the first dropped connection; nothing started another | Said to have failed, tried again after 15 s and after 30 s more, went on from the last acknowledgement |

This is the one place where the library was seen not to load: a server that restarts, a
network that changes or an iPad that falls asleep during the first sync leaves upstream's app
with part of the library until it is closed and opened again.

### A slower line

50,000 assets through `delay-proxy.py`: 80 ms there and back, 20 Mbit/s for all answers
together. Ten jumps over years; about 100 thumbnails are asked for at each.

| | Upstream v4.0.1 | This release, 8 at once | This release, 16 at once |
|---|---|---|---|
| Tiles after (median) | 0.30 s | 0.25 s | 0.24 s |
| The first twenty pictures after (median, slowest) | 1.02 s, 1.16 s | 0.81 s, 0.95 s | 0.78 s, 1.29 s |
| Every picture asked for (median, slowest) | 1.69 s, 1.85 s | 2.57 s, 2.94 s | 2.29 s, 2.63 s |
| Requests at once | 64 | 8 | 16 |

On the same server without the proxy (16 at once): the first twenty after 0.34 s (upstream
0.43 s), every picture after 0.48 s (upstream 0.50 s).

- **The first screenful comes a quarter sooner, everything asked for a third later**, on a
  line like this one. That is the price of not sending a hundred requests at once: fewer at
  a time leave some of a thin line unused while each waits for its answer. What a person
  looks at is the first screenful.
- **The number at once is fixed (16; 8 and 32 in the other profiles).** Two ways of having it
  follow the server were built and measured here: by the time an answer takes (it took
  answers that share a thin line for a slow server and went down to four: every picture
  after 3.5 s), and by trying more and fewer and keeping what brings more thumbnails a second
  (a burst of a hundred is too few to tell a tenth more from chance; it ended at eight).

### Long use

150,000 assets, thirty rounds of: a jump to somewhere else in the library, a fling, a
photograph opened and three neighbours swiped through, a search by file name, the Albums and
Library tabs and back; every fifth round the screen is turned, and turned back two rounds
later. Eight and a half minutes, 3,100 to 3,500 thumbnails.

| | Upstream v4.0.1 | This release |
|---|---|---|
| Memory of the process after round 1, 5, 10, 15, 20, 25, 30 | 1,023, 723, 753, 759, 757, 685, 671 MB | 1,056, 725, 681, 655, 676, 738, 607 MB |
| Decoded images kept | 98 to 100 MB (its limit) | 97 to 128 MB (the budget on this simulator) |
| Interface stood still | 13 times, 6.1 s | once, 0.55 s |
| Thumbnail requests at once | 64 | 16 |

- **Nothing grows** in either version over these thirty rounds: what the first sync took is
  given back, and after that the memory moves with what is on screen.
- The numbers are a debug build's, which holds several hundred megabytes that a release build
  does not. What matters here is the direction, not the size.
- Not in this test: playing videos, changing the choice of libraries, opening smart
  collections, sending the app to the back and returning.

### The database of the 150,000-asset library, on the Mac

The app's own database after the first sync (240 MB; 152,591 assets of five owners, 137,646
of three owners in the timeline on 3,883 days), with the SQLite command line, warm:

| Statement | Time |
|---|---|
| Upstream: the days of the timeline (`mergedBucket`) | 0.23 to 0.27 s (1.2 to 2.3 s the first time after opening) |
| The same with the fork's index | 0.03 s |
| Upstream: a page of 1,024 assets, three owners, at position 0 / 60,000 / 120,000 | 0.21 / 0.28 / 0.30 s |
| Upstream: the same page with one owner | 0.002 / 0.065 / 0.13 s |
| The fork: a page of 1,024 assets from the days it lies in, three owners | 0.002 to 0.009 s |
| Making the index, once | 0.28 s; the database grows by 14 MB |

## What is not known, and what this does not fix

1. **Nothing was measured on the iPad.** Every number here is from a debug build on a
   simulator on a Mac, whose processor, storage and memory are not an iPad's. The numbers
   compare two versions under the same conditions and show what grows with a library. The
   stalls of cause 1 in particular are longer in a simulator than on a device.
2. **Which cause the iPad met is not known.** All eight were found in the code and seven were
   reproduced; the diagnostics of the device say which apply (see below).
3. **No release or profile build was measured.** Flutter builds neither for a simulator, and
   a development build on the owner's phone was not installed without asking. The sizes of
   the gains in a release build on a device will differ.
4. **The device's photo library was not exercised.** The simulator's holds six photographs,
   and its permission prompt cannot be answered by a test: what a full sync and the comparing
   of a library of 100,000 photographs cost on the device was read in the code, not measured.
   Browse-only mode skips it; with the mode off it is upstream's, unchanged.
5. **The first sync is not faster.** It is bounded in memory, it no longer freezes the
   interface and the timeline fills while it runs, but 545,000 changes still take as long to
   write. Ending and continuing requests costs a little time (five extra requests in the test).
6. **On a slow line everything a jump asks for takes longer than with upstream** (a third
   longer at 80 ms and 20 Mbit/s), while the first screenful comes sooner. And one stall of
   0.4 to 0.75 s was seen in three of six runs when 2,000 new assets arrived at once; a
   profiled run did not show it and its cause was not found. The run on 150,000 assets of the
   code as released was free of it; a last run on the released commit with 50,000 assets was
   not (0.39 s when 2,000 assets arrived, 0.55 s when 3,000 changed).
7. **The scheduler does not know which tiles are on screen.** It takes the newest burst of
   requests from its middle outwards. At the very top of a timeline the middle of what was
   asked for is the lower edge of the screen, so the first row can come last of its burst.
8. **A viewer is not bounded by the settings.** A photograph that is opened is decoded as
   upstream decodes it; three large originals at a time is upstream's limit and unchanged.
9. **Other lists still use upstream's queries**: an album, a person, a place, favourites, the
   map. An album of 20,000 pages by position, as before. The fork's own timeline of chosen
   partner libraries without the user's own (a choice of libraries that leaves the user out)
   also pages by position; its days come from the query that cannot be starved.
10. **The engine's frame timings could not be checked in a test** (a test binding does not
   deliver them). The app counts its frames itself as well; on the device the diagnostics
   show both.
11. **The index is one more thing in upstream's database.** It is made by the fork at start
    and is not in upstream's schema. A future upstream migration may drop it (it is made
    again) or, if a column is renamed, make its statement fail (noted; the app works without).
12. **A slowed-down run was not achieved.** Giving the app only the Mac's efficiency cores,
    to see the order of things on a slower processor, did not take effect in the test set-up.
    Cause 2 therefore stands on the code and on a unit test, not on a run of the app.

## Acceptance on the device

What the simulator cannot say, the iPad can. In this order:

1. **Before changing anything**: open the app, note roughly how long until photographs show,
   then *Settings > Performance > Performance diagnostics > Copy diagnostics* and send the text.
   It says which device and how much memory iOS allows, how the session before ended (in use
   means a crash or a kill), how large the copy of the library is and how many photographs of
   the device the app knows, how long the timeline's queries and the syncs take, and how
   often the interface stood still.
2. **Browse-only mode**, if the iPad is only for viewing: turn it on, close the app, open it
   again, use it for two minutes, copy the diagnostics again. "Photos of this device known to
   the app" and the times of "A sync of the device library" in the first copy say whether
   this was the cause: large numbers there, and their absence in the second copy.
3. **Jumps**: drag the scrubber to five different years. Photographs within about a second
   each on the home network. "A page of the timeline" in the diagnostics says what each cost.
4. **Ten minutes of use**: scroll, open photographs and videos, search, open a smart
   collection, turn the iPad. Then copy the diagnostics: memory in use and at most, memory
   warnings, "Interface stood still".
5. **If it freezes or closes by itself**: open it again and copy the diagnostics at once. "The
   session before this one" says how it ended and with how much memory.
6. **If the timeline shows nothing**: after eight seconds a card offers *Diagnostics* and *Try
   again*. Copy the diagnostics before trying again.
7. **A first sync**, only if wanted (sign out and in again; saved searches and settings stay
   on the device): the timeline should fill while the line under the app bar counts the
   changes received, and scroll while it does.

What to look for in a copy, and what it would mean:

| In the diagnostics | Points to |
|---|---|
| "The session before this one: While in use" with memory near the limit, or memory warnings | Memory (causes 4 to 6). Try the memory-efficient profile |
| "Photos of this device known to the app" in the tens of thousands; long "sync of the device library" | The device's own library (cause 8). Browse-only mode |
| "Days of the timeline" or "A page of the timeline" slow, many of them counted slow | The database on this device (causes 2 and 3); say how slow |
| "Interface stood still" many times | What blocks the app's thread; the recent events around `interface.stalled` say when |
| "Failed" or many restarts under Synchronisation; errors by kind | The connection or the server; the kinds say which |
| A low cache hit rate after the second start | The cache on the device is too small or was emptied by iOS; raise "Cache on this device" |
