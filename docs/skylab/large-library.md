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

### 2. A timeline that shows nothing while the database is written to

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
minute instead of 1,200 times.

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
request; what has to be fetched goes out a few at a time (4 to 12, following how fast the
server answers), the newest burst of requests first and each burst from its middle outwards,
which is where the screen is; a request cancelled while it waits is never sent. 12 to 13
requests are under way at most in the same runs. How far ahead a timeline builds its rows
follows how many tiles a screen holds (about 120 tiles in all, between half a screen and two)
instead of always two screens.

### 6. No answer to a memory warning, and budgets that do not know the device

**Found.** Nothing in the app reacted to a memory warning of iOS beyond what Flutter does by
itself. The cache of decoded images allows 100 MB for thumbnails plus two caches of five
large images each, on every device.

**Done.** A memory warning lets decoded images that are not on screen go, drops search
results that could be read again, and halves the image budget (and decodes thumbnails at
three quarters of their size, where the setting allows) until the app next comes to the
front. The budget itself follows what iOS allows the process (`os_proc_available_memory`): a
twentieth of it, between 64 and 192 MB, in the automatic profile.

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
| Profile: Automatic | Decoded thumbnails kept: a twentieth of what iOS allows the process, 64 to 192 MB. Thumbnail requests at once: 4 to 12, following the server. Rows built ahead: about 120 tiles in all. Cache on the device: a tenth of the free storage, 1 to 4 GB |
| Profile: Memory-efficient | 48 MB of decoded thumbnails, 4 requests at once, half a screen ahead, thumbnails decoded at three quarters of their size, 1 GB on the device |
| Profile: High performance | A tenth of what iOS allows (128 to 384 MB), 12 requests at once, two screens ahead, a fifth of the free storage (2 to 8 GB) on the device |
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

MEASUREMENTS

## What is not known, and what this does not fix

LIMITS

## Acceptance on the device

ACCEPTANCE
