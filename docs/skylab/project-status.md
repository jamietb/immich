# SkyLab Photos – project status

Last updated: 28 December 2026.

## Summary

SkyLab Photos is on TestFlight for the internal testers. **Feature Release 002** added three
features on top of SL-001, all tested against a real Immich v3.4.2 server: the choice of libraries
for the whole app (SL-002), smart collections (SL-003) and advanced search filters (SL-004).
**Release 003** (on TestFlight since 10 December 2026) completes saved searches: what is saved is
chosen and shown, albums and an order in either direction are part of it, and every existing saved
search keeps working. **Release 004** (on TestFlight since 11 December 2026) corrects a fault of
003 that the owner reported: an ordered search no longer adds results among those already shown
while it is scrolled. **Release 005** (on TestFlight since 22 December 2026) makes the app ready for an
Immich v4 server: build 004 cannot search against one. It was found, fixed and checked on a copy
of the test server before the real server was touched. **The real server should be upgraded to
v4 only after build 005 is on the phone.** The owner did both and confirmed on 22 December
2026 that the server runs v4.0.1. **Release 4.0.1-001** (on TestFlight since 22 December 2026) moves the app itself
to upstream's v4.0.1 app code, with every SkyLab feature on top.
**Release 4.0.1-002** (on TestFlight since 22 December 2026) is "Advanced Search and Relevance 2.0": a smart search
is cut where its results stop fitting the search before any order is applied, which fixes the
fault the owner reported (a smart search for something, videos only, longest first, showed
unrelated videos first), and adds relevance presets, candidate limits, a second order, assets
taken out of a search by hand, and all of it for "View similar photos" and saved searches (SL-005).
**Release 4.0.1-003** (on TestFlight since 23 December 2026) corrects it: on the owner's real
library the relevance settings of 4.0.1-002 returned nothing more often than not. Three causes
were reproduced on the test server (which of them the real library met is not known); the
library is now measured on an even sample of itself, and a search says why it is empty, shows
its closest matches apart, and can be looked into with *Search diagnostics*.
**Release 4.0.1-004** (on TestFlight since 27 December 2026) is about speed and stability with a very large library
(SL-006): the owner reported that the app was slow, froze or did not show the library on an
older iPad Pro. Eight causes were found, all in upstream's app code, and seven reproduced with
a library of 150,000 to 250,000 assets on the test server; which of them the iPad met is not
known, and the build carries diagnostics to find out. New: Browse-only mode, performance
settings, performance diagnostics. [large-library.md](large-library.md)
**Release 4.0.1-005** (on TestFlight since 28 December 2026) is "View in timeline" (SL-007): the item in the viewer's
menu, which upstream's app answers by switching to the Photos tab at the header of the asset's
day, now shows that very asset, ringed, in the timeline that has it, a partner's library
included, on top of the search, album or collection it was opened from, to which the way back
returns unchanged. [view-in-timeline.md](view-in-timeline.md)
Releases from GitHub still need one credential from the account owner (see "Waiting for the
account owner").

| Item | State |
|---|---|
| Fork | https://github.com/jamietb/immich (public, fork of immich-app/immich), default branch `skylab/main` |
| Upstream base | tag `v4.0.1`, commit `276e3c4d6ad2090ae82fbd530a3cef6912ecae1a` (v3.4.2 up to release 005). What the fork never changed is exactly upstream's; `git diff --name-only v4.0.1 HEAD` lists the fork's own files and hooks only. |
| App identity | `uk.co.skylabcards.immich`, "SkyLab Photos", own icon, App Group, URL scheme. Unchanged. |
| SL-001 partner library search | Released in 001. Kept; its stored choice is carried over. |
| SL-002 global library filtering | Done and tested. [library-scope.md](library-scope.md) |
| SL-003 smart collections | Done and tested. [smart-collections.md](smart-collections.md) |
| SL-004 advanced search filters | Done and tested. [advanced-search.md](advanced-search.md) |
| SL-005 search relevance | Done and tested. [search-relevance.md](search-relevance.md) |
| SL-006 performance and large libraries | Done; tested on simulators with libraries of 10,000 to 250,000 assets. Not measured on the iPad it was asked for. [large-library.md](large-library.md) |
| SL-007 View in timeline | Done; tested on a phone and a tablet simulator with 1,329, 150,000 and 250,000 assets. Not measured on a device. The optional shortcut in the details panel is not done. [view-in-timeline.md](view-in-timeline.md) |
| Analysis and format | Clean (`dart analyze --fatal-infos`, `dart format`) |
| Unit and widget tests | 3,795 passed, 8 skipped (2,002 of them the fork's own, 74 of those for View in timeline; release 4.0.1-004 had 3,721 and 1,928) |
| Real-server tests | 87 passed (1 skipped) for release 4.0.1-005 on 28 December 2026, and for release 4.0.1-004 on 27 December 2026, as below. One of them (a smart search limited to an album) fails when it runs at the same moment as the test that ends and renews a partner's sharing; alone, or a moment later, it passes. 87 passed against the test server (Immich v4.0.1, Postgres 19, VectorChord 1.5.0): every kind of answer the app reads, sign-in, the whole sync stream, what the fork relies on in searches, and search relevance on the 1,097 clean photographs. 7 more (`relevance_quality_test.dart`) run 262 searches with answers and 32 without in five libraries of 13,040 labelled photographs through the app's engine and through the engine of release 4.0.1-002, with two CLIP models, on the index of a small server and on that of a large one. |
| Simulator tests of the real app | **Release 4.0.1-005, 28 December 2026: 10 runs passed in 8 files** on the simulator "SkyLab Photos Test" (iPhone 17, iOS 27.0): the nine of release 4.0.1-004 and the new `locate_ui_test.dart` (View in timeline from ten kinds of screen, [view-in-timeline.md](view-in-timeline.md)), which also passed on the simulator "SkyLab Photos iPad" (iPad Pro 13-inch), and with libraries of 150,000 and 250,000 assets there (`locate_big_ui_test.dart`). Before that: **Release 4.0.1-004, 27 December 2026: 9 runs passed in 7 files** (features, saved searches, relevance, the new performance test with a server taken away for 22 seconds, sign-out, partner search, and the regression pass three times), on the simulator "SkyLab Photos Test" (iPhone 17, iOS 27.0); the large-library probe ran on an iPad Pro 13-inch simulator as well ([large-library.md](large-library.md)). Before that: 8 runs passed (9 tests) against Immich v4.0.1, in 6 files, on 23 December 2026 for release 4.0.1-003: features, saved searches, relevance, sign-out, partner search, and the regression pass three times in a row. The relevance test failed three times before it passed, and each time it was right about something: its Balanced bound was that of release 4.0.1-002 (Balanced now returns all 33 motorbikes and 6 other pictures, where it returned 36 results); the relevance section of the filter sheet opened collapsed when the setting was Unrestricted; and the names of the actions on a selection were under the edge of the screen, because this screen's header had grown. The last two were faults of the app and are fixed. |
| Performance against release 001 | No measurable regression; searches within chosen libraries need no server request any more. [performance.md](performance.md) |
| Performance with a large library | Measured for release 4.0.1-004 on 10,000 to 250,000 assets next to release 4.0.1-003 and upstream v4.0.1: no stall during a sync or at a start where there were 41 s of them, a start in 0.3 s instead of 2.3 s, a jump in 0.4 s instead of 1.1 s (250,000 assets, simulator). [large-library.md](large-library.md) |
| CI (`SkyLab CI`) | The Linux job passes for release 4.0.1-005 on pull request 8 (commit `3211f9de8`: analysis, format, 3,795 tests; 12 min 44 s) and on `skylab/main` after the merge; the macOS job that builds the unsigned app was not given a runner (cancelled in the queue on the pull request, queued on `skylab/main`), and the same build passed on the Mac. Before that: both jobs pass for release 4.0.1-004 on pull request 7 (commit `8050afc7a`): the Linux job (analysis, format, 3,721 tests; 10 min 25 s) and, this time given a runner, the macOS job that builds the unsigned app. On `skylab/main` after the merge the Linux job passes again; the macOS job was cancelled in the queue and started again. Before that: the Linux job passes for release 4.0.1-003 (analysis, format, 3,640 tests; pull request 6, commit `2f20a8e03`). The macOS job (unsigned Release build) was queued for more than an hour on 23 December 2026 without being assigned a runner by GitHub (see "Open items"); the same unsigned build passed on the Mac for this release's code (89.5 MB). |
| TestFlight, release 001 | 3.4.2 (30402001), tag `skylab-v3.4.2-001`, in internal testing since 4 December 2026 |
| TestFlight, release 002 | 3.4.2 (30402002), tag `skylab-v3.4.2-002` on commit `083be681d`: uploaded, processed (VALID), "What to Test" set, available to the internal group "Internal Testies" since 4 December 2026. GitHub release published. |
| TestFlight, release 003 | 3.4.2 (30402003), tag `skylab-v3.4.2-003` on commit `ea77b120d`: uploaded, processed (VALID), "What to Test" set, available to the internal group "Internal Testies" since 10 December 2026. GitHub release published by the release script. |
| TestFlight, release 004 | 3.4.2 (30402004), tag `skylab-v3.4.2-004` on commit `9d5d50cc6`: uploaded, processed (VALID), "What to Test" set, available to the internal group "Internal Testies" since 11 December 2026. GitHub release published by the release script. |
| TestFlight, release 005 | 3.4.2 (30402005), tag `skylab-v3.4.2-005` on commit `b2b05fa56`: uploaded, processed (VALID), "What to Test" set, available to the internal group since 22 December 2026 |
| TestFlight, release 4.0.1-001 | 4.0.1 (40001001), tag `skylab-v4.0.1-001` on commit `66852f916`: uploaded, processed (VALID), "What to Test" set, available to the internal group since 22 December 2026 |
| TestFlight, release 4.0.1-002 | 4.0.1 (40001002), tag `skylab-v4.0.1-002` on commit `fe48e650d`: uploaded, processed (VALID), "What to Test" set, available to the internal group "Internal Testies" since 22 December 2026. GitHub release published. One uninterrupted `release.sh` run of 15 minutes (started 50 seconds after the owner unlocked the Mac). |
| TestFlight, release 4.0.1-003 | 4.0.1 (40001003), tag `skylab-v4.0.1-003` on commit `d7d5e0aa3`: uploaded, processed (VALID), "What to Test" set, available to the internal group "Internal Testies" since 23 December 2026. GitHub release published. One uninterrupted `release.sh` run of 17 minutes, started within a minute of the owner unlocking the Mac (four minutes after being asked); Apple listed and processed the build in four. |
| TestFlight, release 4.0.1-004 | 4.0.1 (40001004), tag `skylab-v4.0.1-004` on commit `4ed9e9fcf`: uploaded, processed (VALID), "What to Test" set, available to the internal group "Internal Testies" since 27 December 2026. GitHub release published. The code was merged and tested at 04:09; the signed build waited two and a half hours for the Mac's screen to be unlocked and started by itself at the unlock: one uninterrupted `release.sh` run of 13 minutes (3,721 tests, archive signed after 8 minutes, exported after 8, uploaded after 10; Apple listed and processed the build in 3). Not yet installed or tried on a device by anyone. |
| TestFlight, release 4.0.1-005 | 4.0.1 (40001005), tag `skylab-v4.0.1-005` on commit `fd034b057`: uploaded, processed (VALID), "What to Test" set, available to the internal group "Internal Testies" since 28 December 2026. GitHub release published. Merged at 18:54 with the screen locked; the owner unlocked it seven minutes after being asked and the release started by itself: one uninterrupted `release.sh` run of 17 minutes (3,795 tests, archive signed after 11 minutes as a full build, exported and uploaded after 13; Apple listed and processed the build in 4). Not yet installed or tried on a device by anyone. |
| Release from the Mac | Releases 002, 003 and 004 were each one uninterrupted `skylab/release/release.sh` run: checks, all tests (3,302 for 004), signed archive, export, validation, upload, processing, notes, tag, GitHub release. 18, 15 and 21 minutes (Apple took 10 minutes to process 004). Release 005 took 36 minutes: Apple listed the uploaded build only after 22 minutes (processing itself then took 3). Its "What to Test" text was set by a second run of the lane: `release.sh` had passed the notes file as a relative path, which the lane could not find from `mobile/ios`; the script now makes the path absolute and refuses a file that does not exist. Release 4.0.1-001 was one uninterrupted run again, 16 minutes (Apple processed it in 4), with the notes set by the run itself. |
| Release on GitHub | Workflow written; **cannot run yet**: it needs an App Manager API key and the signing identity as secrets |
| Server compatibility | Immich v4.0.1 (the baseline since 22 December 2026). Releases up to 004 need v3.4.2; release 005 works with both. [upstream-maintenance.md](upstream-maintenance.md) |
| Upstream watch | Runs daily. It reported v4.0.0 (issue 3, 19 December 2026). For v3.4.3 it pushed the integration branch and then failed, because the repository does not let workflows open pull requests; since 22 December 2026 it files an issue in that case. |
| Production server | Never contacted. No change of any kind. |

## Release 4.0.1-005 in short: View in timeline (SL-007)

**Asked for.** From a photograph or video opened anywhere (a search, a saved search, an album,
a partner's library), find that exact asset in its chronological timeline, browse what was
taken around it, and return to where one came from without repeating the search. For partners'
assets too, without changing the choice of libraries.

**Found.** Immich v4.0.1 has the menu item, on the web and in the app. The app's version
switches to the Photos tab, which closes the viewer and every page above the tabs; scrolls to
the header of the asset's day (or its month); and is offered for the user's own assets only,
never for a partner's. Nothing in the app could position a timeline on one asset.

**Built** (`mobile/lib/skylab/locate/`, four hooks in upstream files):

1. Where the asset lies is read from the app's database: two rows by ID, owners named.
2. Its position is the sum of the days before it, which the timeline knows, plus its place in
   its day, read from the timeline's own pages and picked out by ID. One page for an ordinary
   day; halving by time for a day of thousands; allowance for a month across time zones and
   for assets that share an instant.
3. The timeline is one the app has: its main timeline, or the library of the asset's owner
   for as long as the page is open, with a line saying whose it is. The stored choice of
   libraries is not written; nothing is sent to the server.
4. The grid jumps there, the row in the middle of the screen, and the tile is ringed for three
   seconds (still, with reduced motion).
5. The timeline opens above the screen the asset was opened from; going back returns to it as
   it was, with the asset ringed there. An asset without a place in a timeline is explained.

**Measured** (debug builds on simulators; nothing on a device): from the tap to the ring 0.35
to 0.87 s on the test server's library, phone and tablet, and 0.45 to 0.75 s with 150,000 and
250,000 assets, newest to oldest, of which 0.3 s is the viewer closing. In the app's database
with 160,000 and 410,000 records: 0.2 ms to know where an asset lies and one page (9 to 15 ms
on the Mac) for its position. No request of its own.

**Two faults the simulator found in the first version**, both fixed and both with a test: the
page changed the height of its timeline when the search ended, which at the very end of a
timeline made upstream's scrubber write state during layout; and going back while the asset
was still ringed left it unmarked on the screen it came from.

**Not done.** The optional shortcut in the details panel. Measurements on a device.

## Release 4.0.1-004 in short: performance, stability and large libraries (SL-006)

**Reported.** On a fourth-generation iPad Pro the app often did not load the library, was
extremely slow or could not be used.

**Found**, with a library of 150,000 to 250,000 assets in five accounts on the test server,
on unmodified upstream v4.0.1 exactly as on release 4.0.1-003:

1. The interface stood still while a sync filled the timeline (41 s in all at 250,000 assets)
   and at every start (0.9 s): the date of every day of the library was parsed again at every
   reload, twice.
2. The timeline's query for its days is abandoned and restarted at every commit of a sync (or
   of the device's own library being read), and takes 0.25 s for 150,000 assets on a Mac: on a
   slower device it need never finish while the writing goes on.
3. With partner libraries in the timeline every page of it sorted the whole library.
4. The answer of a first sync was held in memory until worked through (186 MB of 293 MB).
5. Thumbnails were requested up to 64 at once, in no order.
6. Nothing answered a memory warning.
7. A sync that failed was reported as complete and not tried again: with the server away for
   20 seconds during the first sync, the library stayed a third loaded.
8. The device's own photo library is read at every start whether or not it is backed up.

**Changed.** Each of them (see [large-library.md](large-library.md)); three small fixes of
upstream's taken ahead of its next release; and new: Browse-only mode, a Performance section
in the settings, and performance diagnostics with Copy and Share.

**Measured** (simulator, debug builds, 250,000 assets, release 003 → this release): frozen
during the first sync 41 s → none; a start shows thumbnails after 2.3 s → 0.3 s; a jump over
years 1.1 s → 0.4 s; thumbnail requests at once 64 → 16; the server's answer waiting in
memory unbounded → 24 MB; scrolling unchanged.

**Not known.** Nothing was measured on an iPad, and which cause the owner's iPad met is not
known. The first thing asked of the owner is the copied diagnostics.

## Release 4.0.1-003 in short: relevance settings that returned nothing

Reported by the owner on 23 December 2026 after testing build 40001002 on the real library:
"more often they return no results at all under Very strict, Strict, Balanced or Broad.
Switching to Unrestricted returns results."

| | |
|---|---|
| The fault | A smart search with a relevance setting returned nothing where the library holds what was searched for. |
| Causes, reproduced on the test server | (1) Immich builds its vector index in 256 lists or more from 128,000 embedded assets on and searches an eighth of them: a search then sees the part of the library nearest to it, and release 4.0.1-002 measured "the unrelated bulk" on that part. Of 117 searches with answers in two libraries of 5,000 everyday photographs, 45 came back empty at Balanced and 72 at Very strict (6 and 23 with the index of a small server). (2) A subject the library is full of widened the near side of the bulk and moved its centre. (3) The settings were chosen on 1,097 clean pictures of one thing each; everyday photographs stand out less. |
| Not known | Which of these the owner's library met. Nothing of that library was seen. The new search diagnostics say which: "Server's ranking reaches the whole library: No" is the first. |
| Fix | The library is measured on an even sample of 300 of its own assets, which the server ranks on request through the ordinary structured filter: exact whatever the index. The far side of the sample's distances is the yardstick; a library lopsided beyond what libraries are by nature has its near part set aside. Settings chosen anew on 13,040 labelled photographs in five libraries, with two models, on a calibration half and checked on the other. |
| Measured (ViT-B-32, 262 searches with answers) | Searches left empty at Balanced 6 (release 4.0.1-002: 37), at Broad 2 (10), at Strict 36 (52), at Very strict 77 (90); on the index of a large server the same today, and 69, 32, 87 and 117 for release 4.0.1-002. Balanced on the everyday libraries: precision 0.44 to 0.89 (before 0.52 to 0.95), recall 0.31 to 0.57 (0.17 to 0.39). With SigLIP2: empty at Balanced 10 (12); precision 0.56 to 0.82 (0.68 to 0.94), recall 0.62 to 0.88 (0.44 to 0.81). [search-relevance.md](search-relevance.md#measured-on-labelled-photographs) |
| New controls | *Custom*: a strictness of one's own on a scale of 21 positions, in words, never a percentage. *Best matches*: 10, 25, 50, 100, 250 or a number up to 2,000, with no judgement of fit. The candidate limit stays independent. |
| An empty result | Says which of six reasons it is. "Nothing stands out enough" shows the 24 closest matches apart, as pictures that are not results, with *Broaden*, *Best N matches*, *Unrestricted*, *Adjust relevance*. Nothing is put into an empty result. |
| Search diagnostics | A screen with what decided the last search (setting, sample, centre and spread, best match, threshold, counts, why it stopped, requests, time, warnings) and *Copy diagnostics*. No server address, account, names or asset IDs; the search text only when turned on. |
| Also found | Results a large server returns twice were counted as candidates; the end of the results was misplaced when two requests for one ranking did not see the same assets; every page boundary of a smart search loses a few results that belong before it (pages now start at a hundred, the best match is asked for apart). |
| Cost | 5.5 to 6.1 requests for a new text instead of 25 to 30, five of them sent together. Through a simulated network of 80 ms there and back: 227 ms at the median against 678 ms. [performance.md](performance.md) |
| Saved searches | A named setting keeps its name and position; new settings are stored as `custom` with a level or `bestMatches` with a number. Searches saved before relevance settings are unchanged. File formats and versions unchanged; fixtures of this release added. |
| Limits that remain | Very strict and Strict return nothing for many searches with Immich's default model (29 % and 14 % of the test searches with answers). A subject that is everywhere cannot be told from one that is nowhere. Balanced returns more that does not belong than before (2 to 6 results for a search with nothing to find, up to 32 with SigLIP2). One scale serves two models and suits neither exactly. |
| Test server | Four more accounts of labelled public photographs (`seed_realworld.py`), the index of a large library on demand (`big-index.py`), a proxy that delays (`delay-proxy.py`). |

## Release 4.0.1-002 in short: search relevance (SL-005)

Asked by the owner on 22 December 2026 ("Advanced Search and Relevance 2.0"): "Find genuinely
relevant assets first, then sort those qualifying assets by my selected sorting criteria."

| | |
|---|---|
| The fault | A smart search for something, videos only, longest first, showed unrelated videos first. |
| Cause | Smart search has no cut-off. The "whole" of an ordered smart search was its 1,500 best matches; for the videos of a library that is every video there is, sorted by length. The text was sent correctly; it never decided how many results were relevant. Reproduced on the test server before anything was changed (17 videos, three of motorbikes: an hour of a piano came first, the longest motorbike video eighth). |
| Fix | A ranked search ends where its results stop fitting the search, before any order (`mobile/lib/skylab/relevance/`). The same search returns the three motorbike videos, longest first. |
| How relevance is decided | Results carry no score, but a v4 cursor is a distance and the server takes one the app made. The app measures where the distances of a query lie over the whole library (the unrelated bulk) and keeps what lies far enough below it, in the bulk's own spread. Five presets: Very strict, Strict, Balanced (default), Broad, Unrestricted. No fixed distance (the models differ by 0.2), no percentages. Without readable cursors a preset is a number of best matches, and the screen says so. |
| Measured | 23 searches with answers and 4 without, on 1,097 labelled photographs, the app's engine against the real server. Balanced: precision 0.98, recall 0.89 (ViT-B-32); 0.97 and 0.91 (SigLIP2). Before: 0.07. Searches for something the library does not hold return 0 to 5 results at Balanced (0 to 13 with SigLIP2). Search by picture: precision 0.94 and 0.90 at Balanced. |
| Also new | Candidate limits (Automatic, 25 to 2,000, independent of the preset); what the screen says (results of candidates, limit reached with *Look at more*, nothing fits with *Broaden*, never by itself); a second order (*Then by*, best match first as the usual one for a smart search); *Take out of this search* on selected results; a default of one's own for new searches; the server applies more of a search itself (albums, any of several; type, place, camera, people, dates, rating). |
| Saved searches | Store the setting, the second order and what was taken out; exported and imported with them. **A search saved before has no setting and gets none**: it behaves as it was saved until it is edited. File formats and versions unchanged; fixtures of this release added. |
| Found on the way | The save dialog rebuilt a search from three of its parts and would have dropped the new ones (found while writing the simulator test, before any release). |
| Cost | About 30 small requests for a new text instead of one to three; the same time on the test server; another order of the same search asks nothing. Not measured on a real network. |
| Not built, and why | A query builder for several texts (the server cannot combine two texts; merging rankings on the device needs its own validation), search history and named presets, a separate list of weaker matches, a picture that is not in the library, cursor paging for searches saved without a setting. Video analysis was out of scope by decision. [search-relevance.md](search-relevance.md#not-in-this-release) |
| Hooks | 32, one more: the sheet of actions on a selection takes an action of the screen it is on. |
| Tests | 3,579 unit and widget tests (1,793 the fork's own, 126 more than release 4.0.1-001); 87 server tests; a sixth simulator test. |
| Test server | Rebuilt on Immich v4.0.1 itself (was v3.4.2 data upgraded on a copy), with an account of labelled photographs (`seed_relevance.py`) and a script that switches the CLIP model (`clip-model.py`). |

## Release 4.0.1-001 in short: the app on upstream's v4.0.1 code

Asked by the owner on 22 December 2026, with the server on v4.0.1 and release 005 working:
"How do we progress this now to use the 4.0.1 new app code and features?"

| | |
|---|---|
| Merge | Upstream v4.0.1 merged into the v3.4.2-based fork. The tag is no descendant of the v3.4.x patch releases, so the merge conflicted in 265 files and silently mixed 26 more. Rule applied to every path: what the fork never changed is exactly v4.0.1; a hooked file is v4.0.1 plus the hook ("Merging a major release" in [upstream-maintenance.md](upstream-maintenance.md)). |
| Hooks | 31, one fewer: the compatibility shim of release 005 and its hook are gone with the client that needed them. Three re-applied by hand where upstream rewrote the surroundings (the main timeline page, whose `Timeline` lost `topSliverWidgetHeight`; the thumbnail tile, rewritten to be leaner; `Info.plist`). |
| The fork's own code | Compiled against v4's app code and API client unchanged. Nine analyser errors, all in tests. |
| Toolchain | Flutter 3.47.9 (was 3.47.2), mise 2026.12.0 in CI, as upstream pins them for v4.0.1. |
| Baseline | v4.0.1, moved on purpose in its own commit after the owner confirmed the server. The "not available with Immich ..." notes of the advanced filters were checked against the v4.0.1 API (same fields as v3.4.2) and renumbered. |
| Version | 4.0.1 (40001001), tag `skylab-v4.0.1-001`: the version names the upstream app code a build is made from. The "app update available" marker that release 005 showed against a v4 server is gone. |
| Comes with upstream's v4 app | Passkey sign-in through the server's web page (it needs no associated domain, so it can work in the fork for the first time), AVIF decoding, upstream's fixes. **Not tested here:** passkeys and AVIF. |
| Not changed | Stored formats, the features, the identity. Page-by-page smart search on a v4 server is as in release 005: upstream's own v4.0.1 app still pages with `page`, so exact paging with the cursor is the fork's work and comes next. |
| Tests | On the v4.0.1 base: 3,453 unit and widget tests; 81 server tests and 7 simulator runs (11 tests) against Immich v4.0.1. |

## Release 005 in short: ready for an Immich v4 server

Asked by the owner on 22 December 2026: "Is it ok for me to update the server to Immich v4.0.1?"
With build 004 the answer was no.

| | |
|---|---|
| What was done first | The upgrade was rehearsed: Immich v4.0.1 on a copy of the test server's data (`skylab/test-env/rehearse.sh`), and the app as released run against it. |
| Fault in build 004 | v4.0.0 removed `albums`, `assets.total` and `assets.facets` from its search answers. The app's client (generated from v3.4.2) requires them and fails on the whole answer: every search the server answers (text, text in pictures, tags; upstream's own search screen too) ends in an error. |
| Fix | The three fields are put back, with the value v3.4.2 sent, before the client reads the answer (`mobile/lib/skylab/compat/server_compat.dart`, one call in upstream's `upgradeDto`). An answer of v3.4.2 is not touched. |
| Also found, not a fault of the app | v4 no longer cuts the pages of a smart search from one ranking (it dropped the tie-break and may answer pages by two different query plans). A long smart search read page by page can repeat a result (the app shows it once) or leave one out. Exact again only when the fork pages with v4's cursor (upstream's own v4 app still pages the old way, so this is the fork's work). |
| Checked and fine with v4.0.1 | Sign-in, the whole sync stream, timeline, viewer, albums, sharing, sign-out; 330 filter results by asset ID; saved searches; updating an asset (`PUT` is still accepted); the upload request the app sends for backup (replayed by hand); a session made on v3.4.2 is still valid. |
| A server upgraded under a signed-in app | `rehearse-signed-in.sh`: the app signs in and syncs on v3.4.2, the server is replaced by v4.0.1 on a copy of the data, the same app starts again: still signed in, same library, a change made on the new server arrives, a smart search shows results. |
| Not changed | The baseline (still v3.4.2: the app is built from its API and tested against it), stored formats, the features. |
| Visible with a v4 server | Upstream's version check marks the profile picture and says "app update available": the app (3.4.2) is older than the server. Nothing to install. |
| Tests | 7 new unit tests; 46 new server tests (`server_answers_test.dart`); a new simulator test (`upgrade_ui_test.dart`); every suite run against both server versions. |
| New tooling | `rehearse.sh` (a newer server on a copy of the data), `ui-tests.sh` (all simulator tests, one at a time), `rehearse-signed-in.sh`. |

After the real server has moved to v4: change the baseline on purpose and merge upstream v4
("After the real server has been upgraded" in [upstream-maintenance.md](upstream-maintenance.md)).

## Release 004 in short: an ordered search is never shown piece by piece

Reported by the owner on 11 December 2026 from release 003: with an order such as "Duration,
longest first", a search showed its first results and then, while scrolling, added more both
below and **among the results already shown**.

| | |
|---|---|
| Cause | A search the server answers (smart text, text in pictures, tags) comes in the server's order, a page at a time. Release 003 ordered the first screenful and sorted every further page in as the list was scrolled. It said "sorted among the best matches looked at so far", which was true and useless. |
| Not affected | Searches the device answers (no text, or file name / description text): the database returns those in order, complete. |
| Fix | Server results in an order of their own are fetched as a whole before anything is shown and ordered once: to the end for text in pictures and tags (20,000 per fetch, then *Keep searching*), the 1,500 best matches for a smart search, which has no end. The end of the list fetches nothing. *Include more matches* fetches the next 1,500 and orders the whole again. |
| Stored format | Unchanged. Saved searches need nothing. |
| Tests | 37 new unit and widget tests (`ordered_server_search_test.dart` and others). On the real server, in `saved_search_ui_test.dart` (with the number set to 500, since the test library holds 1,331 assets): the 500 best matches arrive at once, the list is identical after scrolling to its end, 1,000 after asking, and the whole ranking comes out in exactly the database's order. |

Decision of the owner (11 December 2026): **1,500 best matches** is where an ordered smart
search stops by itself (the first version of the fix had 500). The number is the only cut-off
there is, because the server gives no score: a larger one lets long videos that hardly match the
text come first, a smaller one misses matches. It is three requests of 500, and one constant
(`ScopedSearchLimits.wholeSmartMatches`); with chosen libraries or filters up to 10,000 results
are looked at for those 1,500.

## Release 003 in short: enhanced saved searches

An enhancement of SL-003 and SL-004, not a new feature. What a tester sees is in
`skylab/release/notes/skylab-v3.4.2-003.txt`.

| Area | What changed |
|---|---|
| Saving | The save dialog shows what is saved and has a tick box each for libraries, advanced filters and order. A search needs no text. *Details* shows a saved search in full. Editing ends in *Update* or *Save as new*. |
| Order | A field and a direction for every field (also shortest, smallest, oldest, lowest; date modified). Complete for searches the device answers; for smart searches it covers the best matches looked at, and says so. File size, rating and modified date now also order smart searches. |
| Albums | Stored by ID, shown under today's name. An album and the libraries are two restrictions. An album that is gone is reported and nothing wider is searched. Smart search is limited to the album on the server. |
| Stored format | Unchanged (version 1). Files as release 002 wrote them are fixtures of a test. |

Decisions:

- **With *All libraries*, an album search returns everything in the album**, also what members
  who are not partners added. The album gives access, the album page shows them, and the
  server's own album search returns them. With chosen libraries it is the intersection. Those
  members' assets appear with the album only.
- **Smart search has no cut-off**, so "the longest of the cat videos" has no exact meaning. The
  app orders the best matches it has looked at and says so; it does not pretend otherwise.
- **No format change for the new orders**: new names in the existing field. A build that does
  not know an order leaves that saved search alone.

Found on the way:

- A value read from the database as a type the driver cannot give (`num`): caught by the first
  database test of the new code, before any screen existed.
- Album searches went through the whole library (68 ms on 150,000 assets); they now start from
  the album (0.7 ms).
- The disk filled up: `mobile/.dart_tool/flutter_build` had grown to 9 GB (one build per set of
  test defines). Cleared; noted in `CLAUDE.md`.
- The simulator harness could sync only once per run, because it did not set up the background
  isolates as `main()` does. Fixed in the harness. This also settled release 002's open
  question about signing in again: the app refills its timeline, and a test now proves it.
- Upstream's `main.dart` had lost its CRLF line endings in the fork's first commit, making a
  three-line hook a 650-line diff. Restored.
- A debug-only Flutter assertion about duplicate hero tags comes from upstream's own tagging
  scheme when one asset is on screen in two tabs. Release builds are not affected; noted in
  `CLAUDE.md`.

## Feature Release 002 in short

What a tester sees is in `skylab/release/notes/skylab-v3.4.2-002.txt`. What was built:

| Feature | What it does | Where it stops |
|---|---|---|
| SL-002 | One choice of libraries for the timeline, map, places, people, videos, recently taken/added and search; search can keep its own; owner badge on other people's thumbnails | Memories and favourites are all-or-nothing for the own library; albums, trash, backup and the like are not filtered, on purpose |
| SL-004 | Advanced filters sheet: words, people, dates (also relative), place and radius, media, picture, video and file properties, camera, albums, rating, order | Not possible with v3.4.2 and shown as unavailable: excluding by meaning, frame rate, codec, HDR, flash, exposure compensation, "has tags", a relevance threshold. Screenshot and "edited" are disclosed estimates |
| SL-003 | A search saved as a smart collection that runs again when opened; follows the app's libraries or keeps its own; export and import as a file | On this device only, by design. Not visible in the official Immich app |

How they fit together: one choice of libraries → one search definition → one executor that asks
the app's own database whenever that gives an exact answer and the server only for what only the
server can do (smart ranking, text in pictures, tags). See [architecture.md](architecture.md).

Decisions made on the way are in the table under "Decisions"; found and fixed during testing:

- **Signing out reset a choice of libraries.** Sign-out empties the app's database, the partner
  list with it, and the fork took that for "these partners stopped sharing" and removed them
  from the stored choice. Release 001 had the same defect for its search choice. Found while
  chasing an error in the regression test. Now only the server's own answer removes a partner
  from a stored choice; a round trip through sign-out is a simulator test of its own.
- A timeline whose library changed kept rows of the old list (a `RangeError`). Found by the
  simulator test, not by unit tests. Scoped timelines are now replaced as a whole.
- The same error at sign-out, one run in three, with all libraries shown. Sign-out empties the
  database under the timeline that is still on screen; upstream's timeline can then ask for
  assets that were just deleted. Release 001 never showed it (0 of 7 runs); release 002's extra
  listeners on the partner list changed the timing. Two changes: with all libraries shown the
  fork's timeline parts ignore the partner list, and when sign-out begins the timelines are
  taken off the screen until it is over (one hook in `auth.provider.dart`). In the app the
  error was only ever a line in the log; in a test it fails the run.
- Eleven defects found by the test workstream before any simulator run, among them: closing the
  library sheet without a choice threw; a setting changed before the stored choices were read
  could discard the others; a failed device search counted as complete. All fixed, each with a test.
- The regression test assumed the three photos of a new album share a row. With the new test
  data they do not. The test now checks the album's contents, not the layout.

## Waiting for the account owner

Only releases **from GitHub** wait for anything (about 3 minutes). Releases from the Mac work now.

1. App Store Connect → Users and Access → Integrations → App Store Connect API → **+**: a key with
   the **App Manager** role (for example "SkyLab Photos CI"). Download the `.p8`, note the issuer ID.
2. On the Mac: `skylab/release/install-ci-secrets.sh --key ~/Downloads/AuthKey_<id>.p8 --issuer <issuer ID>`.
   macOS asks for the login password before it releases the Apple Distribution private key.

Why it cannot be done for the owner: only the account holder or an admin can create API keys, and
only on the website. The existing key has the Developer role, which Apple refuses for creating
provisioning profiles (HTTP 403, tried), and the GitHub workflow needs profiles of its own because
it cannot use the ones Xcode manages on the Mac.

Also for a person: install the build on an iPhone and check what no simulator can (camera-roll
backup, share extension, widget, background tasks, notifications).

## What the first release exercised

Release 001 was made on 4 December 2026 in pieces, because the app record did not exist when the
build was ready. Each step ran through the same scripts and lanes a normal release uses:

| Step | How it ran | Result |
|---|---|---|
| Register App IDs, App Group, profiles; archive | `release.sh --build-only` | Archive succeeded |
| Export the App Store IPA | `fastlane ios skylab_build export_only:true` | IPA signed with the team's Apple Distribution certificate |
| Create the app record | By the account owner on the website | `xcodebuild` refused to create it; Apple has no API |
| Validate | `skylab_beta skip_build:true` → `altool --validate-app` | "accepted the IPA for upload" |
| Upload and wait for processing | same lane | Processed in 5 minutes, state VALID |
| "What to Test" | same lane, second run | Set from the release notes |
| Internal distribution | same lane | Build reached the owner's existing group "Internal Testies" (automatic distribution) |
| Tag and GitHub release | The two commands `release.sh` ends with, by hand | `skylab-v3.4.2-001` |

Fixed on the way: the export method name fastlane accepts, the locked-screen handling, the
tester-group logic (the lane first created a second, empty group; it was removed again) and the
missing platform when setting "What to Test".

Release 002 then ran `release.sh` from start to finish in one go (18 minutes, Mac unlocked). One
step failed safely on that run: `gh release create` chose the upstream repository, as `gh` does
in a fork with no default set, and `--verify-tag` stopped it because the tag is not there. The
script now names the fork's repository; the GitHub release for 002 was published with the same
command and the right repository.

Not yet run: anything in the GitHub release workflow beyond its credential check.

## Decisions

| Decision | Reason |
|---|---|
| Reuse the existing fork `jamietb/immich` | An account can hold one fork of a repository. Its older branches (`main`, `dev`, `my-mods`, `feature/*`) were left untouched. |
| Default branch changed to `skylab/main` | Scheduled and manually started workflows only run from the default branch. |
| Upstream workflows removed on `skylab/*` | They need upstream's secrets and runners and build parts the fork does not ship. |
| Client-side owner filtering for SL-001 | v3.4.2 has no owner filter and no partner-specific search endpoint. See [partner-search.md](partner-search.md). |
| Searches answered by the app's own database whenever possible (release 002) | The database holds every asset the app may show, with owner and EXIF. That gives exact, complete, countable, offline results and is the only way to filter by owner without scanning the server's pages. The server is asked for what only it can do. |
| "All libraries" keeps upstream's exact request | A search with no fork feature in use must behave, and cost, exactly as upstream's. |
| A partner hidden from the timeline can be chosen by name | Their library is on the device. "All libraries" and "All partner libraries" still respect the timeline setting, and the app never changes that setting. |
| Release 001's stored choice becomes the search screen's own choice | It was a choice for search. Making it app-wide would have limited the timeline without the user asking. |
| No new table, column or index in upstream's database | A schema change means a migration to carry through every upstream release. Two versioned JSON files hold the fork's data; the existing indexes are enough (measured). |
| Smart collections are not synchronised | No new service, no recurring cost, nothing leaves the device. Export and import cover backup and moving. |
| Saved searches are read strictly | A condition this build does not know makes the collection unreadable instead of silently wider. |
| Unsupported filters are shown as unavailable | Faking them (file-name guesses for HDR, a made-up relevance score) would show results that are not what the filter says. |
| Scope stored in its own JSON file | No migration of upstream's database or key-value store; nothing for upstream merges to disturb. |
| Search errors shown as errors for every scope | Needed to tell "no results" from "request failed". The only behaviour change with the default scope. |
| `my.immich.app` associated domains removed | They authorise the official bundle ID only. |
| Commits use the GitHub no-reply address | The repository is public. Set in this clone's local git config only. |
| GitHub-hosted runners, no self-hosted runner | Free for a public repository, and a public repository should not reach the Mac's keychain. |
| No DCM (Dart Code Metrics) | Its licence covers the upstream repository only. |
| Existing Developer-role API key not worked around | Its limits look deliberate. Used for reading, validating, uploading, "What to Test" and the tester group, all of which Apple allows it. |
| Builds exported as internal-TestFlight-only | The app is for internal testers. Apple then refuses external testing and App Store submission for the build itself. |
| Any internal group with automatic distribution counts | The owner's group has its own name. The lane creates "SkyLab Internal" only when no such group exists. |
| Fork PR workflows need approval; default workflow token is read-only; issues enabled | Repository settings changed for safety and for upstream-watch reports. |

## Simulator

A dedicated simulator ("SkyLab Photos Test", iPhone 17, iOS 27.0) was created so the simulator used
by other projects is left alone.

- `integration_test/skylab/partner_search_ui_test.dart` passes there: the real app signs in through
  the normal login screen to the test server, backup is off, and every search result is checked by
  owner ID (all libraries, partner A only, a match that only appears on the second server page,
  smart search within partner A, all partners, reset, stored scope).
- The test replaces two things that raise an iOS photo-access prompt no test can answer: the
  gallery permission request and the sync of the device's own photo library. Server sync, login,
  search and the library sheet are the real ones. Simulator privacy grants (`simctl privacy`) did
  not suppress that prompt on iOS 27, and granting while the app runs terminates it.
- Coexistence: the unmodified upstream debug build and the fork were installed together.
  They are separate apps with separate containers:

  | Bundle ID | Name | App Group |
  |---|---|---|
  | `app.futo.immich.debug` (upstream) | Immich-Debug | `group.app.immich.share.debug` |
  | `uk.co.skylabcards.immichdev.debug` (fork) | SkyLab Debug | `group.uk.co.skylabcards.immich.debug` |

- `integration_test/skylab/regression_ui_test.dart` also passes there (4 December 2026). It covers
  the screens the fork did not change, and compares the app with the server by ID:

  | Area | What is checked |
  |---|---|
  | Timeline | Holds exactly the server's 1,261 assets: 1,217 own, 22 + 22 from the two partners shown in the timeline, none from anyone else. Scrolls, and the Photos tab returns to the top. |
  | Viewer | Opens the tapped asset, swipes to the next one, closes. |
  | Shared link for a photo | Created from the viewer menu; the server holds one new link with exactly that asset. |
  | Albums | Album created with three chosen photos; the album page, the app's database and the server agree on name and contents; it appears in the album list. |
  | Shared link for an album | Created from the album menu; the server holds one new link for that album. Both links appear under Library → Shared links. |
  | Partners | Library → Partners lists the outgoing share only. A partner's library holds only that partner's 22 assets. |
  | Backup | Backup, Backup Options and album selection open; backup is still off afterwards. |
  | Sign-out | Returns to the login screen. |

  The test deletes the album and links it created; the 30 server tests pass again afterwards.

- `integration_test/skylab/features_ui_test.dart` (release 002) passes there. First it asks the
  app's database, through the same search code the screens use, for every one of 67 filter cases
  in five sets of libraries and compares the 330 answers with `expectations.json` by asset ID
  (no mismatch; one case, trashed assets, is not something the app searches). Then it drives the
  UI: the app is limited to one partner; the timeline holds exactly that partner's assets and
  shows the owner badge; the viewer stays inside them; search follows the app, then gets its own
  choice without moving the timeline; the Advanced sheet is filled in (videos of five seconds or
  more) and the results match; the search is saved, appears on the Albums tab, opens with the
  same assets, follows or keeps its libraries, exports a file with the definition and nothing
  else, and is deleted without the server losing an asset. A second test restarts the app and
  finds the choices and the collection still there.
- The numbers in the regression table above are from release 001's data. With the assets added
  for release 002 the timeline holds 1,311 (1,247 own, 34 and 30 from the two partners).

Not covered by automated simulator tests: choosing device albums and switching backup on (the
photo-library permission is stubbed, see above), uploads, the share extension, the widget,
background tasks and notifications. Those need a real iPhone.

## Open items

- **Acceptance on the devices, release 4.0.1-005** (the list is in the TestFlight notes): View
  in timeline from a contextual search, from an advanced search with a relevance setting and
  an order, from a saved search, and for a partner's photograph; the way back; on the iPad in
  both orientations. Wanted back when something is off: where the asset was opened from and
  roughly how old it is.
- **SL-007, not done**: the shortcut in the details panel (optional in the brief; the date row
  there already edits the date on a tap); nothing was measured on a device; the memory
  viewer's button does the same as the menu item and was not pressed in a test (the test
  server has no memory); landscape was laid out in widget tests and not turned on a simulator;
  upstream's own item was not timed next to this one.
- **Acceptance on the iPad, release 4.0.1-004** (the list is in the TestFlight notes and in
  [large-library.md](large-library.md#acceptance-on-the-device)): how long until photographs
  show; *Settings > Performance > Performance diagnostics > Copy diagnostics* before changing
  anything; Browse-only mode if the iPad only shows the library; jumps with the scrubber; ten
  minutes of use; and the diagnostics again after a freeze or a kill. **The copied text is the
  evidence that is missing**: the device, what iOS allows it, how the session before ended,
  how many photographs of the device the app knows, and how long the timeline's queries take
  there.
- **SL-006, not done**: a release or profile build was not measured (none can be built for a
  simulator, and a development build was not put on the owner's phone without asking: with a
  go-ahead, the phone that is paired with the Mac could run one against the test server over
  the home network); the device's photo library was not exercised with more than six
  photographs; a slowed-down run of the app did not take effect; one stall of about half a
  second when 2,000 new assets arrive at once was seen in three of six runs and not found (the
  last run on the released commit, with 50,000 assets, showed it again: 0.39 s when 2,000
  arrived and 0.55 s when 3,000 changed);
  albums, people, places and the fork's partner-only timeline still page by position.
- **Acceptance on a real iPhone, release 4.0.1-001** (the list is in the TestFlight notes): the
  build installs over 005 and opens signed in with the library there (an update over an older
  build runs upstream's database migrations, which no test here runs on a device); saved
  searches and the choice of libraries are as before; backup of a new photo; and, not tested
  here at all, passkey sign-in and AVIF pictures.
- **Acceptance on a real iPhone, release 4.0.1-003** (the list is in the TestFlight notes): a
  search that returned nothing in build 40001002 at Balanced returns results; Strict and Very
  strict return fewer, or none with the closest matches shown apart; a search for something
  the library does not hold returns few results or none at Strict; *Custom* and *Best
  matches*; and *Search diagnostics → Copy diagnostics* for one search that still looks
  wrong. **The copied text is the evidence that is missing**: which of the three causes the
  real library met is not known, and the line "Server's ranking reaches the whole library"
  says whether it was the first. It also names the server's model when the account is an
  administrator's, which decides whether the scale is on the strict or the loose side there.
- **One scale of strictness serves two models and suits neither exactly**: strict for
  ViT-B-32 (Very strict and Strict empty for 29 % and 14 % of the test searches with
  answers), loose for SigLIP2 (Balanced right for 56 to 82 results in 100). If the real
  library shows one of the two, the scale is two numbers in `RelevanceRules` (`loosestScore`,
  `scorePerLevel`); change them only with `relevance_quality_test.dart` on both models and
  both indexes, as [search-relevance.md](search-relevance.md) records. A scale per model
  would need a way to learn the model that every account has; only an administrator's does.
- **Acceptance on a real iPhone, release 4.0.1-002**: the reported case (a text, videos only,
  longest first: only videos that show it) was not reported on again; the owner's report on
  that build was the empty results that release 4.0.1-003 corrects. *View similar photos*
  and an older saved search unchanged are still to be confirmed on the phone.
- **The header of the search screen is tall**: the search field, two rows of chips and up to
  eight lines about what the search did leave about half of a 6.3-inch screen to the
  results. It is fixed above the list, as upstream's is. Letting the lines scroll away with
  the results (as the saved-search screen does) would give the space back; not done in a
  corrective release.
- **The disk of the build Mac was down to 1.8 GB on 23 December 2026** after the simulator
  runs; `mobile/.dart_tool/flutter_build` and the simulator products under `mobile/build/ios`
  were removed (5 GB free). The labelled photographs under `skylab/test-env/.state/datasets`
  (2.8 GB) can go too: the test server holds them, and `seed_realworld.py` downloads them
  again for a new one.
- **Searches saved without a relevance setting still page by number**, so on a v4 server a long
  one can leave out a result near a page border (nothing is shown twice). Editing one and
  choosing a preset moves it to the new path.
- The integration branch `skylab/upstream/v3.4.3` that the watch pushed on 17 December 2026 is
  obsolete (the app is on v4.0.1) and can be deleted.
- One sign-in in a simulator run against v4.0.1 did not reach the main screen within 120
  seconds (22 December 2026, once in about 40 sign-ins against v4.0.1; none in about 15 against
  v3.4.2). The server logged nothing and has no sign-in limit. It did not recur with
  diagnostics added to the harness (`SKYLAB_SIGN_IN` in the log says why, next time). Cause
  unknown.
- **Acceptance on a real iPhone, release 004** (the list is in the TestFlight notes): a text
  search in an order of its own on the real library: one wait, then the results; nothing is
  added or moves while scrolling to the end; *Include more matches* at the end adds the next
  1,500. The real library is where 1,500 best matches and three requests are first seen at
  their real size and speed (the test library holds 1,331 assets).
- **Acceptance on a real iPhone, release 003** (the list is in the TestFlight notes): a search
  saved with an album, filters and "longest first" is the same after closing and opening the
  app; the collections saved with release 002 still open and show the same; an order by
  duration or file size on a real, large library (the test server has 1,329 assets). The speed
  probe on the simulator was not repeated for 003 ([performance.md](performance.md)).
- **Acceptance on a real iPhone, release 002** (the list is in the TestFlight notes): the library
  choice surviving a restart; the Files picker and share sheet for importing and exporting smart
  collections, which no simulator test can drive; scrolling a real library with the owner badge
  on; and, still open from release 001, camera-roll backup, the share extension, the widget,
  background tasks and notifications.
- ~~Signing in again without restarting the app~~ Settled on 9 December 2026: it was the test
  harness, not the app. The harness did not set up the background isolates the way `main()`
  does, so only the first sync of a test run worked. With that fixed, `signout_ui_test.dart`
  signs out and in again and the timeline refills with exactly the chosen library.
- Not built in release 002, by decision or by limit; each is in the capability matrix: picking a
  radius on a map (a place is looked up by name or typed as coordinates instead); frame rate,
  codec, HDR, flash, exposure compensation, "has tags" and a relevance threshold (Immich v3.4.2
  does not give the app the data); narrowing memories or favourites to partners (the server
  builds both from the own library only).
- A stored choice of libraries written by release 001 is rewritten in the new shape when the
  account next saves a choice; until then it is read in the old shape. Nothing to do.
- GitHub releases: the secrets above, then start "SkyLab Release" by hand with *Upload* unticked
  for a first signed trial build. Expect to fix small things on that first run.
- The Xcode-managed store profiles expire on 21 November 2027 together with the distribution
  certificate. Xcode renews them during a release from the Mac.
- The upstream watch's branch push may be refused by GitHub when upstream history touches
  workflow files ([upstream-maintenance.md](upstream-maintenance.md)). The push for v3.4.3 (17
  December 2026) went through; that release touched no workflow file.
- GitHub's hosted macOS runners can be slow to start. On 1 December 2026 three attempts at the iOS
  job were dropped after 15 minutes in the queue ("capacity constraints" on macOS arm64 runners); the
  fourth ran and passed. On 22 December 2026 (release 005 commit) four attempts in a row were
  dropped; the job is to be run again until a runner takes it. The same on 9 December 2026 for the release 003 commit: two attempts
  dropped, the third ran on 10 December and passed (the same unsigned build had meanwhile been run
  on the Mac). And on 11 December 2026 for the release 004 commit: the first attempt dropped, the second ran
  and passed.
  Re-run a job that was not picked up. The runner label can be changed with
  the repository variable `SKYLAB_MACOS_RUNNER` (unset means `xcode-27`, the image upstream uses).
- Local Xcode is 27.2; upstream and CI use 27.1. No difference seen so far.
- Upstream's own location, camera and people chips still list values from all libraries
  ([partner-search.md](partner-search.md)). The pickers in the Advanced sheet list what is in the
  libraries being searched.

## Incident log

- 4 Dec 2026: the first signed build was started while the Mac's screen was locked. macOS locks
  the keychain that holds Xcode's account together with the screen, so `xcodebuild` failed with
  "No Accounts" and removed the account's entry from Xcode's account list (twice; the entry was
  put back once in between, to the value it had). The system log shows no deletion of the
  credentials themselves. `release.sh` now refuses to start with a locked screen, and the release
  lanes wait for an unlocked screen before the archive and export steps.

- 1 Dec 2026: while the test environment was being built, the active Docker context on the Mac
  was reset from `colima-skylab-ios` to `default` for about a minute by a `colima stop` side
  effect, then restored. Nothing ran in the other project's containers. The test-env scripts now
  guard against it.

## Test environment

`rehearse.sh up vX.Y.Z` starts a newer Immich on a copy of the data, at the same address, with
the test server stopped (compose project `skylab-immich-rehearsal`; `rehearse.sh drop` deletes
the copy). `ui-tests.sh` runs the simulator tests against whichever of the two is up.

`skylab/test-env`: Colima profile `immich-test`, Immich v3.4.2 on `http://127.0.0.1:2283`, seven
synthetic users, about 1,370 synthetic assets (1,311 of them in the test account's timeline),
with `expectations.py` computing from the server's own data what each of 67 filters must find for
five sets of libraries. It uses about 5 GB of RAM while running; stop it with
`skylab/test-env/down.sh --vm`.
