# SkyLab Photos – feature register

Every change the fork makes on top of upstream Immich is listed here.

| ID | Name | Status | First release | Details |
|---|---|---|---|---|
| – | Independent app identity (bundle IDs, App Group, URL scheme, icon, name) | Done | `skylab-v3.4.2-001` | [signing.md](signing.md) |
| SL-001 | Partner Library Search Filtering | Done, tested | `skylab-v3.4.2-001` | [partner-search.md](partner-search.md) |
| SL-002 | Global Library Filtering | Done, tested | `skylab-v3.4.2-002` | [library-scope.md](library-scope.md) |
| SL-003 | Saved Searches and Smart Collections | Done, tested | `skylab-v3.4.2-002` | [smart-collections.md](smart-collections.md) |
| SL-004 | Advanced Search Filters | Done, tested | `skylab-v3.4.2-002` | [advanced-search.md](advanced-search.md) |
| SL-005 | Search Relevance: relevance before order, strictness settings (named, custom, a number of best matches), candidate limits, a second order, assets taken out by hand, weaker matches shown apart, search diagnostics, search by picture with all of it | Done, tested | `skylab-v4.0.1-002`; measured anew in `skylab-v4.0.1-003` | [search-relevance.md](search-relevance.md) |
| SL-006 | Performance, Stability and Large Libraries: a timeline that is neither frozen nor starved by a sync, pages read by day, a sync whose answer is bounded in memory and that says when it failed and tries again, a scheduler for thumbnail requests, memory budgets that follow the device and a memory warning, Browse-only mode, performance settings, performance diagnostics to copy or share, and a way to test libraries of 10,000 to 250,000 assets | Done, tested on simulators; the iPad it was asked for has not been measured | `skylab-v4.0.1-004` | [large-library.md](large-library.md) |
| SL-007 | View in Timeline: the viewer's "View in timeline" finds the asset itself (not the header of its day), ringed and in the middle of the screen, in the timeline that has it: the app's main timeline, or the library of its owner for the occasion when that is a partner outside the libraries the app shows (the choice of libraries is not touched). Offered for partners' assets too. The timeline opens above the screen the asset was opened from, so the way back returns to the search, album or collection as it was. An asset without a place in a timeline is explained. Found with two rows by ID and one page of its day, whatever the size of the library | Done, tested on simulators (phone and tablet) with 1,300 to 250,000 assets; not measured on a device | `skylab-v4.0.1-005` (pending) | [view-in-timeline.md](view-in-timeline.md) |

## Enhancements to existing features

| Feature | Enhancement | Release | Details |
|---|---|---|---|
| SL-003, SL-004 | **Enhanced saved searches.** Save dialog with separate choices for libraries, advanced filters and order, with summaries and the full configuration; details view of a saved search; editing with *Update* and *Save as new*. Order as field and direction for every field (shortest, smallest, oldest, lowest; date modified). Albums: current names, unavailable albums reported and never replaced by a wider search, everything in the album under *All libraries*, smart search limited to the album on the server. Every order also for smart searches (file size, rating and modified date read from the device). Album searches start from the album (68 ms → 0.7 ms on 150,000 assets). | `skylab-v3.4.2-003` | [smart-collections.md](smart-collections.md), [advanced-search.md](advanced-search.md) |
| SL-004 (and SL-003) | **Fix: an ordered search is never shown piece by piece.** In release 003 a smart search (or text in pictures, tags) in an order of its own showed the first results fetched and sorted every further page in while the list was scrolled, so results appeared above ones already on screen. Server results in an order of their own are now fetched as a whole before anything is shown (to the end; for a smart search its 1,500 best matches), ordered once, and extended only by *Include more matches*. Searches the device answers were complete before and are unchanged. | `skylab-v3.4.2-004` | [advanced-search.md](advanced-search.md#order-and-relevance) |
| All (SL-001, SL-003, SL-004 most) | **Ready for an Immich v4 server.** Immich v4.0.0 removed three fields from its search answers; a v3.4.2-based app then fails on every search the server answers. The app now reads the answers of v3.4.2 and v4.0.1. Found, fixed and checked by rehearsing the upgrade on a copy of the test server before the real server was touched; the rehearsal is now a script and a test set. | `skylab-v3.4.2-005` | [upstream-maintenance.md](upstream-maintenance.md) |
| All | **On upstream's v4.0.1 app code.** The fork merged with upstream v4.0.1: every feature unchanged on the new base, the release 005 shim removed, the server baseline moved to v4.0.1. | `skylab-v4.0.1-001` | [upstream-maintenance.md](upstream-maintenance.md) |
| SL-004 (and SL-003) | **Fix: a smart search in an order of its own showed unrelated results.** "A motorbike, videos only, longest first" returned every video of the library, longest first: the "whole" of a smart search was its 1,500 best matches, which for a small set is everything there is. A smart search is now cut where its results stop being relevant before any order is applied (SL-005). Searches saved before keep their behaviour until they are edited. | `skylab-v4.0.1-002` | [search-relevance.md](search-relevance.md#the-fault-that-was-reported) |
| SL-005 | **Fix: relevance settings returned nothing on a real library.** Release 4.0.1-002 measured what a search is unrelated to on the server's own ranking, with both its sides, and with settings chosen on clean pictures of one thing. On a server with 128,000 assets or more that ranking is the part of the library nearest to the search; in a library full of a subject the subject moved the yardstick; and everyday photographs stand out less than clean ones. Each returned nothing at every setting. The library is now measured on an even sample of itself that the server ranks on request (exact on any server, 6 to 9 requests for a new text instead of about 30), on its far side, with settings chosen on 13,000 labelled everyday photographs and two models. New: a strictness of one's own on a scale, a number of best matches, the closest matches that did not qualify shown apart, an empty result that says which of its reasons it is, and search diagnostics to copy. | `skylab-v4.0.1-003` | [search-relevance.md](search-relevance.md#what-went-wrong-in-release-401-002) |

A release tag in "First release" means that build is on TestFlight. "(pending)" after it means the
code is merged but not uploaded yet; see [project-status.md](project-status.md).

## Adding a feature

1. Take the next ID (`SL-002`, …) and add a row above.
2. Branch `skylab/feature/SL-002-short-name` from `skylab/main`.
3. Put the code in `mobile/lib/skylab/<feature>/` and the tests in `mobile/test/skylab/<feature>/`.
   Prefix new translation keys with `skylab_` in `i18n/en.json`.
4. Touch upstream files only for hooks. Mark each with `// SKYLAB(SL-002): why`, and add the file
   to `skylab/upstream/hooks.txt`.
5. Add `docs/skylab/<feature>.md` if the feature has behaviour worth explaining (API limits,
   trade-offs, how it was tested).
6. Run the checks in `CLAUDE.md`, open a pull request into `skylab/main`, and release with
   `skylab/release/release.sh` once it is merged.
