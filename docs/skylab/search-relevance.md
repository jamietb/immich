# SL-005 – Search relevance

A smart search finds what fits a text (or a picture) first, and only then puts what it found in
the order that was asked for. This document says what went wrong before, how relevance is
decided, what the app asks the server for, how well it works on labelled photographs, and what
it cannot do.

Code: `mobile/lib/skylab/relevance/`. Tests: `mobile/test/skylab/relevance/`,
`mobile/test/skylab/e2e/relevance_quality_test.dart`,
`mobile/test/skylab/e2e/relevance_server_test.dart`,
`mobile/integration_test/skylab/relevance_ui_test.dart`.

## The fault that was reported first

*A smart search for something, videos only, longest first, shows many videos that have nothing
to do with the search.*

**Cause.** Immich's smart search has no cut-off. It ranks every asset the request covers by how
near it is to the text and returns the ranking page by page; the last asset of the library is
as much "a result" as the first. As long as the results are shown in the server's order that
does no harm: the good ones lead. An order of one's own changes that. Up to release 4.0.1-001
the app fetched the "whole" of an ordered smart search, which for a ranking without an end was
its 1,500 best matches, and sorted those. With "videos only" on a library of fewer than 1,500
videos that is **every video there is**, sorted by length.

**Fix (release 4.0.1-002).** A ranked search is cut where its results stop being relevant
*before* any order is applied. That is still what happens. What decides "where they stop being
relevant" is what release 4.0.1-003 replaced.

## What went wrong in release 4.0.1-002

*On a real library, searches more often than not returned nothing at Very strict, Strict,
Balanced or Broad. Unrestricted returned results.*

Release 4.0.1-002 measured where "the bulk of the library's distances" lies for a search, and
kept what lay far enough below it: 3.5 spreads for Broad up to 5.5 for Very strict. When the
best match itself was not that far below, the search ended there with nothing. That last step
is where the empty answers came from, and it was not wrong in itself: with that threshold,
nothing qualified. What was wrong is what the threshold was measured against, in three ways.
All three are reproduced on the test server (`relevance_quality_test.dart` runs the engine of
release 4.0.1-002 beside today's on every test search).

**1. On a large server the app measured the wrong thing.** Immich keeps one vector index for
the smart search of every account on a server. Below 128,000 embedded assets the index is one
list and a search looks at all of it. From 128,000 on the server builds 256 lists or more and
looks at an eighth of them per search (`targetListCount`, `targetProbeCount` in
`server/src/repositories/database.repository.ts`): its ranking then holds only the assets in
the lists nearest to the search, a tenth to a fifth of an account's library in the test. The 27
requests that traced "the bulk of the library" traced that part: the one most like the
search, against which the best match is nothing special. With the test server's index built
as for 107,000 assets (`skylab/test-env/big-index.py`), same photographs, same searches:

| Searches with something to find that returned nothing (of 117, in two libraries of 5,000 everyday photographs each) | Very strict | Strict | Balanced | Broad |
|---|---|---|---|---|
| Release 4.0.1-002, ViT-B-32, small server (the index is one list) | 23 | 10 | 6 | 0 |
| Release 4.0.1-002, ViT-B-32, index as for 107,000 assets | 72 | 55 | 45 | 18 |
| Release 4.0.1-002, SigLIP2, small server | 7 | 2 | 1 | 0 |
| Release 4.0.1-002, SigLIP2, index as for 107,000 assets | 58 | 48 | 45 | 22 |
| Today, ViT-B-32, index as for 107,000 assets | 20 | 4 | 1 | 0 |
| Today, SigLIP2, index as for 107,000 assets | 4 | 2 | 2 | 0 |

Where release 4.0.1-002 did return something on that index, it found 4 to 16 % of what there was
at Balanced with ViT-B-32 (today 36 to 56 %). An account that holds a small share of such a
server's assets is not affected: the database then searches it exactly (the three smaller test
libraries were).

**2. A subject the library is full of moved the yardstick.** The bulk was measured with both
its sides. Assets that fit a search lie on the near side; where there are many of them they
widen that side and pull the middle towards themselves, and then even the best of them is not
far below the middle. "people" in a library where a third of the photographs show people had
a best match 3.8 spreads below the centre: nothing at Very strict, Strict or Balanced. In a
library of 451 photographs of which 156 show trains, "a train" had 2.3.

**3. The settings were chosen on photographs that are not like a library.** 1,097 clean
pictures of one thing each, where what fits lies 6 to 10 spreads below the bulk. In everyday
photographs (several things in a picture, clutter, small subjects) it lies 3.5 to 7, and for
broad subjects ("food", "sport", "children") lower still. The same settings that found 89 %
of what there was on the clean pictures at Balanced found 25 to 36 % in a library of everyday
ones and left 4 of its 78 searches empty, and 18 of 80 in a library with documents, dark
pictures and bursts, on a server whose index was *not* the problem.

**What is not known.** Which of these the reported library met has not been seen: nobody but
its owner can look at it. The first needs a server with 128,000 embedded assets or more over
all its accounts; the others need nothing special. The search diagnostics (below) say which:
"Server's ranking reaches the whole library: No" is the first.

Also looked at, and what came of it:

| Suspect | Finding |
|---|---|
| The early exit at the best match | The mechanism of every empty answer, and correct for the threshold it was given. Kept: a search whose best match does not qualify has no results. What follows it is now shown apart. |
| The bell fitted to the density | Not the fault where the ranking is exact and the library plain: the clean set gives today what it gave when released. It measured the wrong thing on a partial ranking (cause 1) and with a common subject (cause 2), and took 27 requests. Replaced: three readings of a sample of 300 give the spread with a standard error of 9 %. |
| The stand-in estimate when the fit failed (a quarter of the bracket) | Seldom used on the test libraries, and a guess where it was. Gone with the fit. |
| Skewed and many-peaked libraries | The real problem behind cause 2. The far side of the distances is measured now, and a library that is lopsided beyond what libraries are by nature has its near part set aside. |
| Near-duplicates (bursts) | A burst is a spike in the density a small probe sees. No longer measured that way; a search by one picture of a burst of nine finds the other eight (0.94 to 1.00 of them, by setting and model). |
| The approximate vector index | Cause 1. |
| Another model | The released engine did far better with SigLIP2 than with ViT-B-32 on an exact ranking (1 of 78 searches empty at Balanced against 4, and twice the recall), because that model sets what fits further apart. One scale of settings now has to serve both; see the measurements. |
| Searches limited to albums or to a partner's library | No fault of their own: they were judged against the same bulk, and failed with it. |
| What was kept for three minutes | Not a cause. A search asked twice gives the same answer; that is what it is kept for. |
| Where the cut was placed | A fault of its own, found on the way: two requests for the same ranking do not always see the same assets on a large server, the request that names "the first results beyond the threshold" then names assets the ranking as it was read does not hold, and the whole page was kept. Now the page is read again in halves with the server's own cursors until the end is found. |
| Results that came twice | Also found on the way: on a large server a ranking repeats assets more often than was allowed for, and a repeat counted as a candidate. Each asset is a result once. |

## How a search is carried out

One path for every search: the search screen, the filter sheet, saved searches and "View
similar photos" all run through `SkylabSearchExecutor`. For a ranked search with a relevance
setting the steps are:

1. **What is searched.** The chosen libraries, the albums the search is limited to or kept out
   of, and every condition the server can apply itself go into the request, so that the server
   ranks the right assets (`ranked_request.dart`).
2. **The ranking.** The server orders those assets by distance to the text or picture. The app
   reads it best match first, a hundred results to begin with, and keeps every result's place
   in it. A result the server gives twice counts once. The best match alone and the sample of
   the library (below) are asked for at the same time as the first results.
3. **What else the search asks for.** Owners are checked on every result (a choice of libraries
   is never widened); conditions the server cannot apply (length, pixel sizes, words in the
   file name …) are checked on the device's database, a page at a time.
4. **Relevance.** The results end where the relevance setting says they stop fitting the
   search (see below), at a number of best matches when that is the setting, or at the
   candidate limit, whichever comes first. Assets taken out by hand are left out.
5. **Order.** What qualified is put in the chosen order, then in the second order, then best
   match first, then newest first and by ID. An order never adds a result and never removes one.
6. **The screen.** Results, how many qualified of how many candidates, why the search stopped,
   what can be done about it, and apart from the results the closest matches that did not
   qualify.

A search without a relevance setting (`SkylabQuery.relevance == null`) is read as it always
was. That is every search saved before release 4.0.1-002: see "Saved searches".

## Deciding what is relevant

The server gives a distance for nothing: results carry no score. A smart-search cursor of Immich
v4, however, is the distance of the last result of a page. That is enough to learn where the
distances of a query lie, if the right pages are asked for.

Whether a distance is small cannot be read off the number. The unrelated bulk of a library lies
around 0.81 for one CLIP model (ViT-B-32) and around 0.99 for another (SigLIP2), and the best
matches around 0.68 and 0.85: a fixed threshold that suits one model returns nothing, or
everything, with the other. What does carry over is how a distance compares with the distances
of **everything else for the same query**: an asset that fits lies well below what the search
is not about, measured in the spread of that.

- **A sample of the library** (`bulk_estimate.dart`, algorithm 2). The app knows which assets
  the library holds: its own database lists them. It takes an even sample (every k-th asset in
  the order of the IDs, 300 of them; the same ones every time, until the library changes) and
  asks the server to rank just those for the search, with the ordinary structured filter
  (`or: [{id: {eq: …}}, …]`). The server has to look at exactly the assets it was given,
  however its index is built. Three such requests are sent together, for the first 48, 150 and
  252 of the 300; the cursor each ends with is the distance of the sample's asset at that
  rank: where the nearest sixth of the library ends, its middle, and where the furthest sixth
  begins. The sample is of the **whole library** the server searches for the account (its own
  and the partners in the timeline), also when the search itself is limited to a few videos
  or an album: how well an asset fits a text does not depend on what else the search asks for.
- **The far side.** The centre of the bulk is the middle reading and its spread the distance
  from there to the far reading. Assets that fit a search lie on the near side and cannot
  move either.
- **A lopsided library.** The near reading says how much wider the near side is than the far
  one: 1.1 to 1.4 times by nature, depending on the model. Beyond 1.6 a part of the library
  is close to the search in numbers, and is likely what the search is about: a share of the
  sample that grows with the lopsidedness (up to a third) is set aside and the bulk is
  measured on the rest, with two more readings further down. Gradual, because the
  lopsidedness of a sample is itself an estimate.
- **The score** of an asset is how many spreads it lies below the centre.
- **The settings** are scores, on one scale of 21 positions a quarter of a spread apart:

  | Setting | Position | Score an asset needs | What it is for |
  |---|---|---|---|
  | Very strict | 13 | 5.0 | Only what clearly fits. Fewer results, next to nothing unrelated. |
  | Strict | 10 | 4.25 | Leaves out most of what fits weakly or not at all. |
  | **Balanced** (default) | 7 | 3.5 | Between precision and the number of results. |
  | Broad | 4 | 2.75 | Also what fits loosely. Expect unrelated results. |
  | Custom | 0 to 20 | 1.75 to 6.75 | A strictness of one's own, between or beyond the named ones. |
  | Best matches | – | none | A number of the best matches (10, 25, 50, 100, 250 or any up to 2,000), whatever they show. No judgement of fit. |
  | Unrestricted | – | none | The server's ranking as it is, as far as the candidate limit goes. |

  They were chosen on labelled everyday photographs with two models (next section), not by
  taste, and they are not probabilities: nothing in the app shows a distance, a score, a rank
  or a position on the scale as a percentage. A stored custom setting holds its position,
  which keeps its place between the named ones whatever a later release measures with.
- **The cut.** The threshold of a setting is a distance. The ranking is read from the start in
  pages; a page that ends at or before the threshold qualifies whole. For the page that ends
  beyond it, the server is asked which results it has just beyond the threshold (one request
  with a cursor at that distance, naming 30); the first of them that the page holds is where
  the results end. If the page holds none of them, or the server does not take that cursor,
  the page is read again in halves with the server's own cursors, each half saying where it
  ends, until the end is found (seven requests for a page of a hundred).
- **When there is nothing to go by**, a strictness stands for a number of best matches
  instead (150 for Broad, 50 for Balanced, 25 for Strict, 10 for Very strict, and what lies
  between for the positions between), and the screen says that this is a number and not a
  judgement, and which of these is why:

  | Why | When |
  |---|---|
  | The server gives no distances | Its cursors are not what Immich v4.0.1 writes. |
  | The app has not read the library yet | Its database is empty: just signed in. Searching again a moment later measures. |
  | The library is too small | Fewer than 60 assets. |
  | The server did not take the request for the sample | Another server than this was written for. |
  | The server ranked only part of the sample | It has not embedded the library yet (indexing, or a change of model). |
  | The distances show no spread | Every sampled asset at the same distance. |

Changing the setting re-uses what was read; changing the order asks the server nothing.

**What cannot be told from distances at all.** A search for a subject that is everywhere in a
library ("people" where a third of the photographs show people) and a search for something
the library does not hold ("fireworks") look the same from here: a best match a little way
below the bulk, and no gap after it. One has a thousand right answers and the other none.
Both get the same treatment: few results or none at the strict settings, said as "nothing
stands out", with the closest matches shown apart to look at, and a number of best matches
one tap away. Nothing is put into an empty answer to make it look less empty.

## Measured on labelled photographs

`skylab/test-env/seed_realworld.py` puts 12,000 labelled public photographs into four accounts
of the test server, beside the 1,097 clean ones release 4.0.1-002 was tuned on.
`realworld_queries.py` holds the test searches and, for each, the rule that judges a picture
(right, could be either, wrong); `judge_realworld.py` writes the answers;
`relevance_quality_test.dart` runs every search at the four named settings through the app's
engine against the server, and through the engine of release 4.0.1-002, which is kept unchanged
under `test/skylab/e2e/release_002/` for that purpose.

| Account | Assets | What it holds | Searches with answers |
|---|---|---|---|
| morgan | 5,000 (and val's as a partner's: 9,952 searched) | COCO val2017: everyday scenes, several things in a picture | 37 the settings were chosen on (calibration), 41 to check them (validation), 16 of val's library alone |
| val | 4,952 | Pascal VOC 2007 test | 23, validation only |
| nico | 1,540 | 700 everyday photographs, 40 bursts of nine, 200 dark ones, 240 drawn documents, chats and receipts, 40 videos | 36 calibration, 44 validation |
| toni | 451 | Mostly trains, buses and aeroplanes: a library full of one kind of thing | 21 calibration, 21 validation |
| riley | 1,097 | Caltech: one clean subject per picture | 23, validation |

Every cell below is **precision / recall / searches left empty**. Precision: of the results
judged right or wrong, the share that is right, averaged over the searches that returned
something. Recall: the share found of what there is to find (of 500 where there is more: the
automatic candidate limit), averaged over the searches. Left empty: searches with at least
three right answers in the library that returned nothing, of the number after the library's
name.

The settings were chosen on the calibration searches, with both models. One decision was
taken after validation results had been seen: the whole scale was moved a quarter of a spread
stricter when the second model's results, of both halves, showed the first choice too loose
for it. The validation numbers are a check on other searches and other photographs, not a
blind test.

**ViT-B-32 (`ViT-B-32__openai`, Immich's default), small server, today** (23 December 2026):

| Library, searches (how many) | Very strict | Strict | Balanced | Broad |
|---|---|---|---|---|
| morgan, calibration (37) | 0.93 / 0.17 / 7 | 0.88 / 0.33 / 0 | 0.79 / 0.53 / 0 | 0.64 / 0.72 / 0 |
| morgan, validation (41) | 0.87 / 0.14 / 8 | 0.80 / 0.24 / 3 | 0.71 / 0.39 / 1 | 0.55 / 0.55 / 0 |
| morgan, in val's library (16) | 0.98 / 0.19 / 1 | 0.94 / 0.35 / 0 | 0.89 / 0.57 / 0 | 0.76 / 0.77 / 0 |
| val (23) | 0.97 / 0.20 / 4 | 0.93 / 0.33 / 1 | 0.88 / 0.47 / 0 | 0.76 / 0.61 / 0 |
| nico, calibration (36) | 0.91 / 0.14 / 18 | 0.82 / 0.26 / 7 | 0.76 / 0.45 / 0 | 0.57 / 0.68 / 0 |
| nico, validation (44) | 0.94 / 0.11 / 22 | 0.79 / 0.21 / 12 | 0.66 / 0.36 / 1 | 0.48 / 0.57 / 0 |
| toni, calibration (21) | 0.96 / 0.30 / 8 | 0.80 / 0.41 / 6 | 0.72 / 0.53 / 2 | 0.56 / 0.62 / 0 |
| toni, validation (21) | 0.64 / 0.17 / 9 | 0.59 / 0.23 / 7 | 0.44 / 0.31 / 2 | 0.29 / 0.47 / 2 |
| riley (clean pictures) (23) | 1.00 / 0.64 / 0 | 0.98 / 0.85 / 0 | 0.93 / 0.94 / 0 | 0.83 / 0.98 / 0 |

**The same searches with the engine of release 4.0.1-002:**

| Library, searches (how many) | Very strict | Strict | Balanced | Broad |
|---|---|---|---|---|
| morgan, calibration (37) | 0.88 / 0.15 / 7 | 0.91 / 0.24 / 3 | 0.86 / 0.36 / 1 | 0.75 / 0.61 / 0 |
| morgan, validation (41) | 0.87 / 0.11 / 11 | 0.87 / 0.17 / 3 | 0.80 / 0.25 / 3 | 0.66 / 0.44 / 0 |
| morgan, in val's library (16) | 0.98 / 0.18 / 2 | 0.97 / 0.27 / 1 | 0.95 / 0.39 / 1 | 0.86 / 0.67 / 0 |
| val (23) | 0.97 / 0.17 / 3 | 0.95 / 0.24 / 3 | 0.94 / 0.33 / 1 | 0.85 / 0.52 / 0 |
| nico, calibration (36) | 0.95 / 0.14 / 17 | 0.92 / 0.21 / 10 | 0.84 / 0.28 / 7 | 0.68 / 0.54 / 1 |
| nico, validation (44) | 1.00 / 0.10 / 28 | 0.86 / 0.15 / 17 | 0.80 / 0.20 / 11 | 0.61 / 0.42 / 3 |
| toni, calibration (21) | 0.95 / 0.13 / 9 | 0.87 / 0.21 / 5 | 0.88 / 0.32 / 5 | 0.67 / 0.55 / 3 |
| toni, validation (21) | 0.72 / 0.11 / 13 | 0.59 / 0.13 / 10 | 0.52 / 0.17 / 8 | 0.50 / 0.36 / 3 |
| riley (clean pictures) (23) | 1.00 / 0.66 / 0 | 0.99 / 0.80 / 0 | 0.98 / 0.89 / 0 | 0.90 / 0.96 / 0 |

- At Balanced, searches left empty went from 37 of 262 to 6, at Broad from 10 to 2. The six
  are "a holiday" in two libraries and, in the library full of vehicles, "a train",
  "vehicles", "a holiday" and "a red double-decker bus": limit 2 below.
- Recall at Balanced rose from 0.17–0.39 to 0.31–0.57 on the everyday libraries and precision
  fell from 0.52–0.95 to 0.44–0.89. That is the exchange the correction makes with this model.
- **Very strict and Strict still return nothing for many searches with this model**: 77 and
  36 of 262 (release 4.0.1-002: 90 and 52). An everyday subject seldom lies five spreads from
  the rest with ViT-B-32, and a setting that asks for that says so rather than lowering what
  it asks. The screen then shows the closest matches apart and offers the next setting.

**SigLIP2 (`ViT-B-16-SigLIP2__webli`), small server, today** (measured on 22 December 2026 at
commit `a88847e48`, before the pages of a ranking were made larger, which loses fewer results
and changes no score):

| Library, searches (how many) | Very strict | Strict | Balanced | Broad |
|---|---|---|---|---|
| morgan, calibration (37) | 0.85 / 0.70 / 1 | 0.77 / 0.81 / 1 | 0.65 / 0.88 / 1 | 0.50 / 0.92 / 0 |
| morgan, validation (41) | 0.79 / 0.55 / 1 | 0.70 / 0.66 / 0 | 0.56 / 0.76 / 0 | 0.40 / 0.84 / 0 |
| morgan, in val's library (16) | 0.95 / 0.72 / 1 | 0.88 / 0.82 / 1 | 0.80 / 0.87 / 0 | 0.67 / 0.90 / 0 |
| val (23) | 0.95 / 0.68 / 0 | 0.90 / 0.76 / 0 | 0.82 / 0.83 / 0 | 0.70 / 0.90 / 0 |
| nico, calibration (36) | 0.94 / 0.53 / 2 | 0.88 / 0.70 / 1 | 0.76 / 0.83 / 1 | 0.57 / 0.89 / 1 |
| nico, validation (44) | 0.81 / 0.47 / 2 | 0.73 / 0.63 / 0 | 0.62 / 0.73 / 0 | 0.47 / 0.81 / 0 |
| toni, calibration (21) | 0.82 / 0.52 / 6 | 0.79 / 0.57 / 4 | 0.69 / 0.62 / 4 | 0.59 / 0.68 / 2 |
| toni, validation (21) | 0.69 / 0.38 / 6 | 0.67 / 0.49 / 5 | 0.57 / 0.62 / 4 | 0.45 / 0.66 / 2 |
| riley (clean pictures) (23) | 1.00 / 0.86 / 1 | 0.98 / 0.93 / 1 | 0.93 / 0.96 / 0 | 0.80 / 0.98 / 0 |

**The same searches with the engine of release 4.0.1-002:**

| Library, searches (how many) | Very strict | Strict | Balanced | Broad |
|---|---|---|---|---|
| morgan, calibration (37) | 0.92 / 0.61 / 2 | 0.87 / 0.71 / 1 | 0.82 / 0.79 / 0 | 0.65 / 0.89 / 0 |
| morgan, validation (41) | 0.84 / 0.45 / 3 | 0.81 / 0.54 / 1 | 0.75 / 0.61 / 1 | 0.58 / 0.74 / 0 |
| morgan, in val's library (16) | 0.97 / 0.59 / 1 | 0.95 / 0.72 / 0 | 0.92 / 0.81 / 0 | 0.80 / 0.90 / 0 |
| val (23) | 0.98 / 0.49 / 1 | 0.97 / 0.61 / 0 | 0.94 / 0.70 / 0 | 0.84 / 0.82 / 0 |
| nico, calibration (36) | 0.97 / 0.45 / 6 | 0.93 / 0.55 / 3 | 0.90 / 0.65 / 2 | 0.74 / 0.84 / 0 |
| nico, validation (44) | 0.82 / 0.43 / 4 | 0.80 / 0.52 / 2 | 0.74 / 0.61 / 1 | 0.60 / 0.75 / 1 |
| toni, calibration (21) | 0.88 / 0.48 / 5 | 0.81 / 0.53 / 5 | 0.78 / 0.58 / 4 | 0.73 / 0.66 / 1 |
| toni, validation (21) | 0.78 / 0.33 / 7 | 0.70 / 0.36 / 5 | 0.68 / 0.44 / 4 | 0.60 / 0.61 / 3 |
| riley (clean pictures) (23) | 1.00 / 0.87 / 2 | 0.99 / 0.89 / 0 | 0.97 / 0.92 / 0 | 0.86 / 0.98 / 0 |

With this model release 4.0.1-002 already found most of what there was on a small server; the
same scale is looser for it than for ViT-B-32 (precision 0.56 to 0.82 at Balanced on the
everyday libraries, 0.68 to 0.94 before). Limit 4 below.

**The index of a large server** (`big-index.py`: the same libraries and searches, the server's
index built and searched as for 107,000 assets), at Balanced:

| Library, searches (how many) | ViT-B-32 today | ViT-B-32 release 4.0.1-002 | SigLIP2 today | SigLIP2 release 4.0.1-002 |
|---|---|---|---|---|
| morgan, calibration (37) | 0.81 / 0.51 / 0 | 0.93 / 0.13 / 10 | 0.68 / 0.82 / 1 | 0.95 / 0.32 / 9 |
| morgan, validation (41) | 0.72 / 0.36 / 1 | 0.86 / 0.09 / 19 | 0.59 / 0.68 / 0 | 0.93 / 0.29 / 15 |
| morgan, in val's library (16) | 0.91 / 0.56 / 0 | 0.98 / 0.16 / 2 | 0.81 / 0.85 / 1 | 0.99 / 0.25 / 9 |
| val (23) | 0.89 / 0.46 / 0 | 0.99 / 0.04 / 14 | 0.83 / 0.80 / 0 | 0.98 / 0.18 / 12 |
| nico, calibration (36) | 0.76 / 0.45 / 1 | 0.70 / 0.48 / 5 | 0.76 / 0.83 / 1 | 0.90 / 0.66 / 1 |
| nico, validation (44) | 0.66 / 0.36 / 1 | 0.65 / 0.34 / 7 | 0.62 / 0.73 / 0 | 0.72 / 0.59 / 3 |
| toni, calibration (21) | 0.72 / 0.53 / 2 | 0.89 / 0.33 / 4 | 0.69 / 0.62 / 4 | 0.78 / 0.57 / 4 |
| toni, validation (21) | 0.44 / 0.31 / 2 | 0.54 / 0.17 / 8 | 0.56 / 0.59 / 5 | 0.66 / 0.42 / 5 |
| riley (clean pictures) (23) | 0.93 / 0.94 / 0 | 0.97 / 0.89 / 0 | 0.93 / 0.96 / 0 | 0.92 / 0.92 / 0 |

With ViT-B-32 the numbers of today are those of the small server to within 0.03: the sample is
ranked exactly whatever the index. With SigLIP2, which finds more, recall is up to 0.08 lower:
those are the results such a server's search does not reach (limit 8). The numbers of release
4.0.1-002 are the reported fault. nico, toni and riley hold so small a share of that server
that the database searches them exactly.

**A search with nothing to find** (four to six per library: "fireworks", "a submarine" …)
should return nothing. Results returned on average, at Very strict · Strict · Balanced ·
Broad, with ViT-B-32 on the small server:

| Library | Today | Release 4.0.1-002 |
|---|---|---|
| morgan, calibration | 0.4 · 1.0 · 4.2 · 29.4 | 0.2 · 0.4 · 1.2 · 7.2 |
| morgan, validation | 0.0 · 1.0 · 6.0 · 27.6 | 0.0 · 0.2 · 0.6 · 7.4 |
| val | 0.0 · 0.8 · 5.7 · 26.8 | 0.0 · 0.2 · 0.5 · 5.0 |
| nico, calibration | 0.0 · 0.4 · 1.6 · 8.6 | 0.2 · 1.0 · 1.8 · 6.8 |
| nico, validation | 0.3 · 0.5 · 3.3 · 18.7 | 9.7 · 11.8 · 14.3 · 26.3 |
| toni, calibration | 0.2 · 0.6 · 1.8 · 8.0 | 0.0 · 0.2 · 0.2 · 0.6 |
| toni, validation | 0.3 · 0.7 · 2.5 · 7.3 | 0.0 · 0.3 · 0.5 · 1.7 |
| riley (clean pictures) | 1.5 · 3.8 · 13.0 · 38.5 | 0.5 · 1.3 · 2.3 · 11.5 |

and with SigLIP2:

| Library | Today | Release 4.0.1-002 |
|---|---|---|
| morgan, calibration | 0.8 · 4.2 · 11.8 · 44.0 | 0.6 · 1.6 · 2.4 · 15.6 |
| morgan, validation | 2.0 · 9.2 · 32.4 · 106.2 | 0.0 · 0.6 · 1.0 · 14.6 |
| val | 0.8 · 5.3 · 17.8 · 66.8 | 0.8 · 2.0 · 5.8 · 31.0 |
| nico, calibration | 0.6 · 1.4 · 4.6 · 14.2 | 1.0 · 1.6 · 2.2 · 8.4 |
| nico, validation | 0.0 · 1.0 · 3.0 · 12.3 | 0.0 · 0.5 · 1.0 · 4.8 |
| toni, calibration | 0.0 · 0.2 · 0.4 · 5.4 | 0.0 · 0.0 · 0.0 · 0.2 |
| toni, validation | 0.5 · 1.7 · 3.3 · 9.3 | 0.5 · 0.5 · 1.0 · 3.3 |
| riley (clean pictures) | 1.0 · 3.3 · 7.8 · 20.0 | 1.0 · 2.0 · 4.0 · 11.5 |

More than before at every setting but Very strict: what a threshold lets in of what fits, it
also lets in of what merely looks alike. Very strict returns nothing, or next to nothing, for
such a search with both models.

Also measured (`relevance_quality_test.dart`, `relevance_server_test.dart`):

- **A looser setting never lost a result a stricter one had**: 0 results over all searches,
  on both indexes and both models.
- **Searches limited to an album** (ViT-B-32, Balanced; an album of 25, one of 1,500, one of
  180 of which 150 show cats): "cat" in the album of cats 73 results, all right, of 150;
  "a train" in the large album 46 results, 38 right, of 41; "a dog" in the small album 2
  results, both right, of 8; "people" in the large album 6 results of 549 to find (a subject
  that is everywhere, limit 2). An album search returns what the search of the whole library
  returns of that album, but for the few results a long ranking loses (see "Cursors and
  requests").
- **Bursts**: searching by one picture of a burst of nine finds the other eight: 0.96 of them
  at Very strict and all at the other settings with ViT-B-32 (0.94, 0.97, all, all with
  SigLIP2), in 40 bursts.
- **By picture** on the clean set (twelve pictures, ViT-B-32): precision 0.97 · 0.97 · 0.93 ·
  0.78 and recall 0.39 · 0.57 · 0.69 · 0.82 at Very strict · Strict · Balanced · Broad.
- **By text on the clean set, through the whole executor**: precision 1.00 · 0.98 · 0.93 ·
  0.83, recall 0.64 · 0.85 · 0.95 · 0.98; Unrestricted 0.08 and 1.00.
- **Distributions made for the purpose** (`bulk_estimate_test.dart`,
  `ranked_search_service_test.dart`, no server): a bell, narrow and wide ones, a few assets
  that fit near or far, a library that leans towards the search, tails heavier than a
  bell's, a third of the library fitting the search, a second lump far beyond the bulk, too
  few assets, a sample the server ranked in part, cursors that say nothing, every asset at
  one distance; a ranking that reaches part of the library, repeats results, or changes
  between requests.

## Cursors and requests

What the app relies on, and what it does when that does not hold (`smart_cursor.dart`,
`ranked_search.service.dart`):

- **A cursor is read only if it is exactly what Immich v4.0.1 writes**: base64url of a JSON
  object with the single key `distance`, a finite number between 0 and 2. Anything else is
  treated as an opaque token: paging still works, a strictness becomes a number of matches.
- **Paging uses the cursor the server gave, unchanged**: for the results, for the pages of
  the sample, and for reading a page again in halves.
- **The sample needs nothing undocumented but that reading.** `id` and `or` are part of the
  structured filter of `POST /search/smart`; the count of the sample is `POST
  /search/statistics` with the same filter.
- **A cursor the app makes itself** (a distance to start from) is used for two things only:
  naming the first results beyond a threshold, and asking how full the server's ranking is at
  the middle of the library. If the server refuses one, the refusal is remembered for the
  session: the end of the results is then found by halving pages, and how far the ranking
  reaches is left unknown.
- **The last page has no cursor**; the ranking ends there.
- **A long ranking comes back short.** Read to the end, page by page, the smart search of
  9,952 assets returned 9,753 to 9,888 of them, differently each time (Immich v4: its pages
  are not cut from one ranking). The app never assumes the pages add up.
- **Every page boundary costs a few results.** The next page starts strictly after the last
  distance of the one before, and the server's index returns assets a little out of order:
  one that belongs before the boundary and would have come after it never comes. Measured on
  the small test server over twelve searches at the Balanced threshold: read as one page of
  1,000, 1 of 2,592 qualifying results was missing; in pages of 250 and 750, 30; in pages of
  1, 49, 50, 50, 50, 200 … (as the engine first read them), 64, and one qualifying "cat" in
  eleven. Pages therefore start at a hundred and double, and the best match is asked for
  apart, so that no boundary lies among the very best: over sixty searches 1.5 % of what
  qualifies is lost and 0.5 % of each search's best thirty (2.0 % and 1.3 % before). Larger
  pages would lose less and take longer to arrive. Any client that reads this ranking in
  pages loses results the same way.
- **A server that shows a search only part of the library** (128,000 assets or more) is
  noticed: the app asks for a few results from the middle of the library's distances on and
  compares how far they stretch with what the number of assets says it should be. Where the
  ranking is less than half as full as that, the screen says that the server's search looks
  at the nearest part of the library only. What fits a search is mostly in that part (of the
  2 % of a library nearest to a search, 85 to 100 % for searches with clear answers, 40 to
  75 % for vague ones and for searches with none), so results are a little fewer, not wrong.
  An account that holds a small share of such a server's assets is searched exactly: the
  database then starts from the account, not from the index.

## Candidate limits

How far down the ranking a search looks, at most: Automatic (500), 25, 50, 100, 250, 500,
1,000, 2,000, or "No limit of my own" (the app's own safety limit of 5,000 candidates and
10,000 results read still applies). The limit is independent of the strictness: "at most 500"
never means 500 results whatever their relevance; a strict search usually ends long before. A
number of best matches is its own limit and has no other.

The screen tells four numbers apart: results shown, candidates looked at (in the chosen
libraries and passing every other condition), whether the end of what qualifies was reached
("Weaker matches follow"), and whether the search stopped at its limit ("… which is the limit
of this search. Matches further down might still qualify", with *Look at more*, which doubles
the limit for that search). The end of the list never looks further by itself.

## On the screen

- **Advanced filters → Search relevance** (first section, open for a ranked search): the
  setting; for *Custom* a scale from "Broader" to "Stricter" that starts where the search is
  and says where it stands in words ("Between Balanced and Strict"); for *Best matches* the
  number; otherwise the candidate limit; *Use for new searches*, which stores the setting as
  the person's default for the server and account (`search_preferences.json`); and *Search
  diagnostics*. The section is open for every ranked search, also for one that is
  Unrestricted (release 4.0.1-002 opened it collapsed then, a tap away from the way back). A
  search that is not ranked shows the section with the reason it has nothing to choose.
- **A chip** under the search field always says the setting of a ranked search; a tap opens
  the sheet.
- **A line above the results**: "Relevance: Strict · 12 results of 12 candidates looked at ·
  Weaker matches follow; the closest are at the end of the list." For a number of matches
  that was not asked for: "These are the 50 best matches, not a judgement of how well they
  fit: the app has not read your library yet. Search again in a moment."
- **Weaker matches**, under the results: the next 24 candidates of the ranking as a row of
  pictures, best match first whatever order the results are in, with *Broaden to "…"*, *Best
  N matches*, *Unrestricted* and *Adjust relevance*. They are not results: no order applies
  to them, a saved search does not hold them, and nothing includes them but one of those
  buttons.
- **An empty result says which of these it is**, each with its own way out:

  | What the screen says | When | Way out |
  |---|---|---|
  | The server returned nothing for this search | The ranking is empty: nothing it covers is indexed, or its conditions leave nothing | – |
  | The server's N matches are not in the libraries this search covers | Everything that qualified belongs to another library | Choose libraries |
  | The server's N matches fail the other conditions of this search | Everything that qualified fails a condition the device checks | Advanced filters |
  | All N matches of this search were taken out of it by hand | – | Put them back |
  | Nothing stands out enough for "…" | The server has matches, and the closest is not far enough from the rest of the library | Broaden, Best N matches, Unrestricted, Adjust relevance; the 24 closest are shown apart |
  | N candidates were looked at, which is the limit of this search | The search stopped before it found anything | Look at more |
  | The search could not be completed | A request failed | Retry |

  The app never broadens a search by itself.
- **In an order of one's own**: "Sorted among these results only: the order added none.", and
  *Best match first* to return to the ranking.
- **Order → Then by**: a second order for results the first leaves equal. The usual one is
  best match first for a ranked search and newest first otherwise.
- **Take out of this search** (select results → the action in the sheet): leaves assets out of
  the results of this search, with *Undo*. Nothing is deleted or changed in the library; a
  chip counts them and puts them back. At most 500 per search. The sheet of actions is as
  tall as its actions need (`selection_sheet_fit.dart`): a fifth of the list, which upstream
  gives it, hides their names where the lines above the results leave the list half the
  screen.
- **View similar photos** (upstream's action in the viewer) is a ranked search by picture and
  takes everything above. The picture itself is not one of its results, and not part of the
  sample. If the picture is gone, or no longer this account's to see, the screen says so and
  searches nothing in its place.

## Search diagnostics

*Search diagnostics* (in the line above the results, and in the relevance section of the
filter sheet) shows how the last smart search on the search screen was carried out, and
*Copy diagnostics* puts it on the clipboard as text. It is for the owner of a library to
look into a search that did not do what they expected, and to hand what they see to someone
who cannot see the library.

What is in it (`search_diagnostics.dart`): the app and server versions; the relevance
algorithm (2); the search model and the number of assets on the server, when the account is
an administrator's (nobody else can read them); the setting and its position on the scale;
whether distances or the position in the ranking decided, and why; how many assets a search
covers, whether the server's ranking reaches the whole library and how full it is at the
middle; the sample (size, the readings, how lopsided, how much was set aside); the centre and
spread of the bulk; the best match's distance and score; the score the setting asks for and
the distance that is; whether the search stopped at the best match; server results looked at,
and of those how many were outside the chosen libraries, taken out by hand, or failing another
condition; candidates, results, and how many were looked at beyond the results; why the
search stopped; requests and time; and warnings (a cursor that could not be read, a refused
request, a short sample, a lopsided library, a partial ranking).

What is never in it: the server's address, the account, names of albums or people, asset IDs,
pictures. The search text is left out unless *Include the search text* is turned on, which it
is not to begin with. No score of a single asset is shown or invented: the app knows the
distance of an asset only where a page ended.

Assets beyond the cut are not counted: the search stops at the first. "Looked at beyond the
results" is how many of them were read for the weaker matches.

## Saved searches

A saved search stores the search definition, so it stores `relevance`, `thenBy` and
`excluded` with it; they are part of the export file too. The file formats and their version
numbers did not change.

| Setting | Stored as |
|---|---|
| A named strictness, with a limit if one was chosen | `{"preset": "strict", "candidates": 250}` |
| A strictness of one's own | `{"preset": "custom", "level": 5}` (0 to 20; `candidates` as above) |
| A number of best matches | `{"preset": "bestMatches", "best": 50}` (1 to 2,000; no `candidates`) |
| The ranking as it is | `{"preset": "unrestricted"}` |

- **A named setting keeps its name, and means what the name means now.** "Balanced" saved by
  release 4.0.1-002 is "Balanced" today: the search finds more than it did, which is the
  point of the correction.
- **A search saved before release 4.0.1-002 has no setting and gets none**: not by being
  read, not by being written back, not by the default changing. It goes on taking the 1,500
  best matches, and its details say "Relevance: not limited (saved before relevance
  settings)". Editing it and choosing a setting is how it gets one.
- **An older build that meets a setting it does not know leaves that search alone** (unknown
  parts are refused, not dropped): release 4.0.1-002 keeps a search with `custom` or
  `bestMatches` in the file, does not show it, and a build that knows it shows it again.
- `mobile/test/skylab/collections/fixtures/*_release_4.0.1-002.json` and `…-003.json` are
  files as those releases write them; `saved_search_compat_test.dart` keeps later releases
  reading them.

## What it costs

A new text, read for the first time at Very strict (the other settings re-use what was read),
against the test server (`relevance_quality_test.dart`; release 4.0.1-002 beside it on the same
searches, after today's engine, so with the text already known to the server):

| Library (ViT-B-32, small server) | Requests, today | Requests, release 4.0.1-002 |
|---|---|---|
| morgan (9,952 searched) | 5.7 | 25.7 |
| val (4,952) | 6.1 | 29.7 |
| nico (1,540) | 5.5 | 28.9 |
| toni (451) | 5.7 | 28.7 |
| riley (1,097) | 6.1 | 29.9 |

With SigLIP2 5.8 to 9.1 (27.3 to 31.2): it finds more, so more pages are read.

- **Five requests go out together**: the best match, the first hundred results, and the three
  readings of the sample. A person waits for one round trip, then for the request that finds
  the end of the results, and for further pages (100, 200, 400, then 500 at a time) only
  where the results go further.
- **Once per account in half an hour**: how many of the sample the server has embedded, how
  many assets it searches for the account, and how full its ranking is at the middle of the
  library (one request each; the last two only for a library of 1,000 assets or more). Two
  more readings of the sample where the library is lopsided for the text.
- **Through a network**, the same server behind `delay-proxy.py`, library of 1,097 assets,
  median and slowest of 27 new texts:

  | Connection | Today | Release 4.0.1-002 |
  |---|---|---|
  | Loopback | 37 ms, 258 ms | 115 ms, 161 ms |
  | 80 ms there and back | 227 ms, 748 ms | 678 ms, 783 ms |
  | 200 ms there and back, answers at 4 Mbit/s | 691 ms, 1,826 ms | 1,769 ms, 1,977 ms |

  Not measured: a phone, a mobile network, or a server slower than the Mac the test server
  runs on at turning a text into a vector, which every request with a new text waits for.

What was read is kept for three minutes per account and search (text or picture, language,
libraries the server covers, albums and server-side conditions); the bulk of a text is kept
for the same time whatever else the search asks for; the sample, how much of it the server
has and how far its ranking reaches are kept for half an hour per account. A change of order,
setting, candidate limit or taken-out assets within that time asks the server nothing or
little. A refresh of a saved search (pull down) asks everything again. A search that is
replaced by another stops at its next request.

## Limits

1. **Relevance is an estimate.** The cut is a statistical line through one model's idea of
   likeness. Something that fits can be left out; something unrelated can get in. On the
   everyday test libraries "Balanced" is right for 66 to 89 results in 100 and finds 36 to
   57 of 100 with ViT-B-32, and is right for 56 to 82 and finds 73 to 88 with SigLIP2 (a
   library of 451 photographs full of one kind of thing does worse with both: down to 44
   and 31, and to 57 and 62). For a search with nothing to find it returns 2 to 6 results on
   average with one model and up to 32 with the other in the everyday libraries, 13 and 8
   on the clean pictures. The settings move the line; none removes the doubt.
2. **A subject that is everywhere, and a subject that is nowhere, cannot be told apart** (see
   above). The strict settings return little or nothing for both: "people" finds 6 of 549 in
   an album of 1,500 at Balanced, "vehicles" nothing in a library where four photographs in
   five show one, and "a holiday" nothing in three of four libraries. *Best matches* or
   *Unrestricted* is the setting for such a search.
3. **Very strict and Strict return nothing for many searches with Immich's default model.**
   With ViT-B-32, 29 % of the test searches that have answers were empty at Very strict and
   14 % at Strict (8 % and 5 % with SigLIP2); at Balanced 2 % and at Broad 1 % (4 % and 2 %).
4. **Two models, one scale.** The same score is stricter with ViT-B-32 and looser with
   SigLIP2. Other models were not measured.
5. **It rests on one undocumented thing**: that a cursor of Immich v4.0.1 is a distance. A
   server that changes that still works, with a strictness as a number of best matches, and
   the screen says so.
6. **The app's database has to hold the library** for the sample. Right after signing in it
   does not, and a search is then a number of best matches until it does.
7. **A very small library has no bulk to measure** (fewer than 60 assets).
8. **On a server with 128,000 assets or more a search does not reach every asset**, in this
   app as in Immich's own. The app says so; it cannot change it.
9. **Videos are judged by what the server embedded**, which is one frame.
10. **After the CLIP model of a server is changed, search by picture fails until the server is
   restarted** (HTTP 500, "cached plan must not change result type"). It is the server's;
   the app shows it as a failed search with *Retry*.
11. **Owners are still checked on the device.** The server's structured search has no owner
    condition, so with chosen libraries a search reads, and discards, results of the others.
12. **Measured on public photographs**, 13,040 of them. Not measured: a library of 100,000
    of one family, text in other languages than English, a multilingual model, a server with
    pgvector instead of VectorChord.

## Not in this release

- **Words that must all, or any, or not appear in a smart search** (a query builder). It would
  need one ranking per text and a rule for merging them with its own validation.
- **Search history and named presets of filters.**
- **Searching by a picture that is not in the library.**
- **Opening a weaker match in the viewer.** They are pictures in a row, to look at.
- **Paging the old path by cursor.** Searches saved without a setting still page by number.
- **Video analysis** (several frames, speech, scenes, moments) and anything else that needs a
  model on the device or a service of its own: out of scope by decision.

## If Immich, or a backend of one's own, offered more

The engine sits behind three small interfaces: `RankedPageFetcher` (a page of a ranking after
a cursor), `RankedCounter` (how many assets a filter covers) and `LibrarySampler` (an even
sample of the library's IDs). A server that offered the following would replace the sample
and remove limits 5, 6 and 11:

```
POST /search/smart
{ "query" | "queryAssetId", "filter": { … , "ownerIds": {"in": […]} },
  "orderBy": "relevance", "size", "cursor",
  "withScores": true,                     // each item carries its distance
  "maxDistance": 0.71 }                   // or: "minScore" in a documented, model-independent scale
→ { "items": [{ …asset, "distance": 0.6431 }], "nextCursor",
    "distribution": { "count": 48211, "median": 0.812, "upperSpread": 0.014 } }   // of the whole library, exactly
```

With `distance` per item and the distribution of the library in one answer, the cut is exact
and costs one request. `ownerIds` in the filter would end the reading and discarding of other
libraries' results.
