# SL-005 – Search relevance

A smart search finds what fits a text (or a picture) first, and only then puts what it found in
the order that was asked for. This document says what went wrong before, how relevance is
decided, what the app asks the server for, how well it works on labelled photographs, and what
it cannot do.

Code: `mobile/lib/skylab/relevance/`. Tests: `mobile/test/skylab/relevance/`,
`mobile/test/skylab/e2e/relevance_server_test.dart`,
`mobile/integration_test/skylab/relevance_ui_test.dart`.

## The fault that was reported

*A smart search for something, videos only, longest first, shows many videos that have nothing
to do with the search.*

**Cause.** Immich's smart search has no cut-off. It ranks every asset the request covers by how
near it is to the text and returns the ranking page by page; the last asset of the library is
as much "a result" as the first. As long as the results are shown in the server's order that
does no harm: the good ones lead. An order of one's own changes that. Up to release 4.0.1-001
the app fetched the "whole" of an ordered smart search, which for a ranking without an end was
its 1,500 best matches (`ScopedSearchLimits.wholeSmartMatches`), and sorted those. With
"videos only" on a library of fewer than 1,500 videos that is **every video there is**, sorted
by length. The search text was sent correctly all along; it decided which assets came back
only where a library had more than 1,500 candidates, and never how many of them were relevant.

**Reproduced** on the test server before anything was changed
(`relevance_server_test.dart`, first group): the account of labelled photographs has 17 videos,
three of them of motorbikes (30 s, 2 min, 10 min). "a motorbike", videos only, longest first
returned all 17; the first three were an hour of a piano, 45 minutes of a stop sign and 40
minutes of a boat, and the 10-minute motorbike video came eighth. In the server's own order the
three motorbike videos led, which shows that the text was not lost on the way.

**Fix.** A ranked search is cut where its results stop being relevant *before* any order is
applied. The same search now returns the three motorbike videos, longest first, and nothing
else (same test file, second group; and through the app's screens in `relevance_ui_test.dart`).

## How a search is carried out

One path for every search: the search screen, the filter sheet, saved searches and "View
similar photos" all run through `SkylabSearchExecutor`. For a ranked search with a relevance
setting the steps are:

1. **What is searched.** The chosen libraries, the albums the search is limited to or kept out
   of, and every condition the server can apply itself go into the request, so that the server
   ranks the right assets (`ranked_request.dart`).
2. **The ranking.** The server orders those assets by distance to the text or picture. The app
   reads it best match first and keeps every result's place in it.
3. **What else the search asks for.** Owners are checked on every result (a choice of libraries
   is never widened); conditions the server cannot apply (length, pixel sizes, words in the
   file name …) are checked on the device's database, a page at a time.
4. **Relevance.** The results end where the relevance setting says they stop fitting the
   search (see below), or at the candidate limit, whichever comes first. Assets taken out by
   hand are left out.
5. **Order.** What qualified is put in the chosen order, then in the second order, then best
   match first, then newest first and by ID. An order never adds a result and never removes one.
6. **The screen.** Results, how many qualified of how many candidates, why the search stopped,
   and what can be done about it.

A search without a relevance setting (`SkylabQuery.relevance == null`) is read as it always
was. That is every search saved before this release: see "Saved searches".

## Deciding what is relevant

The server gives a distance for nothing: results carry no score. A smart-search cursor of Immich
v4, however, is the distance of the last result of a page, and the server accepts a cursor that
names any distance. That is enough to learn where the distances of a query lie.

Whether a distance is small cannot be read off the number. Measured on the test server, the
unrelated bulk of a library lies around 0.80 to 0.84 for one CLIP model (ViT-B-32) and around
0.99 for another (SigLIP2), and the best matches around 0.65 and 0.85: a fixed threshold that
suits one model returns nothing, or everything, with the other. What does carry over is how a
distance compares with the distances of **everything else for the same query**. Nearly all of
a library has nothing to do with any one search, so the bulk of the distances is what
"unrelated" looks like for it; an asset that fits lies far below that bulk, measured in the
bulk's own spread.

- **The bulk** (`bulk_estimate.dart`). The app asks, at a handful of distances, "which are the
  next few results beyond this one, and where do they end?" Few results over a long stretch
  mean a thin part of the distribution, many over a short one its middle. Three rounds of such
  probes (16, 6 and 5 small requests; the probes of a round are sent together) trace the
  density; a parabola through its logarithm gives the centre and the spread. It is measured on
  the **whole library** for the text, also when the search itself is limited to a few videos:
  how well an asset fits a text does not depend on what else the search asks for, and a
  handful of videos is too few to say what "unrelated" looks like.
- **The score** of an asset is how many spreads it lies below the centre of the bulk.
- **The presets** are scores:

  | Preset | Score an asset needs | What it is for |
  |---|---|---|
  | Very strict | 5.5 | Only what clearly fits. Fewer results, next to nothing unrelated. |
  | Strict | 5.0 | Leaves out most of what fits weakly or not at all. |
  | **Balanced** (default) | 4.5 | Between precision and the number of results. |
  | Broad | 3.5 | Also what fits loosely. Some unrelated results. |
  | Unrestricted | none | The server's ranking as it is, as far as the candidate limit goes. |

  They were chosen on labelled photographs (next section), not by taste, and they are not
  probabilities: nothing in the app shows a distance, a score or a rank as a percentage.
- **The cut.** The threshold of a preset is a distance. The first results the server has
  beyond it are asked for directly (one request with a cursor at that distance); the ranking is
  then read from the start until one of those is met. Everything before it qualifies.
- **When there are no distances.** If a cursor is not what this code knows (see "Cursors"), if
  the server refuses a cursor the app made, or if the library is too small to show a bulk, a
  preset stands for a number of best matches instead: 10, 25, 50 and 150. The screen then says
  that this is a number of matches and not a judgement of how well they fit.

Changing the preset re-uses what was read; changing the order asks the server nothing.

## Measured on labelled photographs

`skylab/test-env/seed_relevance.py` puts 1,080 photographs of 36 categories of Caltech-101
(CC BY 4.0) and 17 videos (stills of a category shown for 20 seconds to an hour) into an
account of its own on the test server. 23 searches have a category or two as their answer
("a motorbike", "a piano or keyboard instrument" …); four have none ("a wedding cake", "a
snowy mountain", "a red double-decker bus", "a christmas tree"). Precision is the share of
results that show what was searched for; recall the share of what there is to find that was
found; both are averaged over the searches. The numbers are those of the app's own engine
against a real Immich v4.0.1 server, with two models (`clip-model.py` switches the server):

| Preset | ViT-B-32 precision | recall | results of the four searches with nothing to find | SigLIP2 precision | recall | nothing to find |
|---|---|---|---|---|---|---|
| Very strict | 0.998 | 0.66 | 0, 1, 0, 1 | 1.000 | 0.83 | 0, 4, 0, 0 |
| Strict | 0.991 | 0.81 | 0, 3, 1, 1 | 0.990 | 0.86 | 0, 7, 0, 1 |
| Balanced | 0.977 | 0.89 | 0, 5, 1, 3 | 0.973 | 0.91 | 0, 13, 2, 1 |
| Broad | 0.901 | 0.96 | 7, 19, 7, 13 | 0.870 | 0.98 | 1, 33, 7, 5 |
| Unrestricted (automatic limit of 500) | 0.074 | 1.00 | 500 each | 0.074 | 1.00 | 500 each |

- Before this release an ordered smart search was the last row: on this library 7 results in
  100 showed what was searched for.
- Balanced finds about nine in ten of what there is and is right about 97 times in 100, with
  both models. That is why it is the default.
- A search for something the library does not hold returns nothing or a handful ("a snowy
  mountain" returns the most: 5 results with one model and 13 with the other at Balanced;
  what those show was not looked at). A rule relative to the best match ("within 10 % of the
  best") cannot do that: there is always a best match.
- The weakest single search at Balanced has a recall of 0.42 (ViT-B-32): categories whose
  pictures vary a lot lose their odd ones. Broad, or Unrestricted, is there for that.

**Search by picture** ("View similar photos"), same library, the first photograph of every
third category as the picture, "similar" taken to mean "of the same category", which is
stricter than the eye:

| Preset | ViT-B-32 precision | recall | results per picture | SigLIP2 precision | recall | results per picture |
|---|---|---|---|---|---|---|
| Very strict | 0.97 | 0.41 | 0 to 28 | 0.95 | 0.52 | 0 to 56 |
| Strict | 0.97 | 0.49 | 0 to 30 | 0.93 | 0.59 | 0 to 58 |
| Balanced | 0.94 | 0.58 | 0 to 37 | 0.90 | 0.65 | 1 to 63 |
| Broad | 0.79 | 0.76 | 8 to 57 | 0.83 | 0.82 | 7 to 137 |
| Unrestricted | 0.06 | 0.99 | 500 | 0.06 | 1.00 | 500 |

Embedding the library again moves these numbers a little: a second ViT-B-32 run on the same
day gave 0.94 / 0.56 at Balanced and 0.81 / 0.74 at Broad for pictures, and the same numbers
to within 0.002 for text.

Pictures are nearer to each other than a text is to a picture, and a category is not a look:
recall is lower than for text, precision a little lower. A picture with no close likeness in
the library returns nothing at the strict settings, and the screen offers to broaden.

These are 1,097 assets of clean, single-subject photographs. A real library is larger and
messier; the method (compare with the bulk of the same query) is what should carry over, the
exact numbers will not. See "Limits".

## Cursors

What the app relies on, and what it does when that does not hold (`smart_cursor.dart`,
`ranked_search.service.dart`):

- **Paging uses the cursor the server gave, unchanged.** The app never pages a ranked search
  with a relevance setting by page number.
- **A cursor is read only if it is exactly what Immich v4.0.1 writes**: base64url of a JSON
  object with the single key `distance`, a finite number between 0 and 2. Anything else is
  treated as an opaque token: paging still works, relevance falls back to a number of matches.
- **Cursors the app makes itself** (a distance to start from) are used only for measuring the
  bulk and finding the cut. If the server refuses one, the refusal is remembered for the
  session and the fallback applies. They are not an API the server promises: `advancedFiltersServerVersion`
  and the server baseline in `skylab/upstream/baseline.env` say which server this was checked
  against, and `server_answers_test.dart` and `relevance_server_test.dart` must pass against a
  newer server before the real one moves.
- **The last page has no cursor**; the ranking ends there.
- **Results at exactly the distance of a page end are skipped by the server** (its paging is
  `distance > cursor` without a tie-break; in the labelled library about 18 of 1,097 results
  are lost when every page holds one result). The app pages in tens and hundreds, so few are
  lost; when the cut cannot be found inside the page that holds it, the page is kept whole and
  the screen says the end of the results is approximate.
- **A ranking can repeat a result** across pages (Immich v4); repeats are dropped.

## Candidate limits

How far down the ranking a search looks, at most: Automatic (500), 25, 50, 100, 250, 500,
1,000, 2,000, or "No limit of my own" (the app's own safety limit of 5,000 candidates and
10,000 results read still applies). The limit is independent of the preset: "at most 500"
never means 500 results whatever their relevance; a strict search usually ends long before.

The screen tells four numbers apart: results shown, candidates looked at (in the chosen
libraries and passing every other condition), whether the end of what qualifies was reached
("Weaker matches follow and are not shown"), and whether the search stopped at its limit
("… which is the limit of this search. Matches further down might still qualify", with *Look at
more*, which doubles the limit for that search). The end of the list never looks further by
itself.

## On the screen

- **Advanced filters → Search relevance** (first section, open for a ranked search): preset,
  candidate limit, and *Use for new searches*, which stores the setting as the person's default
  for the server and account (`search_preferences.json`). A search that is not ranked shows
  the section with the reason it has nothing to choose.
- **A chip** under the search field always says the setting of a ranked search; a tap opens
  the sheet.
- **A line above the results**: "Relevance: Strict · 12 results of 12 candidates looked at ·
  Weaker matches follow and are not shown."
- **Nothing fits closely enough**: said as that, with *Broaden to "…"* for the next looser
  preset. The app never broadens a search by itself, and never replaces an empty result with
  the unrestricted ranking.
- **In an order of one's own**: "Sorted among these results only: the order added none.", and
  *Best match first* to return to the ranking.
- **Order → Then by**: a second order for results the first leaves equal. The usual one is
  best match first for a ranked search and newest first otherwise. Orders: best match, date
  taken, date uploaded, date modified, file name, file size, resolution (megapixels), duration,
  rating, each in both directions.
- **Take out of this search** (select results → the action in the sheet): leaves assets out of
  the results of this search, with *Undo*. Nothing is deleted or changed in the library; a
  chip counts them and puts them back. At most 500 per search.
- **View similar photos** (upstream's action in the viewer) is a ranked search by picture and
  takes everything above: libraries, albums, filters, presets, limits, orders, saving. The
  picture itself is not one of its results. If the picture is gone, or no longer this
  account's to see, the screen says so and searches nothing in its place.

## Saved searches

A saved search stores the search definition, so it stores `relevance` (`{"preset": "strict",
"candidates": 250}`), `thenBy` and `excluded` with it; they are part of the export file too.
The file formats and their version numbers did not change: a search without these parts is
stored exactly as before.

- **A search saved before this release has no setting and gets none**: not by being read, not
  by being written back, not by the default changing. It goes on taking the 1,500 best
  matches, as it did when it was saved, and its details say "Relevance: not limited (saved
  before relevance settings)". Editing it and choosing a preset is how it gets one.
- **An older build that meets a search with a setting leaves it alone** (unknown parts are
  refused, not dropped): it is kept in the file and shown again by a build that knows it.
- `mobile/test/skylab/collections/fixtures/*_release_4.0.1-002.json` are files as this release
  writes them; `saved_search_compat_test.dart` keeps later releases reading them.

## What it costs

Measured with the app's engine against the test server on the same Mac (1,097 assets, ViT-B-32,
22 December 2026); the numbers compare the two ways and are not what a phone on a network
sees. Details in [performance.md](performance.md).

| Search ("a motorbike") | Before (no setting) | Strict | Balanced | Unrestricted |
|---|---|---|---|---|
| Whole library: results | 1,097 (everything) | 29 | 36 | 500 (the automatic limit) |
| requests, time | 3, 195 ms | 30, 199 ms | 30, 186 ms | 7, 85 ms |
| Videos only: results | 17 (every video) | 3 | 3 | 17 |
| requests, time | 1, 8 ms | 31, 106 ms | 31, 81 ms | 2, 9 ms |
| The same search in another order | the same again | 0 requests | 0 requests | 0 requests |

- A new text costs about 30 requests where it cost one to three: one for the best match, 27
  small ones in three rounds to learn where the distances of the text lie (asked together
  within a round), one for the cut, and the pages of the results themselves, which are few.
  The probes return 12 to 40 results each, about 0.5 MB in all; the 1,500 best matches of
  before were about 1.3 MB.
- On the test server the time is the same as before. On a slower server it will not be: every
  request has the server turn the text into a vector again, and a new search waits for about
  seven round trips one after another instead of one to three. The second search for the same
  text (another order, preset, limit, type or album) re-uses what was learnt.
- Unrestricted needs no probing and reads pages that grow (1, 49, 50, 50, 50, 200, 200 …).

What was read is kept for three minutes per account and search (text or picture, language,
libraries the server covers, albums and server-side conditions); the bulk of a text is kept
for the same time whatever else the search asks for. A change of order, preset, candidate
limit or taken-out assets within that time asks the server nothing or little. A refresh of a
saved search (pull down) asks again. A search that is replaced by another stops at its next
request.

## Limits

1. **Relevance is an estimate.** The cut is a statistical line through one model's idea of
   likeness. Something that fits can be left out; something unrelated can get in. The presets
   move the line; none removes the doubt.
2. **It rests on undocumented behaviour of Immich v4.0.1**: that a cursor is a distance and
   that the server takes one it did not issue. A server that changes that still works, with
   presets as numbers of best matches, and the screen says so.
3. **Measured on 1,097 photographs** of single subjects with two models. Not measured: a
   library of 100,000, text in several languages, a multilingual model, very short or very
   abstract queries.
4. **A very small library has no bulk to measure** (a dozen assets, say). The presets are then
   numbers of matches.
5. **The relevance engine costs requests**: about 30 small ones for a new text (27 of them
   to measure the bulk), against one to three large ones before. On a slow server or
   connection the first results of a new text take longer than they did; not measured on a
   real network.
6. **Videos are judged by what the server embedded**, which is one frame. A long video that
   shows the subject for a moment is as likely to be missed as before.
7. **After the CLIP model of a server is changed, search by picture fails until the server is
   restarted** (HTTP 500, "cached plan must not change result type": the server's database
   connections keep plans for vectors of the old size). Seen on the test server with Immich
   v4.0.1 on 22 December 2026; it is the server's, upstream's own "View similar photos" meets
   it too, and the app shows it as a failed search with *Retry*. Text search is not affected.
8. **Owners are still checked on the device.** The server's structured search has no owner
   condition, so with chosen libraries a search reads, and discards, results of the others.

## Not in this release

- **Words that must all, or any, or not appear in a smart search** (a query builder). The
  server's filter combines conditions with AND and one level of OR; it cannot combine two
  *texts*. Doing it on the device means one ranking per text and a rule for merging them that
  would need its own validation. The advanced filters already offer all/any/none for words in
  file names and descriptions, people and albums.
- **Search history and named presets of filters.**
- **Searching by a picture that is not in the library.** It needs the picture embedded by the
  same model the server uses, which the server does not offer for an upload that is not kept.
- **Showing weaker matches as a separate group.** *Broaden* and *Unrestricted* show them in
  one list.
- **Paging the old path by cursor.** Searches saved without a setting still page by number.
- **Video analysis** (several frames, speech, scenes, moments) and anything else that needs a
  model on the device or a service of its own: out of scope by decision.

## If Immich, or a backend of one's own, offered more

The engine sits behind two small interfaces, `RankedPageFetcher` (a page of a ranking after a
cursor) and `DensityProbe` (where the next few results after a distance end). A server that
offered the following would replace the probing and remove limits 2, 5 and 8:

```
POST /search/smart
{ "query" | "queryAssetId", "filter": { … , "ownerIds": {"in": […]} },
  "orderBy": "relevance", "size", "cursor",
  "withScores": true,                     // each item carries its distance
  "maxDistance": 0.71 }                   // or: "minScore" in a documented, model-independent scale
→ { "items": [{ …asset, "distance": 0.6431 }], "nextCursor",
    "distribution": { "count": 48211, "median": 0.812, "mad": 0.014 } }   // of the whole ranking
```

With `distance` per item and the distribution of the ranking in one answer, the cut is exact,
costs one request, and needs no cursor the server did not issue. `ownerIds` in the filter would
end the reading and discarding of other libraries' results.
