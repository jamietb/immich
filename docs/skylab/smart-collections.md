# SL-003 – Saved Searches and Smart Collections

A smart collection is a saved search. It holds no photos: every time it is opened the search runs
again, so it always shows what matches now. It lives in SkyLab Photos on this device only and
works against an unmodified Immich v3.4.2 server.

Smart collections do **not** appear in the official Immich app or in the web interface, and they
are not synchronised to any service. To keep or move them, export them to a file (below).

## What the user sees

- **Albums tab → Smart collections**: a row of cards above the albums, each with a cover, the
  name, a small sparkle mark (so it cannot be taken for an album) and the count from its last
  refresh. *See all* opens the full list; *New* starts a search to save.
- **Search screen → Save search**: saves the search as it is on screen. The dialog shows what
  that is and lets three parts be left out, each with its own tick box: the **libraries**, the
  **advanced filters** and the **order** (see "What a saved search holds"). A search needs no
  text: filters and an order are enough.
- **Smart collections list**: cover, name, a one-line summary of the conditions, the libraries,
  the count if it is known ("128 items", "at least 40 items", or nothing; never a guess) and the
  last successful refresh. Drag to reorder, pin, rename, duplicate, delete; a menu with *Import*
  and *Export*.
- **A smart collection**: the results in the usual grid, in the saved order, under a header with
  the summary. Pull down to refresh. Menu: *Details*, *Edit search*, *Rename*, *Duplicate*,
  *Libraries*, *Choose cover*, *Automatic cover*, *Pin*, *Refresh*, *Delete*.
- **Details** shows the whole saved search without opening any filter: text and how it is
  matched, libraries, albums included and excluded, every advanced filter, the order, and what
  limits apply to this kind of search.
- **Edit search** opens the search screen with the saved search loaded: text, chips, advanced
  filters, order and libraries. The results are a live preview, and nothing is stored while
  filters are changed. Saving then offers two different things: **Update** changes the saved
  search; **Save as new** stores the changed search under a name of its own and leaves the first
  one exactly as it was. *Stop editing* stores nothing.

Photos in a smart collection are ordinary photos: the viewer, sharing, adding to an album and
deleting are the app's own actions with their usual permissions. A partner's photo is no more
editable or deletable here than anywhere else.

**Deleting a smart collection deletes the saved search and nothing else.** The confirmation says
so. No photo is deleted, moved or changed.

## What a saved search holds

One definition, the same one the search screen works with (`SkylabQuery` plus the libraries):

| Part | Always saved? | When it is left out |
|---|---|---|
| Search text and how it is matched (smart search, file name, description, text in pictures), and upstream's own filters (people, place, camera, date, type, rating, display) | Yes | – |
| Libraries | Optional | The saved search follows whatever libraries the app shows when it is opened. |
| Advanced filters: every filter of the Advanced sheet, with its exact meaning (any / all / none, ranges, relative dates as rules, albums by ID) | Optional; ticked when the search has any | The saved search has no advanced filter. |
| Order: field and direction, and the second order (*Then by*) when one was chosen | Optional; ticked when an order was chosen | The default of that kind of search: best match first for smart search, newest first otherwise. |
| Relevance of a smart search or a search by picture (SL-005): the preset and the candidate limit | Yes, for a search the server ranks | A search that is not ranked has none. A search saved before release 4.0.1-002 has none either, and keeps none until it is edited: see [search-relevance.md](search-relevance.md#saved-searches). |
| Assets taken out of the results by hand (SL-005), by ID, at most 500 | Yes, when there are any | – |

- A part that is left out is not stored at all. Opening the saved search later takes nothing
  from whatever search was on screen before: no stray filter, no leftover order.
- There is no list of "filters that can be saved". The saved search holds the search definition
  itself, so a filter added to the Advanced sheet later is saved without further work. A test
  fails when a new filter is not part of the stored example
  (`test/skylab/collections/saved_search_compat_test.dart`).
- A saved search is a definition, never a list of assets. Every opening and every refresh asks
  again: new uploads, assets added to or taken out of an album, changed ratings or descriptions,
  deleted assets, changed sharing, a renamed album and the dates of "last 30 days" are all as
  they are at that moment.

### Albums

A saved search can be limited to one or more albums, exclude albums, or ask for assets in no
album. The rules are those of every search ([advanced-search.md](advanced-search.md#albums)):

- The album's **ID** is stored, with the name it had. The name shown is the name of today.
- An album and the libraries are two restrictions. With *All libraries*, everything in the album
  is found, whoever put it there; with chosen libraries, what is in the album and belongs to them.
- If an album was **deleted, or is no longer shared** with the account, the saved search says so
  on its page, in its details and in the filters. It is not removed from the definition and
  nothing wider is searched in its place: with no album left the saved search shows nothing.
  *Edit search* is where another album is chosen, or the missing one taken out.

### Order

Any field in either direction, and a second one for results the first leaves equal (the table
is in [advanced-search.md](advanced-search.md#order)). For a search the device answers, the
order covers everything that matches, across all pages: "videos of this album, longest first"
starts with the longest video even when it is the oldest asset of the library. For a smart
search with a relevance setting the order covers exactly the results that qualify: "motorbike
videos, longest first" is the motorbike videos by length, and no other video
([search-relevance.md](search-relevance.md)). A smart search saved before release 4.0.1-002 has
no setting; its order covers its 1,500 best matches, which are all fetched before anything is
shown, and more are included when the user asks at the end of the list, never by scrolling.
The screen says which of the two it is.

### The save dialog

One dialog, no steps: the name, then "What is saved":

| Row | Tick box | What it shows |
|---|---|---|
| Search | none: always saved | The text and how it is matched, upstream's filters, or "No search text" |
| Libraries | on = always these libraries; off = follows the app | The libraries of the search, or that it follows the app |
| Advanced filters (N) | on when the search has any; greyed out when it has none | The first three filters and how many more |
| Order | on when an order was chosen; greyed out for the default | The field and direction |

- *Everything that will be saved* opens the full list, the same one *Details* shows later, and
  follows the tick boxes as they change.
- A search with nothing in it (no text, no filter) cannot be saved; the dialog says why.
- "Done" on the keyboard puts the keyboard away. It never saves: saving is the dialog's buttons.
- While a saved search is being edited the buttons are *Update* and *Save as new*, with one line
  saying which saved search is being edited. The keyboard stays down, since the name is there.
- Album names are stored as they are on the day of saving.

### What a saved search says about its own limits

Shown under *Details* and in the save dialog's full list, from the search itself:

| Search | What it says |
|---|---|
| Filters and an order only, or file name / description text, within chosen libraries or with any advanced filter or order | Answered from this device: complete, with an exact count, and also offline. |
| The same with all libraries and no advanced filter or order | The server answers it page by page, as in the official app; it needs a connection. |
| Smart search with a relevance setting | It ranks the whole library and has no cut-off of its own; the results end where, by the setting, they stop fitting the search. That is an estimate: something that fits can be left out, and something unrelated can get in. |
| The same with an order | The order is applied to the results that qualify, and adds none. |
| Smart search set to "Unrestricted" | These are its best matches as far as the limit goes, whatever they show. |
| Smart search saved before release 4.0.1-002 (no setting) | It ranks everything and has no cut-off: the results are the best matches, not a complete list. |
| The same with an order | The order is applied to the 1,500 best matches, not to everything. They are all fetched before anything is shown; more can be included from the results. |
| The same in one album | It covers the user's library and the partners shown in the timeline; what other members added is not searched, and the screen says how much that is. |
| The same in several albums | The server is asked about everything and the albums are checked on the device, within a limit. |
| Text in pictures, tags | Searched by the server page by page, within a limit. With an order, the results are fetched completely before they are shown; a very large result stops at a limit and says so. |

## What can be saved

Everything the search screen can express; see the capability matrix in
[advanced-search.md](advanced-search.md). Some examples (none of them is built in, and the app
creates no collection by itself):

| Collection | How it is built |
|---|---|
| A pet | Smart search for the animal, all libraries |
| Family | People: all or any of the chosen people; chosen partner libraries |
| Receipts | Text recognition search for "receipt" or "invoice"; or a description word |
| Recent videos | Media type video; taken in the last 30 days |
| Screenshots to review | Likely screenshots only; taken in the last 90 days |
| Large videos | Media type video; file size from 500 MB; largest first |
| The longest videos of an album | That album; media type video; duration, longest first. No search text. |
| Cats in the family album | Smart search for "cat"; that album. Best match first. |
| A partner's photos in a shared album | That album; that partner's library |
| Unorganised photos | Media type photo; in no album |
| One partner's camera | That partner's library; camera make and model |

## Dates that move

A date condition is stored as the rule the user chose: "last 30 days", "this month", "on this day
in earlier years", a rolling range, particular years or months, or fixed dates. Rules are turned
into dates at the moment the collection is opened or refreshed, never when it is saved. Days are
calendar days as the timeline shows them, so time zones and clock changes cannot shift a boundary.

## Libraries

Each collection either **follows the app** or has **its own libraries**:

- *Follows the app*: it uses whatever the app-wide choice is at the moment it runs. Change the
  choice and an open collection runs again.
- *Its own libraries*: fixed. Changing the app-wide choice does not change it.

The save dialog asks, and proposes "its own" when the search was limited to particular libraries.
*Libraries* in the collection's menu changes it later.

When a partner in a fixed selection stops sharing, the collection keeps its definition, shows no
assets of that partner, and is never widened to anyone else. If none of its libraries is left it
shows nothing and says why. A partner who is hidden from the timeline can be part of a collection;
smart and text-recognition searches cannot cover them (a server rule) and the collection says so.

## Refreshing

- Opening a collection shows what is known at once (name, summary, last count and time) and runs
  the search. Pull-to-refresh runs it again and keeps the old results on screen until the new ones
  arrive; if the refresh fails they stay, with the error.
- The list and the Albums tab **never** run a search. They show the cover and count remembered
  from each collection's last refresh. Nothing polls and nothing runs in the background.
- A search that is replaced (the definition, the libraries or the screen changed) is dropped.
- Partial results are labelled: a filtered smart search that has not read the whole ranking says
  how many results were checked and offers *Keep searching*.
- Covers are ordinary thumbnails of the first result or of the photo the user chose. Originals are
  never downloaded for a cover.

## Storage

`Application Support/skylab/smart_collections.json`, one list per server URL and user ID:

```json
{"version": 1, "accounts": {"https://photos.example|<user id>": {
  "collections": [{
    "id": "<uuid>", "name": "Recent videos",
    "query": {"base": {}, "advanced": {"media": {"kinds": ["video"]},
              "dates": [{"field": "taken", "when": {"kind": "preset", "preset": "last30Days"}}]}},
    "scope": {"follow": true},
    "pinned": false, "createdAt": "…", "updatedAt": "…",
    "cache": {"refreshedAt": "…", "count": 12, "exact": true, "previewAssetIds": ["…"]}
  }],
  "unreadable": []
}}}
```

- The order of the list is the user's order; pinned collections are shown first.
- `id` is a UUID made when the collection is created and never changes.
- `cache` is what the last refresh found. It is not part of the definition and is dropped when
  the search or the libraries change.
- No copy of any photo is stored: only asset IDs for covers and previews.
- **Release 003 changed nothing in this format.** Advanced filters and the order were part of
  it from the start; the new orders (for example `durationShortest`) are new names in the
  existing `sort` field. The file version is still 1, and every saved search of release 002 is
  read as it was saved: `test/skylab/collections/fixtures/store_v1_release_002.json` is a file
  as release 002 wrote it, and a test reads it and writes it back unchanged. A build that does
  not know an order leaves that one saved search alone (see "Strictness") instead of showing it
  in another order.
- **Release 4.0.1-003 added two kinds of relevance setting** and changed nothing else:
  `"relevance": {"preset": "custom", "level": 5}` (a position from 0 to 20 on the strictness
  scale, where 4 is Broad, 7 Balanced, 10 Strict and 13 Very strict; `candidates` as before)
  and `"relevance": {"preset": "bestMatches", "best": 50}` (1 to 2,000; no `candidates`).
  Release 4.0.1-002 does not know them and leaves a search that has one alone, in the file
  and off the screen, until a build that knows it reads the file again. The fixtures of
  releases 002 and 4.0.1-002 are still read and written back unchanged, beside those of
  4.0.1-003.
- **Release 4.0.1-002 added three optional parts to `query`** and changed nothing else:
  `"relevance": {"preset": "strict", "candidates": 250}` (presets `veryStrict`, `strict`,
  `balanced`, `broad`, `unrestricted`; `candidates` one of 25, 50, 100, 250, 500, 1000, 2000,
  0 for "no limit of my own", absent for automatic), `"thenBy": "<an order>"` and
  `"excluded": ["<asset id>", …]`. A search without them is stored exactly as before and the
  file version is still 1: the fixtures of release 002 are still read and written back
  unchanged, and `fixtures/store_v1_release_4.0.1-002.json` and
  `fixtures/export_v1_release_4.0.1-002.json` are files as this release writes them. A build
  from before leaves a search that has one of these parts alone, as it does with an order it
  does not know.
- **Versioning.** The file carries a version. A file from a newer version of the app is left
  exactly as it is and nothing is written until the app is updated. A file that is not valid is
  renamed to `smart_collections.json.corrupt-<timestamp>` and a fresh one is started. One invalid
  collection in a good file is skipped, kept under `unreadable` and tried again on every read.
- **Strictness.** A stored or imported search with a condition this version does not know is
  refused as a whole, never run without that condition: dropping a condition would make the
  collection show more than was saved.
- Other accounts' collections in the same file are preserved on every write. Signing out and in,
  switching account or server, updating the app and restarting all keep them.

## Export and import

*Export* writes the definitions of all collections to `SkyLab-smart-collections-<date>.json` and
opens the share sheet (save to Files, AirDrop, …). *Import* opens the Files picker.

```json
{"format": "skylab-smart-collections", "version": 1, "exportedAt": "2026-12-04T12:00:00.000Z",
 "collections": [{
   "name": "Recent videos",
   "query": {"base": {}, "advanced": {"media": {"kinds": ["video"]}}},
   "scope": {"follow": true},
   "pinned": false
 }]}
```

- **Never in a file:** credentials, tokens, the server address, the account, collection IDs,
  cached counts, automatically chosen covers.
- **In a file, as part of a definition:** the server's identifiers of people and albums used in a
  search, the owners of fixed libraries (which can include the exporting user's own ID), and a
  cover the user chose. On another server or account they may refer to nothing; such a collection
  is simply empty until it is edited. The import screen says so.
- **Import checks everything before storing anything:** at most 1 MB, valid JSON, the right
  `format`, a `version` this app knows, at most 500 collections. Each collection is checked
  strictly; an invalid one is left out and reported, the rest are imported.
- An imported collection gets a new ID, fresh dates, no cache and a name that is not in use
  ("Receipts (2)"). Importing never overwrites: the same file twice gives copies.
- An export holds the complete definition: advanced filters, albums (ID and name) and the order
  included. Files exported by release 002 import unchanged
  (`fixtures/export_v1_release_002.json`). The format is plain data about a search, with nothing
  tied to this app's storage, so a later server-side home for saved searches can take it as it is.

## Where the code is

| What | Where |
|---|---|
| Definition, strict JSON | `mobile/lib/skylab/collections/smart_collection.model.dart` |
| Storage | `…/smart_collection_store.dart` |
| Export, import | `…/smart_collection_transfer.dart`, `skylab_files.dart` |
| State, refresh rules | `…/smart_collections.provider.dart` |
| Screens | `…/pages/`, `…/widgets/` |
| Meeting points with the search screen | `…/smart_collection_entry_points.dart`, `mobile/lib/skylab/search/widgets/search_page_extras.dart` |
| Native file picker | `mobile/ios/Runner/Core/SkylabFilesApi.swift` (channel `skylab/files`) |

Hooks in upstream files: one sliver in `album.page.dart`, one registration line in
`AppDelegate.swift`, and the search page hooks listed in advanced-search.md.

## How it was tested

- `mobile/test/skylab/collections/`: the definition and its strict JSON, the store (versions,
  a damaged file, other accounts' entries, an unreadable entry), export and import (limits,
  invalid files, name clashes, nothing private in a file), the refresh rules (no search from the
  list, a replaced search is dropped, a failed refresh keeps the old results), and every screen
  and dialog: the three tick boxes alone and together, nothing-to-save, the summaries, *Update*
  against *Save as new*, the keyboard, the details and the limits.
- `saved_search_compat_test.dart` with `fixtures/`: a store file and an export file as release
  002 wrote them, holding a saved search with every kind of condition. Read as saved, written
  back unchanged, imported unchanged; every order stored and read back; an order a build does
  not know.
- `mobile/test/skylab/search/saved_search_albums_database_test.dart`: saved searches limited to
  albums and ordered, run through the real executor on a real database: album and libraries as
  two restrictions, several and excluded albums, an order across more assets than a page holds
  (the longest video first although it is the oldest of 623), and the data changing underneath
  (a longer video added, an asset taken out, a deleted asset, a renamed album, a deleted album,
  a partner who no longer shares).
- `mobile/test/skylab/e2e/album_search_server_test.dart`, against the real v3.4.2 test server:
  what the server does with an album in a search (every member's assets for an ordinary search,
  the user's and timeline partners' only for a smart search, "all of them" for several albums).
- `mobile/integration_test/skylab/saved_search_ui_test.dart`, the real app on a simulator against
  the test server (`skylab/test-env/seed_saved.py`: three albums, assets of four owners, nine
  videos of distinct lengths of which the longest is the account's oldest asset):
  - 50 ordered results, computed from the server's data without the app, match by asset ID and
    position; smart search inside an album ranks as expected and says what it did not cover;
  - through the UI: no search text, an album, videos, duration longest first; saved with filters
    and order ticked; opened from the Albums tab in the same order;
  - a video is added to the album on the server and appears second after a refresh; taken out,
    it is gone; the album is renamed and the page shows the new name;
  - edited with the order reversed and saved as new: two saved searches, the first untouched;
  - an album deleted on the server, and an album a partner stops sharing: nothing is shown and
    the page says why;
  - after a restart both saved searches are in the store with album, filter and order.
- `features_ui_test.dart` (release 002) still passes with the new dialog.
- Not covered by automated tests: the iOS Files picker and share sheet themselves (see limit 4).

## Limits (stated plainly)

1. **This device only.** No sync, by design. Use export and import.
2. **Counts** are exact when the device's database answered the search, or when the server's
   results were read to the end. Otherwise the list says "at least N" or nothing.
3. **Smart, text-recognition and tag searches need the server**: such a collection shows its last
   known cover and count while offline, and an error with *Retry* when opened. Collections built
   from the other filters work offline.
4. **The file picker and the share sheet** are native iOS screens; they are covered by unit tests
   up to the channel and need a check on a real iPhone.
