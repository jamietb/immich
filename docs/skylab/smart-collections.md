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
- **Search screen → Save search**: saves everything the search consists of: the text and how it
  is matched, the upstream filters, the advanced filters, the order, and how libraries are
  handled.
- **Smart collections list**: cover, name, a one-line summary of the conditions, the libraries,
  the count if it is known ("128 items", "at least 40 items", or nothing; never a guess) and the
  last successful refresh. Drag to reorder, pin, rename, duplicate, delete; a menu with *Import*
  and *Export*.
- **A smart collection**: the results in the usual grid, under a header with the summary. Pull
  down to refresh. Menu: *Edit search*, *Rename*, *Duplicate*, *Libraries*, *Choose cover*,
  *Automatic cover*, *Pin*, *Refresh*, *Delete*.
- **Edit search** opens the search screen with the saved search loaded: text, chips, advanced
  filters and libraries. The results are a live preview. *Save changes* stores it; *Stop editing*
  leaves the collection as it was.

Photos in a smart collection are ordinary photos: the viewer, sharing, adding to an album and
deleting are the app's own actions with their usual permissions. A partner's photo is no more
editable or deletable here than anywhere else.

**Deleting a smart collection deletes the saved search and nothing else.** The confirmation says
so. No photo is deleted, moved or changed.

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
| Large videos | Media type video; file size from 500 MB |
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
  and dialog.
- `mobile/integration_test/skylab/features_ui_test.dart`, on a simulator against the test server:
  a search with advanced filters is saved through the dialog, appears on the Albums tab, opens
  with exactly the expected assets (by ID), follows the app's libraries or keeps its own, exports
  a file that holds the definition and nothing else, is deleted without touching any asset on the
  server, and is still there after a restart.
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
