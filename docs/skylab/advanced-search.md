# SL-004 – Advanced Search Filters

Search in SkyLab Photos keeps the upstream search screen (text field, filter chips) and adds an
**Advanced** chip. Its sheet holds the conditions upstream does not have. They combine with the
upstream filters, with the chosen libraries ([library-scope.md](library-scope.md)) and with each
other, and the whole search can be saved as a smart collection
([smart-collections.md](smart-collections.md)). It works against an unmodified Immich v4.0.1 server (the findings below were made on v3.4.2 and checked again for v4.0.1 on 22 December 2026: what the server syncs to the app and what its searches accept has the same fields).

## What the user sees

- **Advanced chip** in the filter row. It shows the number of active filters.
- **Advanced filters sheet**: collapsible sections (Search relevance, Words, People, Date and
  time, Location, Media type, Image properties, Video properties, File properties, Camera and
  EXIF, Albums and organisation, Order), each with *Clear*; *Reset all* and *Apply* at the bottom.
  Things Immich v4.0.1 cannot do are listed as disabled rows with the reason, never as controls.
- **Active filter chips** under the filter row, each removable on its own.
- **Result count** when it is exact, and plain notes when it is not: "not everything was checked
  yet", "Relevance: Balanced · 31 results of 31 candidates looked at", "not included: ‹library›".
- **Save search** next to the count.

A simple search needs none of this: with no advanced filter and all libraries the app sends
exactly the request upstream sends.

## How conditions combine

- Different conditions are joined with **AND**.
- Several values of one condition are alternatives (**ANY**): "country: Japan, France".
- Where both make sense there is a choice: words "all of these" or "any of these"; people "all"
  (the upstream People chip), "any of these", "none of these".
- Exclusions exist for words, people, albums, Live Photos, screenshots, edited, favourites and
  the yes/no properties. They are exact conditions on data, not hints to the smart search.
- **A missing value never matches.** A photo without ISO does not match "ISO up to 800", and does
  not match "ISO from 800" either. Missing is never treated as zero. An exclusion therefore keeps
  assets whose value is missing ("not in album B" includes photos in no album).

There is no query language. The saved form is a small JSON object (see smart-collections.md).

## How a search is carried out

The app keeps every asset it may show in its own database, kept current by the sync: the user's
and every partner's assets, with EXIF, albums, stacks and (for the own library) people and faces.
Most conditions can therefore be answered **on the device**: exactly, completely, with a true
count, and offline. Three things only exist on the server: smart (CLIP) ranking, the text
recognised in pictures of partners, and tags.

One place, `SkylabSearchExecutor`, plans every search (search screen and smart collections):

| Plan | When | What happens |
|---|---|---|
| **Server, as upstream** | No fork feature in use: all libraries, no advanced filter, default order | The request upstream sends, one page at a time. Nothing is filtered on the device. |
| **Device** | The search has no part that needs the server, and a fork feature is in use | One SQL query on the app's database with every condition and the allowed owners. Exact count. Pages of 500. Works offline. |
| **Server candidates, checked on the device** | Smart text, "similar photos", text recognition or tags are part of the search | The server is asked page by page, in its own order; when the search is limited to one album, about that album only. Each page is filtered by owner and, when there are advanced filters, checked against the database in one query. Scanning continues until a screenful is found, the server runs out, or the budget is spent (4 smart pages of 500, or 5 other pages of 1,000). The screen then says how many results were checked and offers *Keep searching*. A search with an order of its own is not shown page by page: it is fetched as a whole first (see "Order and relevance"). |
| **The server's ranking, cut by relevance** (SL-005) | Smart text or "similar photos", with a relevance setting: every new search, and every search saved since release 4.0.1-002 | The server ranks the assets the search covers (albums, type, place, camera, people, dates and rating are part of the request); the app reads the ranking best match first, checks owners and the remaining conditions against the database, and ends the results where the relevance setting says they stop fitting the search (measured against an even sample of the whole library, which the server ranks on request), at a number of best matches, or at the candidate limit. An order then orders exactly those; the closest matches that did not qualify are shown apart. See [search-relevance.md](search-relevance.md). |

Rules the code enforces:

- **Owners are always explicit.** A device query names the allowed owners; an empty list returns
  nothing without touching the database. Server results are filtered by owner ID.
- **Stale results are dropped.** Every search carries a generation number; a response that
  arrives after the query, the filters or the libraries changed is discarded, and scanning stops
  between pages.
- **Errors are errors**, with *Retry* resuming where it failed. An unusable choice of libraries
  sends no request at all.
- **No de-duplication by content.** Only the same asset ID counts as a repeat.
- **No per-asset requests and no originals.** A device search is one query; a candidate check is
  one query per server page.

Smart search stays what SL-001 said it is: one ranking over all libraries, with no boundary
between "matches" and "does not match". Filtering that ranking does not make it exhaustive, and
the app does not say it is: a filtered smart search is complete only when the server's whole
ranking has been read.

## Capability matrix

**Full** = exact and complete. **Limited** = works, with the stated limit. **No** = not possible
with Immich v4.0.1; shown as a disabled row or left out, never faked.

### Text

| Filter | Support | Runs on | Notes |
|---|---|---|---|
| Smart (natural language) search | Full | Server | Ranked by the server. With device filters or chosen libraries the ranking is scanned within a budget (see above). |
| File name contains | Full | Server (as upstream) or device | On the device the match ignores case for unaccented letters and treats `%` and `_` literally; the server also ignores accents. |
| Description contains | Full | Server or device | Same matching. |
| Text recognised in pictures (OCR) | Limited | Server, checked on device | The server's own fuzzy word matching. Covers the own library and partners shown in the timeline. |
| Exact phrase | Full for file name, description and words | Device | A phrase is matched as typed. Smart search and OCR have no exact mode. |
| Words that must appear (all / any) | Full | Device | Looked for in file name and description. |
| Words that must not appear | Full | Device | Same fields. |
| Excluding by meaning ("dogs, but not puppies") | No | – | CLIP ranking has no negation. Typing NOT into smart search would only add a word to the query, so the app does not offer it. Combine smart search with exact exclusions instead ("dogs", exclude screenshots). |

### People

| Filter | Support | Runs on | Notes |
|---|---|---|---|
| All of these people (upstream chip) | Full | Server or device | |
| Any of these people | Full | Device | |
| None of these people | Full | Device | |
| No other recognised person | Limited | Device | Other people may be present if the server did not recognise them; the sheet says so. |
| Has recognised faces / unnamed faces / no detected faces | Limited | Device | Face data exists for the own library (and for partners only when the server shares it). With this filter set, other people's assets never match: "no face known" is not "no face". |

People are the signed-in user's people; partners' people are not shared by Immich.

### Date and time

| Filter | Support | Runs on | Notes |
|---|---|---|---|
| Taken: fixed range (upstream chip) | Full | Server or device | The upstream chip compares instants, as the server does. |
| Taken: today, yesterday, last 7/30/90 days, last 12 months, this/last month, this/last year | Full | Device | Calendar days as the timeline shows them (the wall-clock date where the picture was taken). "Last 7 days" is today and the six days before. |
| Taken: rolling range (last N days/weeks/months/years) | Full | Device | |
| Taken: on this day in earlier years | Full | Device | On 29 February only leap years match. |
| Taken: particular years and/or months | Full | Device | |
| Uploaded: any of the above | Full | Device | Days of the device's time zone. |
| Modified: any of the above | Limited | Device | This is the file's own modification time, the only "modified" date the app receives. |

Relative dates are stored as rules ("last 30 days") and resolved every time the search runs.
Bounds are calendar dates, so a day on which the clocks change is still one day.

### Location

| Filter | Support | Runs on | Notes |
|---|---|---|---|
| Country, state/region, city | Full | Server (one value, upstream chip) or device (several) | Lists come from the libraries being searched. |
| Has GPS position / has none | Full | Device | |
| Within a radius of a place | Limited | Device | The place is looked up by name through the server (needs a connection) or typed as coordinates. Distances use a flat-map approximation: accurate to well under 1 % up to a few hundred kilometres, too long at continental scale. |
| Drawing an area on the map | No (not built) | – | The place lookup above replaces it. |

### Media, picture and file

| Filter | Support | Runs on | Notes |
|---|---|---|---|
| Photo / video / other | Full | Server or device | |
| Live Photo only / excluded | Full | Device | |
| Edited only / excluded | Limited | Device | Edits made in Immich. Editing done before upload is not recorded anywhere. |
| Screenshot only / excluded | Limited (estimate) | Device | Immich stores no screenshot flag. A "likely screenshot" is a PNG picture without camera details, or a picture with "screenshot" in its file name. Disclosed in the sheet. |
| Width, height (pixels) | Full | Device | As displayed, after rotation. |
| Megapixels | Full | Device | Not rounded. |
| Orientation (portrait, landscape, square) | Full | Device | |
| Aspect ratio (presets or range) | Full | Device | Presets are the ratio ±2 %. |
| File size | Full | Device | 1 MB is 1,048,576 bytes. |
| File format, file extension | Limited | Device | By the extension of the file name. The server keeps no separate format. |
| Rating (range) | Full | Device | Unrated never matches a range. The upstream chip offers one exact value. |
| Video duration | Full | Device | Setting it limits the search to videos. |
| Video resolution, size, orientation, aspect ratio | Full | Device | Same filters as for pictures. |
| Frame rate | No | – | The server sends it during sync, but the app's database (upstream's schema) has no column for it. Adding one would mean changing upstream's tables. |
| Video codec, HDR | No | – | Not sent to the app by v4.0.1. |

### Camera and EXIF

| Filter | Support | Runs on | Notes |
|---|---|---|---|
| Make, model | Full | Server (one value) or device (several) | |
| Lens | Full | Device | |
| ISO, aperture (f-number), focal length | Full | Device | |
| Shutter speed | Full | Device | Typed as `1/250` or in seconds. |
| Has camera details / has none | Full | Device | |
| GPS metadata present | Full | Device | Under Location. |
| Exposure compensation, flash | No | – | Not sent to the app by v4.0.1. |

### Albums and organisation

| Filter | Support | Runs on | Notes |
|---|---|---|---|
| Favourites / not favourites | Limited | Server or device | Favourites are personal: a partner's asset is never a favourite of this account, so "not favourites" includes every partner asset. |
| In any album / in no album | Full | Server (upstream "not in any album") or device | Albums this account can see: its own and those shared with it. A partner's private albums are unknown, so their assets count as "in no album". |
| In any of these albums / in none of them | Full | Device; for a smart search limited to one album, the server | See "Albums" below. |
| Archived | Limited | Server or device | The upstream display option. Own library only; partners' archived assets are not shared. |
| Stacked / not stacked | Full | Device | |
| Has a description / has none | Full | Device | |
| Has tags / has none | No | – | Tags are not sent to the app's database. Selected tags still work through the upstream Tags chip, on the server. |

Searching never changes an album, a tag, a rating or any other data.

#### Albums

- **An album is its ID.** A search (and a saved search) stores the album's ID and the name it had
  then. The name shown is the album's name of today, so a renamed album is still the same album.
- **An album and a choice of libraries are two restrictions, and both hold.** An album can hold
  assets of several people.
  - With chosen libraries the search returns what is in the album *and* belongs to those
    libraries.
  - With *All libraries* it returns everything in the album, whoever put it there, also assets of
    members who are not partners: being able to open an album is what gives access to them, on the
    album's own page and in the server's own album search alike. Such a person's assets appear
    with the album only, never in any other search.
- **Several albums** under "in any of these" mean: in at least one of them.
- **An album that is gone** (deleted, or no longer shared with the account) is never replaced by
  anything wider. If it was the only album of the search, the search returns nothing, sends no
  request, and says which album is missing. If others remain, they are searched and the missing
  one is named. The album stays in the search until the user takes it out.
- **Smart search inside an album.** With one album, the server is asked about that album, so the
  best matches are those *of the album* (not a few album members among the best matches of
  everything). The server's smart search covers the user's library and the partners shown in the
  timeline, also inside an album: what other members put into the album is counted and the
  screen says "N items … smart search does not cover them". With several albums the server would
  want assets that are in *all* of them, so it is asked about everything and the albums are
  checked on the device, within the usual scan budget.

### Order

An order is a field and a direction, and optionally a second one (*Then by*) for results the
first leaves equal:

| Field | Directions | Notes |
|---|---|---|
| Default | – | Best match first for a smart search, newest first otherwise. As a second order: best match first for a smart search with a relevance setting, newest first otherwise. |
| Date taken | newest / oldest first | By the day the timeline shows, then by the moment. |
| Date uploaded | newest / oldest first | |
| Date modified | newest / oldest first | The file's own modification time (see "Date and time"). |
| File name | A to Z / Z to A | Ignoring upper and lower case. |
| File size | largest / smallest first | |
| Resolution | highest / lowest first | Pixels (width × height). Megapixels is the same order. |
| Duration | longest / shortest first | |
| Rating | highest / lowest first | |

Rules that hold for every field:

- An asset that has **no value** for the field (no rating, unknown size, a photo when ordering by
  duration) comes **after all assets that have one, in both directions**.
- Equal assets go by the second order when one was chosen, then (for a smart search with a
  relevance setting) best match first, then newest first, then by ID. The order is therefore
  total: paging never repeats or drops an asset.

| Search | Support | What the order covers |
|---|---|---|
| Answered by the device (no smart text, text in pictures or tags) | Full | **Everything that matches.** The database returns the results in that order, page by page, so the longest video is first even when it is the oldest asset of the library. |
| Text in pictures, tags | Full, up to a limit | **Everything that matches.** The server returns these in its own order (newest first), so the app fetches all of them first (pages of 1,000), puts them in order once and only then shows them. A result of more than 20,000 stops there; the screen says so and *Keep searching* goes on. File size, rating and modification time, which a search result does not carry, are read from the device's database. |
| Smart search, "similar photos", with a relevance setting (SL-005) | Full, for what qualifies | **The results that qualify, and no others.** The search is cut where its results stop being relevant (or at its candidate limit) before the order is applied; the order then covers exactly what is shown, with the note "Sorted among these results only: the order added none". Changing the order asks the server nothing. [search-relevance.md](search-relevance.md). |
| Smart search, "similar photos", saved before release 4.0.1-002 (no relevance setting) | Limited | **The 1,500 best matches.** The server ranks every asset for a text and returns no score, so "all matches" does not exist. The app fetches the 1,500 best matches (counted after the libraries and the advanced filters; three requests of 500), puts them in order once and shows them, with the note "Sorted among the 1,500 best matches, not among everything". Scrolling never fetches more. At the end of the list *Include more matches* fetches the next 1,500 and orders the whole again, because it was asked for. |
| Relevance | Settings, not a number | Immich v4.0.1 returns no score with a result. The app does not show or ask for one; it places the cut by comparing distances with the bulk of the same query, measured on a sample of the library (Very strict, Strict, Balanced, Broad, a strictness of one's own on the same scale), or takes a number of best matches, or the ranking as it is (Unrestricted). [search-relevance.md](search-relevance.md). |

Smart search ranks *every* asset and has no cut-off of its own, so "the longest of the cat
videos" has no exact meaning. Until release 4.0.1-001 the app gave "the longest among the 1,500
best matches", which for a small set (the videos of a library, say) is everything there is,
whatever it shows: the fault SL-005 fixes. A search now ends where its results stop being
relevant, and the order is an order of those. The 1,500 remain for a search that was saved
before and has no relevance setting (*Include more matches* then fetches the next 1,500);
it keeps behaving as it was saved until it is edited.

**Never piece by piece.** An order is only right over everything it is applied to. Release 003
fetched a screenful of a server search, ordered it, and sorted every further page in as the list
was scrolled: results then appeared above ones that were already on screen (reported by the
owner on 11 December 2026). Since release 004 server results in an order of their own are
fetched as a whole before anything is shown (`ScopedSearchService.fetch(whole: true)`,
`SearchBatch.whole`), the end of the list fetches nothing (`SearchAccumulator.continuesOnScroll`),
and more is fetched only by *Include more matches*, *Keep searching* or *Retry*. The limits are
in `ScopedSearchLimits` (`wholeSmartMatches` 1,500, `wholeSmartPages` 20 pages of 500,
`wholeMetadataPages` 20 pages of 1,000). Tests: `ordered_server_search_test.dart`, and on the
real server `saved_search_ui_test.dart` (which sets the number to 500, because the test library
holds 1,331 assets: the 500 best matches at once, the same list after scrolling to the end,
1,000 after asking, and the whole ranking in exactly the database's order).

**With an Immich v4 server** the best matches of a smart search are not exactly the same set
every time, and its pages can overlap by a few results (see "What would break it" in
[partner-search.md](partner-search.md)). The app's promise is unchanged and is what the tests
check on both versions: one list, each result once, in the chosen order, which scrolling never
changes. The number in *These are the N best matches* is the number shown, so it can be a few
short of 1,500.

## Screens

| Where | What applies |
|---|---|
| Search screen | Upstream filters, advanced filters, order, and the libraries of the search (its own choice or the app's). |
| Smart collection | Exactly the saved search and its libraries. |
| Other screens | Only the app-wide choice of libraries (library-scope.md). |

## Local data and migrations

SL-004 adds no table and no column: it reads upstream's database as it is. The advanced filters of
the search screen are not persisted on their own; they live as long as the search screen, like
upstream's filters. A saved search is stored by SL-003.

## Where the code is

| What | Where |
|---|---|
| Conditions and their JSON form | `mobile/lib/skylab/search/advanced_criteria.dart`, `date_criterion.dart`, `skylab_query.dart` |
| Database search (contract, SQL, implementation) | `…/local_search.dart`, `local_search.sql.dart`, `local_search.repository.dart` |
| Planning and running, result accumulation | `…/search_executor.dart`, `search_results.controller.dart` |
| Server paging with owner filter and candidate check | `mobile/lib/skylab/partner_search/scoped_search.service.dart` |
| Sheet, chips, texts | `…/search/widgets/advanced_*.dart`, `active_filter_chips.dart`, `advanced_filter_labels.dart` |
| Search screen glue | `…/search/widgets/search_page_extras.dart`, `search_page_support.dart` |

## Performance

Measured for release 002; the full tables and how to repeat them are in
[performance.md](performance.md).

- A device search is one SQL statement that starts from the allowed owners, on an index upstream
  already has. On 150,000 assets a page of 500 takes 6–180 ms and an exact count 0.2–180 ms on the
  Mac, depending on the filter; checking 1,000 server candidates takes 74 ms.
- On the simulator a search within one partner's library went from 183 ms and two server requests
  (release 001, scanning the server's pages) to 78 ms and none.
- Lists for the pickers (cameras, places, file types) are one grouped query when the sheet opens
  (about 0.45 s on 150,000 assets), not while typing.
- Nothing polls. A search runs when the user changes it, scrolls to the end, or opens a smart
  collection.
- No index was added and upstream's database schema is unchanged.

## How it was tested

- `mobile/test/skylab/search/`: the conditions and their JSON (strict: anything unknown is
  refused, never ignored), the date rules across month, year and daylight-saving boundaries, the
  SQL and the database search on an in-memory database with assets of several owners (including a
  former partner and a stranger from a shared album, who must never appear), the planner, the
  executor, the result accumulation and the sheet.
- `mobile/integration_test/skylab/features_ui_test.dart`: the real app on a simulator, signed in
  to the test server. 67 named cases × 5 sets of libraries are compared, by asset ID, with
  `expectations.json`, which `skylab/test-env/expectations.py` computes from the server's own data
  in plain Python without looking at the app. Then the library sheet, the advanced sheet, saving, opening and deleting a smart collection are driven through the UI.
