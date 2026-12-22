# SL-001 – Partner Library Search Filtering

Search in SkyLab Photos can be limited to chosen libraries: everything (the default, exactly as
upstream), my library, all partner libraries, one partner, several partners, or any mix of my
library and partners. It works against an unmodified Immich v3.4.2 server.

> **Since release 002** the choice of libraries applies to the whole app, with search able to
> have its own ([library-scope.md](library-scope.md)), and every search is planned by one executor
> that answers from the app's own database whenever it can
> ([advanced-search.md](advanced-search.md)). This page keeps the findings about the server and
> describes what is left of the original design: searches that need the server. Where the two
> differ, the newer pages are right; the differences are marked below.

## What the user sees

- **Library chip**, first in the search filter row. It shows the scope in effect
  ("All libraries", "Alex", "My library, Alex +1", …) and opens the **Search libraries** sheet.
- **Search libraries sheet**: shortcuts for *All libraries* and *All partner libraries*, a checkbox
  for *My library* and one per partner (name, email, profile picture), *Reset* and *Apply filter*.
  A selection with nothing in it cannot be applied.
- **Scope banner** under the chips while a restricted scope is active ("Searching in: …") with a
  *Reset* button. It stays visible above the results.
- Changing the scope re-runs the current search. The query and the other filters are kept.
- The scope combines with every existing filter and text search type (context, file name,
  description, OCR, people, location, camera, date, media type, rating, display options, tags).

## What the server offers (Immich v3.4.2, read from source)

| Question | Finding | Where |
|---|---|---|
| Is there an owner filter on search? | No. Neither the deprecated flat fields nor the structured `filter` tree (v3.2+) has `ownerId`/`userIds`. | `server/src/dtos/search.dto.ts` |
| Whose assets does search cover? | The caller's plus those of partners **who share with the caller and are shown in the caller's timeline**. | `SearchService.getUserIdsToSearch` → `getMyPartnerIds({ timelineEnabled: true })` |
| Can a partner with timeline display off be searched? | No. The server leaves them out of the search universe. | same |
| Do results say who owns each asset? | Yes: `AssetResponseDto.ownerId`. | `open-api/immich-openapi-specs.json` |
| How does the mobile app page? | Deprecated flat fields with `page`: metadata 1000 per page, smart 100 per page. | `mobile/lib/infrastructure/repositories/search_api.repository.dart` |
| Does smart search have a continuation? | Flat shape: yes, `page`. Structured shape: no cursor, at most `size` ≤ 1000 results. | `SearchService.searchSmart` / `searchSmartV3` |
| Is `libraryId` an owner? | No. It identifies an external library; uploaded assets have none. | `asset.libraryId` |
| Any partner-specific endpoint that searches? | No. `/timeline/bucket(s)` accept `userId` but have no text or smart search. | OpenAPI spec |

Approaches that were considered and rejected:

- **`originalPath` prefix as an owner proxy.** Depends on the storage template, storage labels and
  external libraries. It cannot be proven to select exactly one owner's assets.
- **`or` of `id` filters built from the local database.** No size bound on the request, and it
  would need the partner's whole asset list for every search.
- **Timeline endpoint with `userId`.** Owner-specific, but it only filters by a few flags, so it
  would mean downloading a partner's library to search it.

So priorities 1 and 2 of the brief (server-side owner filtering, partner-specific search
endpoints) do not exist in v3.4.2, and the feature uses priority 3.

## How it works

**Release 002:** a search without smart text, text recognition or tags (file name, description,
people, place, camera, date, type, rating, display options) within chosen libraries is no longer
scanned page by page. The app's own database answers it in one query: complete, with an exact
count, also offline. The scan below remains for the searches only the server can answer.

Results from the server are filtered on the device by `ownerId`, in the server's own order:

1. The app asks the server for a page, as upstream does.
2. Only assets whose owner is in the chosen scope are kept. Order is unchanged.
3. If too few were kept, the next page is fetched, and so on, until one of:
   - **enough** in-scope results for a screenful (40), with more pages left for later;
   - **exhausted**: the server has no more results, so everything was checked;
   - **budget**: 5 metadata pages (5,000 results) or 4 smart pages of 500 (2,000 results) were
     scanned in one go. The screen then says how many results were checked and offers
     *Keep searching*, which resumes from the next page.
4. Scrolling to the end loads more in the same way.

With the default scope nothing is filtered, exactly one page is fetched per load with upstream's
page sizes, and no extra request is made.

Other rules the code enforces:

- **Never widened.** A partner who stopped sharing is removed from the stored scope. If nothing is
  left, no search is sent and the screen asks the user to choose libraries. The scope never falls
  back to "my library" or "all". (Release 001 also removed a partner whose timeline display was
  turned off. Since release 002 such a partner stays selected: see limitation 1.) Release 001
  also removed a partner as soon as the app's database stopped listing them, which happens at
  every sign-out: a stored choice did not survive signing out and in. Since release 002 only the
  server's own answer removes a partner from a stored choice
  ([library-scope.md](library-scope.md)).
- **Stale results are dropped.** Each search carries a generation number; a response that arrives
  after the query or scope changed is discarded, and scanning stops between pages.
- **Errors are shown as errors**, with *Retry* resuming from the page that failed. (Upstream shows
  a failed search as "no results".)
- **No de-duplication by content.** Only the same asset ID counts as a repeat (offset paging can
  repeat a row when the library changes mid-search). Identical photos owned by different people
  are separate results.
- **Partner discovery** uses the partner table the app already syncs, plus
  `GET /partners?direction=shared-with` when the sheet opens and when a restricted search starts,
  so a revoked share is noticed before the next sync. Only incoming shares are listed. Partners
  are stored by user ID and displayed by their current name.
- **Persistence.** The choice is stored per server URL and user ID in
  `Application Support/skylab/library_scope.json`, separate from upstream's storage. First use is
  "All libraries". A search waits for the stored choice to load, so a restricted scope is not
  bypassed at startup. Release 002 stores the app-wide choice and the search's own choice
  side by side; what release 001 stored becomes the search's own choice
  (see [library-scope.md](library-scope.md)).

Code: `mobile/lib/skylab/partner_search/` (`library_scope.model.dart` rules,
`scoped_search.service.dart` scanning, `library_scope.provider.dart` state,
`library_scope_store.dart` persistence, `widgets/` UI).

## Limitations (stated plainly)

1. **Partners not shown in the timeline are left out by the server's search.** This is a server
   rule and still holds for smart search, text recognition and tags. Since release 002 such a
   partner can be chosen by name: every search the device answers includes them, and a search the
   server answers says which libraries it could not cover. The app does not change the timeline
   setting itself.
2. **Smart search is one ranking across all libraries.** There is no "match / no match" boundary:
   every asset has a rank. Results for the chosen libraries are picked from that ranking in order.
   If a chosen library is a small part of the whole, its results are spread thinly and finding
   them means scanning deep. The app scans the top 2,000 per step and says so; it presents a
   scoped smart search as complete only when the server has returned its whole ranking.
3. **Cost grows with sparsity**, for searches the server answers. Finding a few partner assets
   among many of your own means fetching pages that are mostly discarded. The budget keeps each
   step bounded; the user decides whether to continue. Searches the device answers have no such
   cost.
4. **Pickers are not scope-aware.** Location, camera and people suggestions come from the server
   for all searchable libraries. Choosing a value the selected library does not have gives no
   results.
5. **People.** The people filter uses the signed-in user's people. Results inside a partner
   library are whatever the server associates with those people.
6. **Server visibility is unchanged.** For example, a favourites search includes partners'
   favourites when partners are in scope. That is upstream behaviour.

## What would break it

- The scan relies on the deprecated flat `page` parameter, which upstream marks for removal in v4
  (`TODO(v4)` in the server). The structured replacement pages metadata search with a cursor, but
  has **no continuation for smart search**. If the app moves to it without a server-side owner
  filter, scoped smart search is limited to the top 1,000 global results.
- `skylab/upstream/report.sh` flags upstream changes to the search DTO, service and repository,
  and says if an owner filter appears.

**Immich v4.0.1 (rehearsed on 22 December 2026).** The flat `page` parameter is still there, and
smart search has gained a continuation of its own (`cursor` in the request, `nextCursor` in the
answer). Two things changed for an app that still pages with `page`:

- The answer lost `albums`, `assets.total` and `assets.facets`. A v3.4.2 client fails on it;
  release 005 puts the three back before the client reads the answer
  (`mobile/lib/skylab/compat/server_compat.dart`).
- The pages are no longer cut from one ranking. v3.4.2 orders by distance and then by asset ID;
  v4 orders by distance alone and stores the vectors with less precision. Postgres then answers
  one page from the vector index and another from a full sort, whichever it reckons cheaper, and
  the two orders differ by a few places. Read page by page, a ranking can repeat a result and
  leave another out, and the same first page asked twice can differ at its end. On the test data:
  5 of 1,333 results in one reading, none in the 72 readings after it. The app shows a repeated
  result once (`SearchAccumulator`); a result the server leaves out is not shown. No owner
  filter was added, so the scan is still needed. The exact way on v4 is the cursor. Upstream's
  own v4.0.1 app does not use it (its search still sends `page`), so moving the fork's reading
  of a smart search to the cursor is the fork's own work: the cursor comes only with the
  structured `filter` shape of the request, which the fork's search would have to build.

## Future server proposal (not part of this project)

The smallest upstream-compatible change that makes scoped search exact and cheap, including smart
search: an owner filter in the structured search filter, intersected with what the caller may see.

```ts
// server/src/dtos/search.dto.ts – searchFilterBranchShape
ownerId: IdsFilterSchema.pick({ any: true, none: true }),   // { any?: uuid[], none?: uuid[] }

// server/src/services/search.service.ts – resolveSearchScopeV3
const allowed = await this.getUserIdsToSearch(auth);
const userIds = filter.ownerId?.any ? allowed.filter((id) => filter.ownerId.any.includes(id)) : allowed;
// `none` removes IDs from `userIds`. Access is still decided by `allowed`: the filter can only narrow it.
```

No schema change is needed: `asset.ownerId` is already indexed and already used for the scope.
With it the client-side scan and its limitations 2 and 3 disappear. Offering it upstream is a
separate decision.

## How it was tested

Synthetic data only. Ownership is always checked by asset ID and owner ID.

| # | Scenario | Covered by |
|---|---|---|
| 1 | No shared partners | model, provider, widget tests; server test as `dana` |
| 2–3 | One / several partners | model, provider, widget tests; server test |
| 4 | Only my assets | model, service, server tests |
| 5–6 | Only partner A / only partner B | model, service, server tests; simulator test (A) |
| 7 | Partners A and B | model, service, widget, server tests |
| 8 | All partners, not mine | model, service, widget, server tests; simulator test |
| 9 | Mine plus one partner | model, service, widget, server tests |
| 10 | All libraries | service, notifier, server tests; simulator test |
| 11 | Scope plus other filters | server test (description, city, camera, video/photo, favourites, date range, OCR) |
| 12 | Matches only on later pages | service, notifier tests; server test (1,200 newer own files); simulator test |
| 13 | Smart search with a limited global result set | service, notifier, widget tests; server test |
| 14 | Access revoked | model, provider, notifier, widget tests; server test (share removed and restored) |
| 15 | Partner renamed | model, provider, widget tests; server test |
| 16 | Shared, timeline display off | model, provider, widget tests; server test (`casey`) |
| 17 | Scope kept after restart | store, provider tests; simulator test |
| 18 | Other server / other account | store, provider tests |
| 19 | No results | service, notifier, widget tests; server test |
| 20 | Network and server errors | service, notifier, widget tests; server test (dead port, bad key) |
| 21 | Rapid scope and query changes | notifier tests |
| 22 | No stale or out-of-scope results | notifier tests; every server and simulator assertion |

- Unit and widget tests: `mobile/test/skylab/partner_search/` (84 tests, run in CI).
- Server tests: `mobile/test/skylab/e2e/partner_search_server_test.dart` (30 tests). They run the
  app's own request, paging and filtering code against the real v3.4.2 server in
  `skylab/test-env`, and are skipped unless `SKYLAB_E2E_MANIFEST` is set.
- Simulator test: `mobile/integration_test/skylab/partner_search_ui_test.dart` (2 tests) drives the
  real app (login screen, search screen, library sheet) against the same server. It stubs only the
  gallery permission request and the device photo sync, which raise a system prompt.

```sh
cd skylab/test-env && ./up.sh && python3 seed.py          # once
cd mobile
SKYLAB_E2E_MANIFEST=$PWD/../skylab/test-env/.state/manifest.json \
  flutter test test/skylab/e2e/partner_search_server_test.dart
python3 ../skylab/test-env/e2e-defines.py > ../skylab/test-env/.state/e2e-defines.json
flutter test integration_test/skylab/partner_search_ui_test.dart -d <simulator> \
  --dart-define-from-file=../skylab/test-env/.state/e2e-defines.json
```
