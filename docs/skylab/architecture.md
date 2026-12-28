# SkyLab Photos – architecture

SkyLab Photos is a fork of the [Immich](https://github.com/immich-app/immich) mobile app (Flutter),
built for iOS only and distributed through internal TestFlight. It talks to an **unmodified** Immich
server. The server, web, Android and machine-learning code in this repository is upstream's and is
not built or changed here.

Immich is licensed under AGPL-3.0 (`LICENSE`). The fork keeps upstream's licence, notices and
in-app Immich branding; only the home-screen icon and name differ so the two apps can be told apart.

## Guiding rule

Keep the fork's changes small, separate and easy to find, so that upstream releases keep merging.

- New code lives in directories that upstream does not have:
  `mobile/lib/skylab/`, `mobile/test/skylab/`, `mobile/integration_test/skylab/`, `skylab/`,
  `docs/skylab/`, `.github/workflows/skylab-*.yml`.
- Upstream files are edited only where a hook is unavoidable. Every such edit carries a
  `SKYLAB` comment (`SKYLAB(SL-001)` for a feature), and the file is listed in
  `skylab/upstream/hooks.txt`. `git grep -n SKYLAB` shows all of them.
- A feature gets an ID (`SL-nnn`), its own directory under `mobile/lib/skylab/`, its own tests and
  an entry in [features.md](features.md).

## Layout

| Path | What it holds |
|---|---|
| `mobile/ios/Skylab.xcconfig` | The fork's identity: team, bundle IDs, App Group, display name, URL scheme, icon set |
| `mobile/ios/Runner/Assets.xcassets/SkylabAppIcon.appiconset` | App icon (source: `skylab/branding/skylab-photos-icon.svg`) |
| `mobile/lib/skylab/skylab_config.dart` | Fork-wide Dart constants |
| `mobile/lib/skylab/partner_search/` | SL-001/SL-002: the choice of libraries (rules, persistence, state, sheet) and the server search that filters by owner |
| `mobile/lib/skylab/library/` | SL-002: what each scoped screen shows, the "Showing: …" line, the owner badge |
| `mobile/lib/skylab/search/` | SL-004: conditions, database search, planner and executor, advanced filter sheet, search-screen glue |
| `mobile/lib/skylab/collections/` | SL-003: smart collections (definition, storage, export/import, screens) |
| `mobile/lib/skylab/relevance/` | SL-005: where a ranked search ends (settings, the structured smart-search request, cursors, the bulk of a query's distances measured on a sample of the library, the engine, the stored default, labels, diagnostics; `widgets/`: weaker matches and the ways out of an empty result, the diagnostics page) |
| `mobile/ios/Runner/Core/SkylabFilesApi.swift` | SL-003: native file picker for importing (channel `skylab/files`) |
| `mobile/lib/skylab/perf/` | SL-006: the timeline's bucket query that a sync cannot starve and its pages by day, the bound on a sync's answer, the sync manager (Browse-only mode, real status, retries), performance settings and the budgets they turn into, the monitor (memory, frames, stalls, the session file), the diagnostics record and report (`widgets/`: the settings section, the diagnostics page, the timeline's notices) |
| `mobile/ios/Runner/Core/SkylabImageScheduler.swift`, `SkylabDiagnosticsApi.swift` | SL-006: the order and number of thumbnail requests; memory, storage and device for the diagnostics and budgets (channel `skylab/diagnostics`) |
| `mobile/lib/skylab/locate/` | SL-007: where an asset lies and which timeline shows it, its position from the timeline's buckets and one page of its day, the part a timeline holds to jump there and mark it, the page of a timeline for the occasion, the menu item |
| `mobile/test/skylab/` | Unit and widget tests, plus `e2e/` tests against a real test server and `perf/` (a database benchmark, off by default) |
| `mobile/integration_test/skylab/` | Simulator/device tests of the real app against the test server, and the performance probe |
| `mobile/ios/fastlane/SkylabFastfile` | Release lanes (`skylab_build`, `skylab_beta`, …) |
| `skylab/release/` | Release scripts, pinned `Gemfile`, version and release-note rules |
| `skylab/upstream/` | Compatibility baseline, hook list, upstream report and integration scripts |
| `skylab/test-env/` | Disposable Immich server with synthetic users, partners and assets, built on v4.0.1 (`rehearse.sh` runs a newer Immich on a copy of its data), an account of labelled photographs for measuring search relevance (`seed_relevance.py`, `clip-model.py`), and libraries of 10,000 to 250,000 assets for SL-006 (`big-library.py`, `big-probe.sh`) |
| `.github/workflows/skylab-*.yml` | CI, release and upstream watch (upstream's workflows are removed on `skylab/*` branches) |

## Hooks into upstream files

| File | Why |
|---|---|
| `mobile/ios/Signing.xcconfig` | One `#include?` of `Skylab.xcconfig` |
| `mobile/ios/Runner.xcodeproj/project.pbxproj` | Icon set name and share-extension display name read from `Skylab.xcconfig` |
| `mobile/ios/Runner/Info.plist` | Background task IDs derived from the bundle ID; display name; URL scheme |
| `mobile/ios/Runner/*.entitlements` | `my.immich.app` associated domains removed (they only authorise the official app) |
| `mobile/ios/WidgetExtension/{Info.plist,ImmichAPI.swift}` | Widget deep links use the fork's URL scheme |
| `mobile/ios/fastlane/Fastfile` | One `import` of `SkylabFastfile` |
| `mobile/lib/main.dart` | Deep-link handler accepts the fork's URL scheme; the performance monitor is started (SL-006) |
| `mobile/ios/Runner/AppDelegate.swift` | Two lines registering the file picker and the diagnostics channel |
| `mobile/lib/infrastructure/repositories/search_api.repository.dart` | Two optional values on the search request: a page size for scoped smart search, and an album to limit the search to |
| `mobile/lib/presentation/pages/search/paginated_search.provider.dart` | Searches run through the fork's executor; stale results dropped; errors reported; an ordered server result does not grow by scrolling (`asked`) |
| `mobile/lib/presentation/pages/search/search.page.dart` | Library chip, Advanced chip, active filters and Save, scope banner, status messages (their buttons ask for more; the end of the list does not), re-search on changes, loading a saved search, the sheet of actions on a selection with this screen's own action and at the height its actions need |
| `mobile/lib/providers/infrastructure/timeline.provider.dart` | The main timeline follows the app-wide choice of libraries |
| `mobile/lib/presentation/pages/dev/main_timeline.page.dart` | Library button in the app bar, "Showing: …" line; a line about a sync that failed, is paused or is a long first one, and a card over a timeline that does not load (SL-006) |
| `mobile/lib/providers/infrastructure/{map,memory,asset}.provider.dart`, `…/bottom_sheet/map_bottom_sheet.widget.dart` | Map, memories and places follow the choice |
| `mobile/lib/presentation/pages/{video,recently_taken,recently_added,favorite,place_detail,person,people_collection}.page.dart` | Category, place and people screens follow the choice |
| `mobile/lib/presentation/pages/album.page.dart` | Smart collections section above the albums |
| `mobile/lib/providers/auth.provider.dart` | Two lines around sign-out: the timelines the fork wraps are taken down before the database is emptied under them |
| `mobile/lib/presentation/widgets/images/thumbnail_tile.widget.dart` | Owner badge on other people's assets |
| `mobile/lib/presentation/widgets/bottom_sheet/general_bottom_sheet.widget.dart` | The sheet of actions on a selection takes actions of the screen it is on (the search screen adds "Take out of this search") |
| `mobile/lib/widgets/settings/asset_list_settings/asset_list_settings.dart` | Switch for the owner badge |
| `mobile/lib/domain/services/timeline.service.dart`, `mobile/lib/infrastructure/repositories/timeline.repository.dart` | SL-006: the service and the layout share one bucket query; the main timeline's buckets come from a query a sync cannot keep restarting; a bucket's date is parsed once; a page is read from the days it lies in (and from the server's library alone in Browse-only mode) |
| `mobile/lib/infrastructure/repositories/sync_api.repository.dart` | SL-006: what waits of a sync's answer is counted; past a limit the request ends and the next continues after the last acknowledgement; progress is reported |
| `mobile/lib/providers/background_sync.provider.dart`, `…/backup/backup.provider.dart`, `mobile/lib/domain/services/background_worker.service.dart` | SL-006: the fork's sync manager; Browse-only mode's gates for the foreground backup and the background run |
| `mobile/lib/presentation/widgets/timeline/timeline.widget.dart`, `…/fixed/segment.model.dart` | SL-006: how far ahead rows are built, and the size thumbnails are decoded at, follow the performance budget |
| `mobile/ios/Runner/Images/RemoteImagesImpl.swift` | SL-006: thumbnails of the grid go through the scheduler; a request cancelled while it waits is answered without having been sent |
| `mobile/lib/pages/common/settings.page.dart` | SL-006: the Performance section |
| `mobile/lib/utils/action_button.utils.dart`, `mobile/lib/presentation/widgets/memory/memory_bottom_info.widget.dart` | SL-007: when "View in timeline" is offered, and what it does (the viewer's menu and the memory viewer's button) |
| `mobile/lib/presentation/widgets/timeline/timeline.widget.dart`, `mobile/lib/presentation/widgets/images/thumbnail_tile.widget.dart` | SL-007: the locator a timeline's state holds (two lines), and the ring on the tile that was looked for |
| `i18n/en.json` | About 910 strings, all prefixed `skylab_` (they sort together) |

## How the features share code

```
choice of libraries ──► resolved owners ──┬──► scoped screens (timeline, map, places, people, categories)
(app-wide, search,                        │
 a saved search's own)                    └──► search executor ◄── search definition
                                                  │   │            (upstream filter + advanced conditions + order)
                                     device ◄─────┘   └─────► server pages, filtered by owner
                                     database                 and checked against the database
                                        ▲
                         smart collections store the definition and run it through the same executor
```

- **One choice of libraries** (`partner_search/library_scope.*`): pure rules turn a stored choice
  and the current partner list into the set of allowed owner IDs. Every scoped screen and every
  search starts from that set. Nothing else decides whose assets are shown.
- **One search definition** (`search/skylab_query.dart`): upstream's `SearchFilter`, the advanced
  conditions and the order. It has one strict JSON form, used by smart collections and their
  export.
- **One executor** (`search/search_executor.dart`): plans each search (server as upstream, device
  database, or server candidates checked on the device) for the search screen and for smart
  collections alike, so the two can never disagree about what a search finds.
- **One database reader** (`search/local_search.*`): every query the fork adds to the app's
  database, always with explicit owners. The scoped timelines use it too.
- **Storage** is small JSON files in the app's support directory (`library_scope.json`,
  `smart_collections.json`, `search_preferences.json` per server and account; `performance.json`
  and the monitor's `perf_session.json` per device), versioned. The fork adds no table and no
  column to upstream's database and no migration to it.
- **One sync manager** (`perf/sync_manager.dart`) stands where upstream's did: it is upstream's
  with the device's library gated by Browse-only mode, a record of what the sync with the
  server did, and retries.

## Branches and tags

| Ref | Purpose |
|---|---|
| `skylab/main` | Integration branch and the repository's default branch. CI runs on every relevant push. |
| `skylab/release` | Optional: pushing app changes here starts a TestFlight release on GitHub. |
| `skylab/feature/SL-nnn-…` | Feature work, merged into `skylab/main`. |
| `skylab/upstream/vX.Y.Z` | Integration of an upstream release, merged through a pull request. |
| `skylab-vX.Y.Z-NNN` | A released TestFlight build (`NNN` counts the fork's releases of upstream `X.Y.Z`). |
| `main`, `dev`, `my-mods`, `feature/*` | Older branches that existed in the fork before this project. Untouched. |
| `vX.Y.Z` | Upstream release tags, copied as needed. |

## Toolchain

Pinned by upstream through [mise](https://mise.jdx.dev) (`mise.toml`, `mobile/mise.toml`) and used
unchanged: Flutter 3.47.2, Ruby 3.4.12, Rust 1.98/1.99, Node 24, Java 21. The fork adds a pinned
`skylab/release/Gemfile.lock` (fastlane 2.242.0, CocoaPods 1.16.2). Upstream builds iOS with
Xcode 27.1; CI does the same on GitHub's `xcode-27` image. DCM (Dart Code Metrics) is licensed to
the upstream repository only and is not used by the fork.
