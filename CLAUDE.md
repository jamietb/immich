# SkyLab Photos – working notes for Claude Code

This repository is a fork of [immich-app/immich](https://github.com/immich-app/immich). The fork's
only product is **SkyLab Photos**: the Immich iOS app (Flutter) with its own identity and a few
custom features (SL-001 to SL-007: choice of libraries for the whole app, advanced search filters,
smart collections, search relevance, performance with large libraries (Browse-only mode,
performance settings, diagnostics), and "View in timeline" that finds the asset itself),
distributed through internal TestFlight and used against an **unmodified**
Immich server. Read `docs/skylab/project-status.md` first: it says what is done and what is waiting.

## Hard rules

- **Never touch the production Immich server**: no upgrades, no settings, no database, no test
  data. Tests use the disposable server in `skylab/test-env` only (loopback address).
- **The repository is public.** Never commit secrets, signing material, real server URLs, real
  account names or personal data. Bundle and team IDs are fine.
- **Do not weaken security to get past an obstacle.** A credential that cannot do something was
  probably limited on purpose: report it instead of working around it.
- Keep the app compatible with the server version in `skylab/upstream/baseline.env`. Do not raise
  it unless asked. Before the real server moves to a newer release, rehearse it
  (`skylab/test-env/rehearse.sh`, see `docs/skylab/upstream-maintenance.md`): Immich v4.0.0 made
  every server-side search of a v3.4.2 app fail, and an upgrade cannot be undone.
- Do not submit anything to the public App Store. TestFlight internal testing only.
- Flutter only. No SwiftUI rewrite.

## Where things are

- Fork code: `mobile/lib/skylab/`, tests in `mobile/test/skylab/` and
  `mobile/integration_test/skylab/`. Tooling in `skylab/`. Docs in `docs/skylab/`.
- Edits to upstream files are hooks marked `SKYLAB` and listed in `skylab/upstream/hooks.txt`.
  Keep them minimal; `git grep -n SKYLAB` finds them.
- Identity (bundle IDs, App Group, name, URL scheme, icon): `mobile/ios/Skylab.xcconfig`.
- Everything else in the tree (server, web, Android, ML, upstream docs) is upstream's. Leave it.

## Setup and everyday commands

Tools are pinned with mise (`brew install mise`, then trust the configs once).

```sh
mise trust mise.toml mobile/mise.toml native/mise.toml
cd mobile && mise install node pnpm java ruby rust "aqua:flutter/flutter" "npm:@openapitools/openapi-generator-cli"
mise exec -- pnpm --filter immich-monorepo install --frozen-lockfile   # from the repo root
mise run //mobile:install      # pub get, generated API client, pods
mise run //mobile:codegen      # build_runner, drift, pigeon, native bindings, translations
```

Checks before every commit (all run from `mobile/` with `mise exec --`):

```sh
dart analyze --fatal-infos
mise run format                         # dart format check
flutter test                            # ~3,800 tests, 2 minutes
flutter test test/skylab                # the fork's own tests only (~2,000)
```

After adding a translation key to `i18n/en.json` (prefix `skylab_`): `mise run //mobile:codegen:translation`.

Against the real test server (see `docs/skylab/partner-search.md`):

```sh
cd skylab/test-env && ./up.sh           # Colima profile immich-test
python3 seed.py && python3 seed_extras.py && python3 seed_saved.py   # on a fresh server only, in this order
python3 -I -u seed_relevance.py         # labelled photographs for SL-005 (downloads 137 MB once), after the three
.venv/bin/python -I -u seed_realworld.py   # 12,000 everyday photographs in four accounts (downloads 1.5 GB once, 15 minutes)
python3 -I judge_realworld.py           # the answers of the test searches; again after a change of model
python3 seed_extras.py                  # on a new day: moves the dates that are relative to today (uploads nothing again)
python3 expectations.py                 # what each filter must find; again on a new day and after regression_ui_test
SKYLAB_E2E_MANIFEST=$PWD/.state/manifest.json flutter test test/skylab/e2e   # from mobile/
python3 e2e-defines.py > .state/e2e-defines.json                             # for the simulator tests
flutter test integration_test/skylab/features_ui_test.dart -d <simulator> \
  --dart-define-from-file=../skylab/test-env/.state/e2e-defines.json         # from mobile/
./ui-tests.sh                           # all simulator tests, one at a time (./ui-tests.sh signout: one)
SKYLAB_E2E_REALWORLD=$PWD/.state/realworld-judged.json flutter test test/skylab/e2e/relevance_quality_test.dart   # from mobile/: precision, recall, empty results, beside release 4.0.1-002
python3 big-library.py up 150k          # a library of 150,000 assets in five accounts (10k to 250k; 20 seconds; `down 150k` after)
python3 count-proxy.py & python3 big-control.py &                             # counts requests; changes the library for the probe
./big-probe.sh 150k <simulator id>      # first sync, starts, scrolling, jumps, changes (add "soak" for long use); see docs/skylab/large-library.md
./big-locate.sh 150k <simulator id>     # SL-007 with that library: "View in timeline" from newest to oldest, and a partner outside the timeline
SKYLAB_BENCH=1 flutter test test/skylab/locate/locate_large_library_test.dart   # from mobile/: the same on 410,000 records in the app's database (160,000 in every ordinary run)
python3 big-index.py up                 # the search index of a 107,000-asset library; `down` before anything else is tested
python3 delay-proxy.py --delay-ms 60    # the server at a distance (127.0.0.1:2291); SKYLAB_E2E_VIA=http://127.0.0.1:2291
python3 clip-model.py 'ViT-B-16-SigLIP2__webli'   # relevance with another model (45 minutes); then once without argument
./down.sh --vm                          # frees 5 GB RAM when done
```

A newer server on a copy of the test data (the app must pass against it and against the
baseline before the real server is upgraded; the test server itself is built on v4.0.1):

```sh
./down.sh && ./rehearse.sh up vX.Y.Z    # then the e2e tests and ./ui-tests.sh as above
./rehearse-signed-in.sh vX.Y.Z          # the server is upgraded under a signed-in app
./rehearse.sh down                      # `drop` also deletes the copy
```

Run all eight simulator tests before a release, one at a time: `features_ui_test.dart` (SL-002 to
SL-004, 330 filter results compared with the server by asset ID), `saved_search_ui_test.dart`
(saved searches with albums and an order: 50 ordered results, then the whole way through the UI,
with the album changing on the server), `relevance_ui_test.dart` (SL-005 on the labelled
photographs: "a motorbike", videos only, strict, longest first is the three motorbike videos,
through the filter sheet, the diagnostics, a number of best matches, a strictness of one's
own, saved, with a result taken out, and by picture), `performance_ui_test.dart` (SL-006: the
Performance settings, Browse-only mode, the diagnostics and what they copy, a paused sync, and
a server taken away for 22 seconds; start `count-proxy.py` first, or that last part is left
out), `locate_ui_test.dart` (SL-007: "View in timeline" from the main timeline, an album, an
album with a stranger's asset, a partner's library, a contextual and an advanced search, a
smart collection and similar photos; also on the tablet: `SKYLAB_SIMULATOR="SkyLab Photos iPad"
./ui-tests.sh locate`), `signout_ui_test.dart` (a choice of libraries across
sign-out and sign-in), `partner_search_ui_test.dart` (SL-001) and
`regression_ui_test.dart` (the screens the fork did not change: timeline, viewer, albums, sharing,
backup screens, sign-out; run it three times, its sign-out step is where races show). Speed against the released version:
`docs/skylab/performance.md`.

Builds: `flutter build ios --simulator --debug`, `flutter build ios --release --no-codesign`.
Release: `skylab/release/release.sh` (`--check` first; `--notes skylab/release/notes/<tag>.txt` for
hand-written TestFlight notes). See `docs/skylab/release-process.md`.

## Rules of the fork's own code

- **Every database query names the allowed owners.** The app's database also holds assets of
  former partners and of strangers from shared albums. Queries go through
  `mobile/lib/skylab/search/local_search.*` with the owners that
  `resolveLibraryScope` returned; an empty owner list returns nothing. Never widen a choice of
  libraries when a partner is gone, and never show a filter as applied when it was not.
- **The app's database is not the server's word.** It is emptied at sign-out and empty before the
  first sync. A partner list read from it (`LibraryDirectory.confirmed == false`) decides what is
  shown, never what is stored: only a list the server itself gave may remove a library from a
  stored choice. With all libraries shown, nothing the fork puts on the timeline may watch the
  partner list (`skylabAppRestricted`): it changes exactly while sign-out empties the database.
- **Relevance before order.** A ranked search (smart text, or by picture) with a relevance
  setting is cut where its results stop fitting the search, at its number of best matches, or
  at its candidate limit, before any order is applied (`mobile/lib/skylab/relevance/`). An
  order never adds a result, and nothing is broadened or looked at further unless the person
  asks. Whether a distance is small is judged against the bulk of the same query, never
  against a fixed number (the models differ), and no distance, score, rank or position on the
  strictness scale is ever shown as a percentage. `relevance == null` is a search saved before
  SL-005: it keeps the old path until it is edited, and nothing gives it a setting by itself.
- **The library is measured on a sample of itself, never on the server's ranking.** A server
  with 128,000 assets or more shows a search only the part of the library nearest to it, and
  release 4.0.1-002, which measured "the bulk of the library" on that ranking, returned
  nothing for most searches. The engine asks the server to rank an even sample of asset IDs
  from the app's own database (`or: [{id: {eq}}]`), reads the *far* side of it (what fits a
  search is on the near side and must not move the yardstick), and falls back to a number of
  best matches, saying why, when it has nothing to go by. Change a score, the sample or the
  set-aside rule only with `test/skylab/e2e/relevance_quality_test.dart` on both models and
  on both indexes (`big-index.py`), and put the numbers in `docs/skylab/search-relevance.md`.
- **An empty result is never filled.** What did not qualify is shown apart (weaker matches),
  in the server's order, and becomes a result only when the person changes the setting. An
  empty result says which of its reasons it is (`ScopedSearchStatus.emptyReason`).
- **Diagnostics hold numbers, not the library.** `search_diagnostics.dart` never writes a
  server address, an account, an album or person name or an asset ID, and the search text
  only when asked. Keep it that way when a field is added.
- **One search path.** The search screen and smart collections both run through
  `SkylabSearchExecutor`. A new filter goes into `AdvancedCriteria` (strict JSON: unknown keys are
  refused, so old builds never run a saved search with a condition missing), the SQL builder, the
  sheet, the labels, the capability matrix in `docs/skylab/advanced-search.md`,
  `skylab/test-env/expectations.py` and the stored example in
  `mobile/test/skylab/collections/golden_fixture.dart` (a test fails until it is there). A saved
  search stores the search definition itself: there is no separate list of what can be saved.
  Whatever rebuilds a search from its parts copies it (`copyWith`), so that a part added later
  is not dropped (the save dialog once dropped the relevance setting that way).
- **Stored names never change meaning.** `SearchSort` values, `RelevancePreset` names, the
  positions of the strictness scale (4 Broad, 7 Balanced, 10 Strict, 13 Very strict), the
  candidate limits, filter keys and the JSON files are read by every later build. Add names;
  never rename or reuse one. What a named strictness *does* may be measured better by a later
  release; what it is called and where it stands may not move. The fixtures under
  `mobile/test/skylab/collections/fixtures/` are files as releases 002, 4.0.1-002 and
  4.0.1-003 wrote them and must keep loading unchanged.
- **An album and a choice of libraries are two restrictions.** With chosen libraries a search
  returns what is in the album and belongs to them. With all libraries it returns everything in
  the album (the album gives access), and those other members' assets appear with the album
  only. An album that is gone is reported and never replaced by a wider search.
- **An order is total and says what it covers.** Missing values last in both directions, then
  newest first, then ID. A device search orders everything that matches.
- **An ordered result is never shown piece by piece.** Server results in an order of their own
  are fetched as a whole before anything is shown (to the end; for a smart search, which has
  none, its 1,500 best matches) and ordered once. The end of the list fetches nothing for them:
  a page sorted in later moves what is already on screen (the fault of release 003). More
  comes only when the user asks (*Include more matches*, *Keep searching*, *Retry*).
- **Smart-search cursors are read, not trusted.** A cursor of Immich v4.0.1 is the distance of
  the last result of a page. Only a cursor of exactly that form is read as a distance
  (`smart_cursor.dart`); anything else makes a strictness a number of best matches, and the
  screen says so. Paging always uses the server's own cursor unchanged. A cursor the app makes
  itself is used for two things only (naming the first results beyond a threshold, and asking
  how full the server's ranking is), and a server that refuses it loses neither results nor
  the cut: the page that holds the end is then read again in halves.
- **The app's API client is one Immich release's.** It is generated from the API of the
  upstream release the app is built from (v4.0.1) and fails on a whole answer when one required
  field is missing: that is how a v4 server broke every server-side search of the v3.4.2-based
  app. `test/skylab/e2e/server_answers_test.dart` asks a real server for every kind of answer
  the app reads; run it against a newer server before the real one moves. On Immich v4 the
  pages of a smart search are not cut from one ranking (a result can come twice or not at
  all, and two requests for the same ranking do not always see the same assets): the app
  drops repeats and must never assume the pages add up, or that an asset one request named is
  in the page another request returned. Every page boundary loses a few results that belong
  before it: the relevance engine's pages start at a hundred and the best match is asked for
  apart. Do not make the pages smaller.
- **No table or column in upstream's database.** The fork stores its own data in three versioned
  JSON files (`library_scope.json`, `smart_collections.json`, `search_preferences.json`) per
  server and account, and one per device (`performance.json`).
- **Nothing a screen waits for is a drift `watch()` on tables a sync writes.** drift abandons
  and restarts a watched query at every commit; during a sync (or while the device's library
  is read) a query slower than the gap between commits never finishes and its screen stays
  empty. The main timeline's buckets come from `steady_watch.dart` (one run at a time, to the
  end, with a rest between runs). A stream shared by several listeners (`shareLatest`) hands
  nothing over inside a listener's call to `listen`: that re-entered a timeline that was
  building and never returned.
- **A page of the main timeline is read from the days it lies in** (`timeline_window.dart`),
  not as an OFFSET into everything: with partners in the timeline upstream's statement sorts
  the whole library per page. The statement is a copy of upstream's `mergedAsset` with a
  window; `timeline_window_test.dart` compares every page with upstream's. When upstream
  changes `merged_asset.drift` that test fails until the copy follows.
- **What comes from the server faster than it is worked through is bounded.** iOS cannot slow
  a response down. The sync counts what waits and ends the request past 24 MB
  (`sync_watch.dart`); the next request continues after the last acknowledgement. Never
  acknowledge before the batch is committed, and never "catch up" by skipping.
- **Thumbnails of the grid go through the scheduler** (`ios/Runner/Core/SkylabImageScheduler.swift`):
  from the disk cache without a request, else sixteen at a time, newest burst first and each
  from its middle. Anything opened by a person (viewer, preview, original) starts at once.
  The number is fixed on purpose: two ways of having it follow the server were measured and
  both misjudged a thin line (see `docs/skylab/large-library.md`, "A slower line").
- **One index of the fork's own** (`skylab_idx_remote_asset_timeline`, `timeline_index.dart`),
  made if missing after the database is open, never through upstream's migrations. No table,
  no column, and no second index without a measurement that pays for it.
- **Browse-only mode is a setting of its own and writes nothing of upstream's.** Everything
  that looks at the device's photo library ends at its gate (`SkylabSyncManager`, the start of
  a foreground backup, the background worker); the backup settings stay as they are, so that
  turning it off brings everything back. It is never turned on by the app.
- **A performance setting changes a number that is in force** (`PerformanceBudget`, applied by
  `PerfMonitor`): no switch without an effect, and what is in force is on the diagnostics page.
- **Performance diagnostics hold names of the code and numbers.** `PerfLog` refuses anything
  that is not a fixed lower-case name; an error is the name of its logger and the type of the
  error, never its text. Nothing is sent anywhere; a person copies or shares it.
- **A sync says what happened.** Upstream reports a failed sync as complete and retries at the
  next start. `SkylabSyncManager` keeps `SyncHealth` (running, in sync since, failed how often,
  next attempt), retries with pauses of 15 s to 5 min while the app is in front, and is what
  the timeline's line and the diagnostics show. Stale data is never called in sync.
- **View in timeline finds an asset by its ID, in the timeline's own pages** (`mobile/lib/skylab/locate/`).
  Its position is the sum of the days before it, which the timeline knows, plus its place in
  its day, read as the timeline reads it: one page for an ordinary day, halving by time for a
  day of thousands. Never by date alone (a burst shares an instant; within a month the order
  is by local day first), never by a hero tag (it differs between a search result and the
  timeline), never by reading or scrolling what lies before. An asset without a place
  (archive, locked folder, bin, hidden, not synchronised) is explained and nothing is changed
  to give it one.
- **A timeline for the occasion is somebody's library, named, and gone with its page.** An asset
  outside the libraries the app shows is shown in its owner's library alone
  (`skylabLocateTimeline`). The stored choice of libraries is never written and nothing is
  sent to the server. A partner is one only while the list of partners says so, and without a
  list nothing of anybody else is shown. Of an asset whose owner shares no library (seen
  through a shared album) nothing is even looked up.
- **A page that stands at an asset does not change the height of its timeline.** At the end of
  a timeline a change of height moves the scroll position during layout, and upstream's
  scrubber answers a scroll that starts there by writing state (an assertion in a debug
  build). What the page has to say later lies over the timeline (`locate_timeline.page.dart`).
- **The viewer is closed before a timeline is opened above it**, and is gone before the page is
  pushed: a route pushed above a page that is leaving belongs to it and leaves with it, and
  two viewers on top of each other share one "current asset".
- **Do not claim what Immich cannot do.** Unsupported filters are disabled rows with the reason.

## Things that will bite

- **Signed builds need an unlocked screen.** Xcode's account sits in a keychain that macOS locks
  with the screen. `xcodebuild -allowProvisioningUpdates` started while it is locked fails with
  "No Accounts" **and removes the account from Xcode's list** (the owner then has to sign in to
  Xcode again). `release.sh` refuses to start with a locked screen and the lanes wait for an
  unlock before archive and export. Never call `xcodebuild` with provisioning yourself while the
  screen is locked, and run signing commands outside any command sandbox.
- `xcodebuild` hangs downloading Swift packages while it waits for a Keychain prompt about
  github.com. Pass `-packageAuthorizationProvider netrc` (the release lanes do). Details in
  `docs/skylab/signing.md`.
- mise or CocoaPods newer than upstream's pins rewrite `mise.lock`, `mobile/mise.lock` and
  `mobile/ios/Podfile.lock`. Do not commit that drift; `git checkout --` those files. Use
  `BUNDLE_GEMFILE=skylab/release/Gemfile` for fastlane and pods.
- `dart fix --apply` without `--code=` also edits `pubspec.yaml`. Always pass `--code=`.
- Riverpod: widget tests must put all overrides in **one** `ProviderScope` (see
  `test/skylab/partner_search/library_scope_widgets_test.dart`).
- Simulator tests: the app's photo-library sync raises a full-screen iOS prompt that no test can
  answer and `simctl privacy grant` does not suppress (granting while the app runs kills it). The
  integration test stubs the gallery permission and local photo sync instead; copy that pattern.
  The simulated keyboard's "search" key reaches a text field only once per run: call the field's
  `onSubmitted` directly. Tap with `tapWhenReady` (`integration_test/skylab/skylab_app.dart`): a
  plain `tester.tap` right after a scroll or a route change lands on the wrong widget.
- A timeline whose list is replaced (another choice of libraries) must be wrapped in `AppScoped`
  (`mobile/lib/skylab/library/widgets/app_scoped.dart`), or rows of the old list ask the new one
  for positions it does not have (`RangeError` in `TimelineService`).
- A provider used by an upstream widget must not need a signed-in session to be read: upstream's
  widget tests build those widgets without one (see `OwnerBadge`, `skylabOwnLibraryShownProvider`).
- Simulator tests start the app through `loadApp` (`integration_test/skylab/skylab_app.dart`),
  which sets up the background isolates as `main()` does (`workerManagerPatch.init(dynamicSpawning:
  true, …)`). Without that the isolates are reused, upstream's `Store` in them goes stale, and
  every sync after the first fails with "unsupported URL". A test that changes something on the
  server calls `backgroundSyncProvider.syncRemote()` and waits for the database, not for a fixed
  time. Start the app once per test file. `xcrun simctl uninstall <simulator>
  app.futo.immich.debug` gives a run a clean state after one that died half-way.
- Upstream tags a thumbnail's hero animation with the index of the active tab. An asset that is
  on screen in two tabs (top of the timeline and search results) gets the same tag twice, and a
  debug build asserts on the next page push ("multiple heroes that share the same tag"). Release
  builds do not. `saved_search_ui_test.dart` takes exactly that assertion away where it can occur,
  and `locate_ui_test.dart` for its whole run (every page it opens from the Search tab can meet it).
- Upstream's `mobile/lib/main.dart` has CRLF line endings. Keep them (an editor or a script that
  rewrites the file with LF turns a three-line hook into a 650-line diff against upstream).
- `mobile/.dart_tool/flutter_build` gains about 130 MB for every new set of `--dart-define`
  values, so simulator test runs fill it. On 9 December 2026 it held 9 GB and the disk was full
  (tests then hang or fail with "No space left on device"). Delete the folder when space is
  short; it is rebuilt. Scripts kept in a scratch folder do not survive a few days: the commands
  in this file are the source.
- The simulator's debug build is `app.futo.immich.debug` when a test starts it (and it is
  removed again when the test ends); `flutter build ios --simulator --debug` builds
  `Immich-Debug.app` with the ID `uk.co.skylabcards.immichdev.debug`. `flutter test
  integration_test/…` waits for the flutter tool's lock: never run two at once, or one next to
  `flutter test`.
- A test binding does not deliver the engine's frame timings and holds the first frame back:
  what depends on them (`FrameCounts.timed`, the `app.first_frame` mark) shows only in the real
  app. The real app's first start on a simulator stops at the system's notification prompt.
- In a simulator test: `await router.push(…)` never returns (the future completes when the
  route is left: do not await it); a `ListView` builds what is on screen only (wait for
  something at its top, read the rest from what is copied); a toast of a page that is left
  while it shows throws (the fork's pages use the app's `ScaffoldMessenger`).
- `fake_async` does not fake `Stopwatch`: code that measures time in a test takes its clock as
  an argument (`steadyStream(elapsed:)`).
- Translation strings: a placeholder named `count`, `limit` or `total` becomes an `int`
  argument; placeholders inside a plural form are not generated. Name others differently and
  keep plurals to the count alone.
- A provider `select` that returns a bool does not build a widget again when one true follows
  another: the tile that was marked in one timeline stayed unmarked in the next. Select the
  thing itself (`locate_highlight.dart`).
- In a widget test a `TimelineService` made in `setUp` never hears of its own buckets: make it
  when the screen first asks (inside the test's clock). A future that needs frames to complete
  (a timeline moves between frames) is never awaited without pumping: the test then hangs
  without even its timeout. `perl -e 'alarm 300; exec @ARGV' -- flutter test …` ends such a run.
- New Swift files go into `mobile/ios/Runner/Core/` (a folder Xcode reads as it is). `Images/`
  and others list their files in the project file: a file added there is not compiled.
- Disk: every booted simulator takes about 3 GB, every checkout that is built about 4 GB
  (`build/`, `.dart_tool/`, Xcode's DerivedData `Runner-*`), and a build per set of
  `--dart-define` values 130 MB. Two checkouts side by side (the fork and upstream, for a
  comparison) filled the disk twice on 26 December 2026. The probe reads its settings from a
  file at run time so that one build serves every library size.
- A full disk takes the test server down with it: the VM's disk file grows with every
  `big-library.py up` (14 GB after a dozen libraries) and does not shrink, and on 27 December
  2026 the host ran out during a test run. The containers then answer "input/output error".
  `colima stop -p immich-test --force` (that profile only), `./up.sh`, `python3 verify.py`;
  the data was intact. Remove a second checkout (`git worktree remove`) and its DerivedData
  as soon as its measurements are done.
- The assets of `big-library.py` borrow the files of real uploads. Never delete one through
  the API (the server would delete the borrowed file); `remove` and `down` delete rows only.
- Docker: the active context on the build Mac belongs to another project. The test-env scripts
  always pass `--context colima-immich-test`; never export `DOCKER_CONTEXT`.
- The Immich version here is newer than most reference material. Read the source and
  `open-api/immich-openapi-specs.json` rather than relying on memory of the API.

## Working style

- Build and test; do not stop at a plan. Commit small, meaningful changes and push to
  `skylab/main` (CI validates). Use conventional commit subjects (`feat(mobile): …`,
  `chore(skylab): …`).
- New feature: follow "Adding a feature" in `docs/skylab/features.md`.
- New upstream release: follow `docs/skylab/upstream-maintenance.md`.
- Keep `docs/skylab/project-status.md` current at the end of each session.

## Documents

| File | Contents |
|---|---|
| `docs/skylab/project-status.md` | Current state, decisions, open items |
| `docs/skylab/architecture.md` | Layout, hooks into upstream, branches |
| `docs/skylab/features.md` | Feature register and how to add one |
| `docs/skylab/partner-search.md` | SL-001: behaviour, API findings, limitations, tests |
| `docs/skylab/library-scope.md` | SL-002: choice of libraries for the whole app, the three levels, screens, storage |
| `docs/skylab/smart-collections.md` | SL-003: saved searches, storage, export format |
| `docs/skylab/advanced-search.md` | SL-004: filters, how a search is carried out, capability matrix |
| `docs/skylab/search-relevance.md` | SL-005: the faults and their causes, how relevance is decided (a sample of the library), settings, diagnostics, measurements on everyday photographs, limits |
| `docs/skylab/large-library.md` | SL-006: what made large libraries slow, what was changed, Browse-only mode, performance settings, diagnostics, how a large library is tested, measurements, acceptance on the device |
| `docs/skylab/view-in-timeline.md` | SL-007: what upstream had, which timeline shows an asset, what has no place, how the asset is found, the way back, measurements, tests, limits |
| `docs/skylab/performance.md` | How speed is checked, results per release |
| `docs/skylab/signing.md` | Identifiers, capabilities, signing, one-time Apple setup |
| `docs/skylab/release-process.md` | Versioning, release from the Mac and on GitHub, CI |
| `docs/skylab/upstream-maintenance.md` | Baseline rule, upstream watch, merging upstream |
