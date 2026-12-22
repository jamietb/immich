# SkyLab Photos – working notes for Claude Code

This repository is a fork of [immich-app/immich](https://github.com/immich-app/immich). The fork's
only product is **SkyLab Photos**: the Immich iOS app (Flutter) with its own identity and a few
custom features (SL-001 to SL-004: choice of libraries for the whole app, advanced search filters,
smart collections), distributed through internal TestFlight and used against an **unmodified**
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
flutter test                            # ~3,450 tests, 2 minutes
flutter test test/skylab                # the fork's own tests only (~1,670)
```

After adding a translation key to `i18n/en.json` (prefix `skylab_`): `mise run //mobile:codegen:translation`.

Against the real test server (see `docs/skylab/partner-search.md`):

```sh
cd skylab/test-env && ./up.sh           # Colima profile immich-test
python3 seed.py && python3 seed_extras.py && python3 seed_saved.py   # on a fresh server only, in this order
python3 expectations.py                 # what each filter must find; again on a new day and after regression_ui_test
SKYLAB_E2E_MANIFEST=$PWD/.state/manifest.json flutter test test/skylab/e2e   # from mobile/
python3 e2e-defines.py > .state/e2e-defines.json                             # for the simulator tests
flutter test integration_test/skylab/features_ui_test.dart -d <simulator> \
  --dart-define-from-file=../skylab/test-env/.state/e2e-defines.json         # from mobile/
./ui-tests.sh                           # all simulator tests, one at a time (./ui-tests.sh signout: one)
./down.sh --vm                          # frees 5 GB RAM when done
```

A newer server on a copy of the test data (the app must pass against it and against the
baseline before the real server is upgraded). Until the test server itself has been rebuilt on
v4.0.1 (`.env` and `common.py` still name v3.4.2), this copy is the v4.0.1 server the tests run
against:

```sh
./down.sh && ./rehearse.sh up v4.0.1    # then the e2e tests and ./ui-tests.sh as above
./rehearse-signed-in.sh v4.0.1          # the server is upgraded under a signed-in app
./rehearse.sh down                      # `drop` also deletes the copy
```

Run all five simulator tests before a release, one at a time: `features_ui_test.dart` (SL-002 to
SL-004, 330 filter results compared with the server by asset ID), `saved_search_ui_test.dart`
(saved searches with albums and an order: 50 ordered results, then the whole way through the UI,
with the album changing on the server), `signout_ui_test.dart` (a choice of libraries across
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
- **One search path.** The search screen and smart collections both run through
  `SkylabSearchExecutor`. A new filter goes into `AdvancedCriteria` (strict JSON: unknown keys are
  refused, so old builds never run a saved search with a condition missing), the SQL builder, the
  sheet, the labels, the capability matrix in `docs/skylab/advanced-search.md`,
  `skylab/test-env/expectations.py` and the stored example in
  `mobile/test/skylab/collections/golden_fixture.dart` (a test fails until it is there). A saved
  search stores the search definition itself: there is no separate list of what can be saved.
- **Stored names never change meaning.** `SearchSort` values, filter keys and the two JSON files
  are read by every later build. Add names; never rename or reuse one. The fixtures under
  `mobile/test/skylab/collections/fixtures/` are files as release 002 wrote them and must keep
  loading unchanged.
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
- **The app's API client is one Immich release's.** It is generated from the API of the
  upstream release the app is built from (v4.0.1) and fails on a whole answer when one required
  field is missing: that is how a v4 server broke every server-side search of the v3.4.2-based
  app. `test/skylab/e2e/server_answers_test.dart` asks a real server for every kind of answer
  the app reads; run it against a newer server before the real one moves. On Immich v4 the
  pages of a smart search are not cut from one ranking (a result can come twice or not at
  all): the app drops repeats and must never assume the pages add up.
- **No change to upstream's database schema.** The fork stores its own data in two versioned JSON
  files (`library_scope.json`, `smart_collections.json`) per server and account.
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
  builds do not. `saved_search_ui_test.dart` takes exactly that assertion away where it can occur.
- Upstream's `mobile/lib/main.dart` has CRLF line endings. Keep them (an editor or a script that
  rewrites the file with LF turns a three-line hook into a 650-line diff against upstream).
- `mobile/.dart_tool/flutter_build` gains about 130 MB for every new set of `--dart-define`
  values, so simulator test runs fill it. On 9 December 2026 it held 9 GB and the disk was full
  (tests then hang or fail with "No space left on device"). Delete the folder when space is
  short; it is rebuilt. Scripts kept in a scratch folder do not survive a few days: the commands
  in this file are the source.
- The simulator's debug build is `app.futo.immich.debug`. `flutter test integration_test/…` waits
  for the flutter tool's lock: never run two at once, or one next to `flutter test`.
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
| `docs/skylab/performance.md` | How speed is checked, results per release |
| `docs/skylab/signing.md` | Identifiers, capabilities, signing, one-time Apple setup |
| `docs/skylab/release-process.md` | Versioning, release from the Mac and on GitHub, CI |
| `docs/skylab/upstream-maintenance.md` | Baseline rule, upstream watch, merging upstream |
