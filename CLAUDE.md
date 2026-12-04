# SkyLab Photos – working notes for Claude Code

This repository is a fork of [immich-app/immich](https://github.com/immich-app/immich). The fork's
only product is **SkyLab Photos**: the Immich iOS app (Flutter) with its own identity and a few
custom features, distributed through internal TestFlight and used against an **unmodified** Immich
server. Read `docs/skylab/project-status.md` first: it says what is done and what is waiting.

## Hard rules

- **Never touch the production Immich server**: no upgrades, no settings, no database, no test
  data. Tests use the disposable server in `skylab/test-env` only (loopback address).
- **The repository is public.** Never commit secrets, signing material, real server URLs, real
  account names or personal data. Bundle and team IDs are fine.
- **Do not weaken security to get past an obstacle.** A credential that cannot do something was
  probably limited on purpose: report it instead of working around it.
- Keep the app compatible with the server version in `skylab/upstream/baseline.env`. Do not raise
  it unless asked.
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
flutter test                            # ~1,720 tests, 1 minute
flutter test test/skylab                # the fork's own tests only
```

After adding a translation key to `i18n/en.json` (prefix `skylab_`): `mise run //mobile:codegen:translation`.

Against the real test server (see `docs/skylab/partner-search.md`):

```sh
cd skylab/test-env && ./up.sh           # Colima profile immich-test; python3 seed.py on a fresh server
SKYLAB_E2E_MANIFEST=$PWD/.state/manifest.json flutter test test/skylab/e2e   # from mobile/
python3 e2e-defines.py > .state/e2e-defines.json                             # for the simulator tests
flutter test integration_test/skylab/regression_ui_test.dart -d <simulator> \
  --dart-define-from-file=../skylab/test-env/.state/e2e-defines.json         # from mobile/; also partner_search_ui_test.dart
./down.sh --vm                          # frees 5 GB RAM when done
```

Run both simulator tests before a release: `regression_ui_test.dart` covers the screens the fork
did not change (timeline, viewer, albums, sharing, backup screens, sign-out).

Builds: `flutter build ios --simulator --debug`, `flutter build ios --release --no-codesign`.
Release: `skylab/release/release.sh` (`--check` first). See `docs/skylab/release-process.md`.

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
| `docs/skylab/signing.md` | Identifiers, capabilities, signing, one-time Apple setup |
| `docs/skylab/release-process.md` | Versioning, release from the Mac and on GitHub, CI |
| `docs/skylab/upstream-maintenance.md` | Baseline rule, upstream watch, merging upstream |
