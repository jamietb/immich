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
| `mobile/lib/skylab/partner_search/` | SL-001: scope model, persistence, providers, scanning search, widgets |
| `mobile/test/skylab/` | Unit and widget tests, plus `e2e/` tests against a real test server |
| `mobile/integration_test/skylab/` | Simulator/device test of the real app against the test server |
| `mobile/ios/fastlane/SkylabFastfile` | Release lanes (`skylab_build`, `skylab_beta`, …) |
| `skylab/release/` | Release scripts, pinned `Gemfile`, version and release-note rules |
| `skylab/upstream/` | Compatibility baseline, hook list, upstream report and integration scripts |
| `skylab/test-env/` | Disposable Immich v3.4.2 server with synthetic users, partners and assets |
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
| `mobile/lib/main.dart` | Deep-link handler accepts the fork's URL scheme |
| `mobile/lib/infrastructure/repositories/search_api.repository.dart` | Optional page size for scoped smart search |
| `mobile/lib/presentation/pages/search/paginated_search.provider.dart` | Searches run through the scoped search; stale results dropped; errors reported |
| `mobile/lib/presentation/pages/search/search.page.dart` | Library chip, scope banner, status messages, re-search on scope change |
| `i18n/en.json` | 22 strings, all prefixed `skylab_` (they sort together) |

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
