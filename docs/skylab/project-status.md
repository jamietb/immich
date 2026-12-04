# SkyLab Photos – project status

Last updated: 4 December 2026.

## Summary

The fork exists, builds, has its own identity and has its first feature (SL-001), tested against a
real Immich v3.4.2 server. **It is on TestFlight**: version 3.4.2, build 30402001, tag
`skylab-v3.4.2-001`, available to the internal testers since 4 December 2026. Releases from GitHub
still need one credential from the account owner (see "Waiting for the account owner").

| Item | State |
|---|---|
| Fork | https://github.com/jamietb/immich (public, fork of immich-app/immich), default branch `skylab/main` |
| Upstream base | tag `v3.4.2`, commit `b6b4b80df113656bfa4872cab31c7319e89438a9` |
| App identity | Done: `uk.co.skylabcards.immich`, "SkyLab Photos", own icon, App Group, URL scheme |
| SL-001 partner library search | Done and tested |
| Baseline of the unmodified app | Analysis clean, format clean, 1,636 tests passed (1 skipped by upstream), simulator build succeeded |
| With the fork's changes | Analysis clean, format clean, 1,720 tests passed (84 new), simulator build succeeded, unsigned Release build succeeded (`uk.co.skylabcards.immich`, both extensions) |
| Real-server tests (v3.4.2 test server) | 30 passed |
| Simulator tests of the real app | 3 passed: search by scope (2) and a regression pass over timeline, viewer, albums, sharing, backup screens and sign-out (1) |
| CI (`SkyLab CI`) | Both jobs pass on GitHub: Linux (analysis, format, tests) and macOS (unsigned Release build, 31 minutes) |
| Apple identifiers, profiles | Registered on 4 December 2026 by Xcode: three App IDs, the App Group, Xcode-managed profiles |
| Signed release build | Built on 4 December 2026: `SkyLabPhotos.ipa`, 3.4.2 build 30402001, signature and entitlements checked |
| App Store Connect app | "SkyLab Photos", `uk.co.skylabcards.immich`, created by the account owner on 4 December 2026 |
| TestFlight | 3.4.2 (30402001): validated, uploaded, processed (VALID), in internal testing. Marked internal-only (external state "not applicable"). Internal group "Internal Testies" with automatic distribution |
| Release tag | `skylab-v3.4.2-001` on commit `2b9022a83`, with a GitHub release |
| Release from the Mac | Every step has run for real once (see "What the first release exercised"); one uninterrupted `release.sh` run is still to come |
| Release on GitHub | Workflow written; **cannot run yet**: it needs an App Manager API key and the signing identity as secrets |
| Upstream watch | Workflow written; **not yet exercised** by a real new upstream release |
| Production server | Never contacted. No change of any kind. |

## Waiting for the account owner

Only releases **from GitHub** wait for anything (about 3 minutes). Releases from the Mac work now.

1. App Store Connect → Users and Access → Integrations → App Store Connect API → **+**: a key with
   the **App Manager** role (for example "SkyLab Photos CI"). Download the `.p8`, note the issuer ID.
2. On the Mac: `skylab/release/install-ci-secrets.sh --key ~/Downloads/AuthKey_<id>.p8 --issuer <issuer ID>`.
   macOS asks for the login password before it releases the Apple Distribution private key.

Why it cannot be done for the owner: only the account holder or an admin can create API keys, and
only on the website. The existing key has the Developer role, which Apple refuses for creating
provisioning profiles (HTTP 403, tried), and the GitHub workflow needs profiles of its own because
it cannot use the ones Xcode manages on the Mac.

Also for a person: install the build on an iPhone and check what no simulator can (camera-roll
backup, share extension, widget, background tasks, notifications).

## What the first release exercised

Release 001 was made on 4 December 2026 in pieces, because the app record did not exist when the
build was ready. Each step ran through the same scripts and lanes a normal release uses:

| Step | How it ran | Result |
|---|---|---|
| Register App IDs, App Group, profiles; archive | `release.sh --build-only` | Archive succeeded |
| Export the App Store IPA | `fastlane ios skylab_build export_only:true` | IPA signed with the team's Apple Distribution certificate |
| Create the app record | By the account owner on the website | `xcodebuild` refused to create it; Apple has no API |
| Validate | `skylab_beta skip_build:true` → `altool --validate-app` | "accepted the IPA for upload" |
| Upload and wait for processing | same lane | Processed in 5 minutes, state VALID |
| "What to Test" | same lane, second run | Set from the release notes |
| Internal distribution | same lane | Build reached the owner's existing group "Internal Testies" (automatic distribution) |
| Tag and GitHub release | The two commands `release.sh` ends with, by hand | `skylab-v3.4.2-001` |

Fixed on the way: the export method name fastlane accepts, the locked-screen handling, the
tester-group logic (the lane first created a second, empty group; it was removed again) and the
missing platform when setting "What to Test".

Not yet run: `release.sh` from start to finish in one go, and anything in the GitHub release
workflow beyond its credential check.

## Decisions

| Decision | Reason |
|---|---|
| Reuse the existing fork `jamietb/immich` | An account can hold one fork of a repository. Its older branches (`main`, `dev`, `my-mods`, `feature/*`) were left untouched. |
| Default branch changed to `skylab/main` | Scheduled and manually started workflows only run from the default branch. |
| Upstream workflows removed on `skylab/*` | They need upstream's secrets and runners and build parts the fork does not ship. |
| Client-side owner filtering for SL-001 | v3.4.2 has no owner filter and no partner-specific search endpoint. See [partner-search.md](partner-search.md). |
| Scope stored in its own JSON file | No migration of upstream's database or key-value store; nothing for upstream merges to disturb. |
| Search errors shown as errors for every scope | Needed to tell "no results" from "request failed". The only behaviour change with the default scope. |
| `my.immich.app` associated domains removed | They authorise the official bundle ID only. |
| Commits use the GitHub no-reply address | The repository is public. Set in this clone's local git config only. |
| GitHub-hosted runners, no self-hosted runner | Free for a public repository, and a public repository should not reach the Mac's keychain. |
| No DCM (Dart Code Metrics) | Its licence covers the upstream repository only. |
| Existing Developer-role API key not worked around | Its limits look deliberate. Used for reading, validating, uploading, "What to Test" and the tester group, all of which Apple allows it. |
| Builds exported as internal-TestFlight-only | The app is for internal testers. Apple then refuses external testing and App Store submission for the build itself. |
| Any internal group with automatic distribution counts | The owner's group has its own name. The lane creates "SkyLab Internal" only when no such group exists. |
| Fork PR workflows need approval; default workflow token is read-only; issues enabled | Repository settings changed for safety and for upstream-watch reports. |

## Simulator

A dedicated simulator ("SkyLab Photos Test", iPhone 17, iOS 27.0) was created so the simulator used
by other projects is left alone.

- `integration_test/skylab/partner_search_ui_test.dart` passes there: the real app signs in through
  the normal login screen to the test server, backup is off, and every search result is checked by
  owner ID (all libraries, partner A only, a match that only appears on the second server page,
  smart search within partner A, all partners, reset, stored scope).
- The test replaces two things that raise an iOS photo-access prompt no test can answer: the
  gallery permission request and the sync of the device's own photo library. Server sync, login,
  search and the library sheet are the real ones. Simulator privacy grants (`simctl privacy`) did
  not suppress that prompt on iOS 27, and granting while the app runs terminates it.
- Coexistence: the unmodified upstream debug build and the fork were installed together.
  They are separate apps with separate containers:

  | Bundle ID | Name | App Group |
  |---|---|---|
  | `app.futo.immich.debug` (upstream) | Immich-Debug | `group.app.immich.share.debug` |
  | `uk.co.skylabcards.immichdev.debug` (fork) | SkyLab Debug | `group.uk.co.skylabcards.immich.debug` |

- `integration_test/skylab/regression_ui_test.dart` also passes there (4 December 2026). It covers
  the screens the fork did not change, and compares the app with the server by ID:

  | Area | What is checked |
  |---|---|
  | Timeline | Holds exactly the server's 1,261 assets: 1,217 own, 22 + 22 from the two partners shown in the timeline, none from anyone else. Scrolls, and the Photos tab returns to the top. |
  | Viewer | Opens the tapped asset, swipes to the next one, closes. |
  | Shared link for a photo | Created from the viewer menu; the server holds one new link with exactly that asset. |
  | Albums | Album created with three chosen photos; the album page, the app's database and the server agree on name and contents; it appears in the album list. |
  | Shared link for an album | Created from the album menu; the server holds one new link for that album. Both links appear under Library → Shared links. |
  | Partners | Library → Partners lists the outgoing share only. A partner's library holds only that partner's 22 assets. |
  | Backup | Backup, Backup Options and album selection open; backup is still off afterwards. |
  | Sign-out | Returns to the login screen. |

  The test deletes the album and links it created; the 30 server tests pass again afterwards.

Not covered by automated simulator tests: choosing device albums and switching backup on (the
photo-library permission is stubbed, see above), uploads, the share extension, the widget,
background tasks and notifications. Those need a real iPhone.

## Open items

- Install build 30402001 on a real iPhone and check camera-roll backup, the share extension, the
  widget, background tasks and notifications.
- Run `skylab/release/release.sh` once from start to finish (Mac unlocked) for the next release.
- GitHub releases: the secrets above, then start "SkyLab Release" by hand with *Upload* unticked
  for a first signed trial build. Expect to fix small things on that first run.
- The Xcode-managed store profiles expire on 21 November 2027 together with the distribution
  certificate. Xcode renews them during a release from the Mac.
- The upstream watch's branch push may be refused by GitHub when upstream history touches
  workflow files ([upstream-maintenance.md](upstream-maintenance.md)). Unverified until a new
  upstream release appears.
- GitHub's hosted macOS runners can be slow to start. On 1 December 2026 three attempts at the iOS
  job were dropped after 15 minutes in the queue ("capacity constraints" on macOS arm64 runners); the
  fourth ran and passed. Re-run a job that was not picked up. The runner label can be changed with
  the repository variable `SKYLAB_MACOS_RUNNER` (unset means `xcode-27`, the image upstream uses).
- Local Xcode is 27.2; upstream and CI use 27.1. No difference seen so far.
- The location, camera and people pickers are not scope-aware ([partner-search.md](partner-search.md)).

## Incident log

- 4 Dec 2026: the first signed build was started while the Mac's screen was locked. macOS locks
  the keychain that holds Xcode's account together with the screen, so `xcodebuild` failed with
  "No Accounts" and removed the account's entry from Xcode's account list (twice; the entry was
  put back once in between, to the value it had). The system log shows no deletion of the
  credentials themselves. `release.sh` now refuses to start with a locked screen, and the release
  lanes wait for an unlocked screen before the archive and export steps.

- 1 Dec 2026: while the test environment was being built, the active Docker context on the Mac
  was reset from `colima-skylab-ios` to `default` for about a minute by a `colima stop` side
  effect, then restored. Nothing ran in the other project's containers. The test-env scripts now
  guard against it.

## Test environment

`skylab/test-env`: Colima profile `immich-test`, Immich v3.4.2 on `http://127.0.0.1:2283`, seven
synthetic users, 1,307 synthetic assets. It uses about 5 GB of RAM while running; stop it with
`skylab/test-env/down.sh --vm`.
