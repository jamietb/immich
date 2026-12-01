# SkyLab Photos – project status

Last updated: 1 December 2026.

## Summary

The fork exists, builds, has its own identity and has its first feature (SL-001), tested against a
real Immich v3.4.2 server. **It is not on TestFlight yet**: Apple-side registration needs the
account owner (see "Waiting for the account owner").

| Item | State |
|---|---|
| Fork | https://github.com/jamietb/immich (public, fork of immich-app/immich), default branch `skylab/main` |
| Upstream base | tag `v3.4.2`, commit `b6b4b80df113656bfa4872cab31c7319e89438a9` |
| App identity | Done: `uk.co.skylabcards.immich`, "SkyLab Photos", own icon, App Group, URL scheme |
| SL-001 partner library search | Done and tested |
| Baseline of the unmodified app | Analysis clean, format clean, 1,636 tests passed (1 skipped by upstream), simulator build succeeded |
| With the fork's changes | Analysis clean, format clean, 1,720 tests passed (84 new), simulator build succeeded |
| Real-server tests (v3.4.2 test server) | 30 passed |
| Simulator test of the real app | See "Simulator" below |
| CI (`SkyLab CI`) | Linux job (analysis, format, tests) passed on GitHub. iOS build job: see "Open items" |
| Apple identifiers, profiles | **Not registered** |
| Signed release build | **Not built** (needs the identifiers) |
| App Store Connect app, TestFlight | **Not created, nothing uploaded** |
| Release automation | Scripts and workflows written; preflight verified; the build/upload path is **untested** until Apple setup is done |
| Upstream watch | Workflow written; **not yet exercised** by a real new upstream release |
| Production server | Never contacted. No change of any kind. |

## Waiting for the account owner

One-time, about 15 minutes. Details and reasons in [signing.md](signing.md).

1. Xcode → Settings → Accounts: sign in with the SkyLab Apple ID.
2. Run `skylab/release/release.sh --build-only` (registers App IDs, App Group, profiles; signed IPA).
3. App Store Connect → New App: iOS, "SkyLab Photos", bundle ID `uk.co.skylabcards.immich`,
   SKU `skylab-photos-ios`.
4. TestFlight → Internal Testing → new group "SkyLab Internal" with automatic distribution; add testers.
5. Run `skylab/release/release.sh` (uploads, waits for processing, tags `skylab-v3.4.2-001`).

Optional, for releases from GitHub instead of the Mac: an App Manager API key and
`skylab/release/install-ci-secrets.sh` ([release-process.md](release-process.md)).

Why this could not be automated: Xcode on the build Mac has no Apple ID signed in; the existing
App Store Connect API key has the Developer role, with which Apple refuses identifier registration
(HTTP 403); and Apple provides no API to create an app record.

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
| Existing Developer-role API key not worked around | Its limits look deliberate. Used for reads and (later) uploads only. |
| Fork PR workflows need approval; default workflow token is read-only; issues enabled | Repository settings changed for safety and for upstream-watch reports. |

## Simulator

A dedicated simulator ("SkyLab Photos Test", iPhone 17, iOS 27.0) was created so the simulator used
by other projects is left alone. The fork's debug build installs as "SkyLab Debug"
(`uk.co.skylabcards.immichdev.debug`).

## Open items

- Apple setup above, then the first TestFlight release and an install on a real iPhone
  (camera-roll backup, share extension, widget, background tasks and notifications can only be
  checked on a device).
- The release lanes' build, export, upload and tester-group steps have not run yet. Expect to fix
  small things on the first real run.
- The upstream watch's branch push may be refused by GitHub when upstream history touches
  workflow files ([upstream-maintenance.md](upstream-maintenance.md)). Unverified until a new
  upstream release appears.
- Local Xcode is 27.2; upstream and CI use 27.1. No difference seen so far.
- The location, camera and people pickers are not scope-aware ([partner-search.md](partner-search.md)).

## Incident log

- 1 Dec 2026: while the test environment was being built, the active Docker context on the Mac
  was reset from `colima-skylab-ios` to `default` for about a minute by a `colima stop` side
  effect, then restored. Nothing ran in the other project's containers. The test-env scripts now
  guard against it.

## Test environment

`skylab/test-env`: Colima profile `immich-test`, Immich v3.4.2 on `http://127.0.0.1:2283`, seven
synthetic users, 1,307 synthetic assets. It uses about 5 GB of RAM while running; stop it with
`skylab/test-env/down.sh --vm`.
