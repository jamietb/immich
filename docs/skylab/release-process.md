# SkyLab Photos – releasing to TestFlight

Releases go to **internal TestFlight testers only**. Nothing here submits to Beta App Review or to
the App Store, and every build is exported with `testFlightInternalTestingOnly`, so Apple would
refuse either for the build itself (App Store Connect shows its external state as "not applicable").

## Versions

| | Rule | Example |
|---|---|---|
| Marketing version | The upstream Immich version in `mobile/pubspec.yaml` | `3.4.2` |
| Release tag | `skylab-v<upstream>-<NNN>`, `NNN` counting the fork's releases of that upstream version | `skylab-v3.4.2-001` |
| Build number | `major×10⁷ + minor×10⁵ + patch×10³ + NNN` | `30402001` |

The build number always grows: a newer upstream version sorts above every release of an older one.
`skylab/release/version.sh` prints all of these for the next release.

Release notes ("What to Test") are the fork's own commit subjects since the previous release
(`skylab/release/notes.sh`; first-parent history, so an upstream merge is one line). A release with
new features gets hand-written notes instead: plain text in `skylab/release/notes/<tag>.txt`
(at most 3,500 characters, written for the person testing on the iPhone), passed with
`release.sh --notes skylab/release/notes/<tag>.txt`.

## Before a release

Everything `release.sh` runs itself (analysis, format, unit tests) plus, against the test server
in `skylab/test-env`, the things it cannot run on its own:

1. `flutter test test/skylab/e2e` with `SKYLAB_E2E_MANIFEST` set (the server's rules).
2. The simulator tests: `skylab/test-env/ui-tests.sh` runs the five files one at a time
   (`features`, `saved_search`, `signout`, `partner_search`, and `regression` three times) and
   computes the expected results again before each.
3. When the release changes what a screen loads or how a search runs: the performance probe on
   the new build and on the released tag ([performance.md](performance.md)).

Commands are in `CLAUDE.md`. A release is not made on a failing check.

While `SKYLAB_SERVER_ALSO_TESTED` in `skylab/upstream/baseline.env` names a newer server version,
steps 1 and 2 are run against that version too (`skylab/test-env/rehearse.sh`): the release must
work with the server as it is and as it is about to be.

## Release from the Mac

```sh
skylab/release/release.sh --check        # is everything in place?
skylab/release/release.sh                # checks, tests, build, sign, validate, upload, wait, tag
skylab/release/release.sh --build-only   # signed IPA only, nothing uploaded
```

What the full run does:

1. Refuses to run with uncommitted or unpushed changes, off `skylab/main` / `skylab/release`, or
   with the Mac's screen locked (Xcode's account cannot be read then; see [signing.md](signing.md)).
2. Checks the distribution certificate, the Xcode account, the API key, the App Store Connect app
   and the tester groups.
3. Installs dependencies, generates code, runs analysis and the unit tests.
4. Builds and signs the archive, exports the IPA, and validates it with App Store Connect. The
   archive and the export each wait for an unlocked screen if it locked meanwhile.
5. Uploads, then waits until Apple has processed the build (up to 40 minutes). A build Apple
   rejects fails the release.
6. Sets "What to Test" from the release notes and makes sure internal testers get the build. Any
   internal group with automatic distribution settles that; a group "SkyLab Internal" is created
   only when the app has none. Set `SKYLAB_TESTFLIGHT_GROUP` to use one named group instead.
7. Tags the commit, pushes the tag and publishes a GitHub release with the notes.

Nothing is tagged unless the upload succeeded, so a failed attempt reuses the same build number.

After a failure part-way, the lanes can pick up where it stopped (from `mobile/ios`, with
`BUNDLE_GEMFILE=skylab/release/Gemfile` and the API key in the environment as `release.sh` sets it):

```sh
bundle exec fastlane ios skylab_build build_number:<n> export_only:true   # export the existing archive again
bundle exec fastlane ios skylab_beta  build_number:<n> skip_build:true changelog_path:<notes>   # upload the existing IPA
```

Timings of release 001: archive 5 minutes, export 1, validation 4, upload 1, Apple's processing 5.

## Release on GitHub

`.github/workflows/skylab-release.yml` does the same on a GitHub-hosted `xcode-27` runner (free for
public repositories). It starts when:

- a `skylab-v*` tag is pushed,
- app files (`mobile/`, `open-api/`, `i18n/en.json`, `native/`) change on `skylab/release`, or
- it is started by hand (Actions → SkyLab Release → Run workflow; untick *Upload* for a trial build).

Documentation-only changes do not start it. A build number that is already on App Store Connect is
not uploaded again, so a tag pushed by a Mac release is harmless.

It needs the five secrets described in [signing.md](signing.md) in the `testflight` environment,
including an API key with the **App Manager** role: the workflow signs manually and creates its own
provisioning profiles, which Apple refuses to the Developer role.
That environment only accepts `skylab/main`, `skylab/release` and `skylab-v*` tags, so pull
requests cannot reach the credentials. **Until the secrets are installed this workflow builds
nothing** and says so in its summary.

When a run fails, GitHub notifies the repository owner, the failed step holds the reason, and the
run summary states that nothing was released.

## Validation (every push and pull request)

`.github/workflows/skylab-ci.yml`, on GitHub-hosted runners, no secrets:

- Linux: dependency restore (cached), code generation, `dart analyze --fatal-infos`, format check,
  all unit and widget tests.
- macOS (`xcode-27` image, Xcode 27.1): unsigned Release build of the app, share extension and widget
  (about 30 minutes). The image can be changed with the repository variable `SKYLAB_MACOS_RUNNER`.
  Hosted macOS runners can be slow to start; re-run a job that was dropped from the queue.

It runs only when `mobile/`, `open-api/`, `i18n/en.json`, `native/` or the workflow itself change.
Pull requests from forks get the same checks with a read-only token. Workflows from outside
contributors need approval before they run (repository setting).

## Why not a self-hosted runner

The fork is public. A self-hosted runner on the build Mac would give any workflow that reaches it
access to the login keychain. GitHub-hosted macOS runners cost nothing for a public repository, so
there is no reason to take that risk. Releases that should use the Mac's own keychain are run with
`release.sh` instead.

## After a release

- `bundle exec fastlane ios skylab_status` (from `mobile/ios`, with the key loaded) lists the
  newest builds and their processing state; `release.sh` prints the same at the end.
- Update [project-status.md](project-status.md) and the "First release" column in
  [features.md](features.md).
