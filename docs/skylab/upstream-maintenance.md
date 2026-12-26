# SkyLab Photos – keeping up with upstream Immich

## The compatibility baseline

`skylab/upstream/baseline.env` names the Immich **server** version that released builds must work
with (currently `4.0.1`; `3.4.2` up to release 005). The rule:

- An upstream release in the same `major.minor` line (a patch release such as `v4.0.2`) is treated
  as compatible. It may be merged once validation passes.
- Any other release (`v4.1.0`, `v5.0.0`) is reported but **not** merged. Merge it only after the
  server has been upgraded and `baseline.env` has been changed on purpose, in its own commit.

Nothing changes the baseline automatically.

`SKYLAB_SERVER_ALSO_TESTED` in the same file names newer server versions that a released build
has also been run against (empty at the moment; it named `4.0.1` for release 005, when the
baseline was `3.4.2`). It does not move the baseline: the app is still built from the
baseline's API and must keep working with it.

## Rehearsing a server upgrade

Before the real server moves to a release outside the baseline, the released app is run against
that release on a copy of the test server's data. The order matters, because an upgrade is
one-way and an app that cannot read the new server's answers is found out too late on the real
one.

```sh
cd skylab/test-env
./up.sh && python3 seed_extras.py && ./down.sh    # move the day-dependent test data to today, on the baseline
./rehearse.sh up v4.0.1                           # copy the data, start the newer server on the copy
SKYLAB_E2E_MANIFEST=$PWD/.state/manifest.json flutter test test/skylab/e2e   # from mobile/
./ui-tests.sh                                     # the simulator tests, one at a time (about 15 minutes)
./rehearse-signed-in.sh v4.0.1                    # the server is upgraded under an app that is signed in
./rehearse.sh down                                # or `drop`, which also deletes the copy
```

`REHEARSAL_POSTGRES_IMAGE=<image> ./rehearse.sh up v4.0.1` (after `drop`) starts the copy on
another Postgres image, to rehearse a database upgrade as well.

Then the same two test runs against the baseline (`./up.sh`), because the build must work with
both until the real server has moved. Add the version to `SKYLAB_SERVER_ALSO_TESTED` only when
both pass.

What each part finds:

- `test/skylab/e2e/server_answers_test.dart` asks for every kind of answer the app reads (44
  requests, sign-in, and the whole sync stream through upstream's own sync client) and fails
  on any the app's client cannot read. The client is generated from the baseline's API and
  rejects a whole answer when one required field is missing.
- The other server tests pin what the fork relies on without the API documentation saying so
  (who a search covers, what an album does to it, how a smart search is paged).
- `test/skylab/e2e/relevance_server_test.dart` and `relevance_quality_test.dart` pin what
  search relevance (SL-005) relies on: that a smart-search cursor is a distance, that the
  structured filter takes `or: [{id: {eq}}]` and ranks exactly those assets, and that
  `POST /search/statistics` counts them. Against a server where one of these no longer holds
  their assertions on "evidence: distance" fail; the app itself would still work, with a
  strictness as a number of best matches and the reason on the screen
  ([search-relevance.md](search-relevance.md#cursors-and-requests)). They need the labelled
  photographs (`seed_relevance.py`, `seed_realworld.py`), which a copy of the test data
  brings along. Run the quality test with `big-index.py up` as well: a newer server may build
  or use its vector index differently, and that is what broke release 4.0.1-002.
- The simulator tests run the real app: sign-in, sync, timeline, viewer, albums, sharing,
  330 filter results compared with the server by asset ID, saved searches, sign-out.
- `rehearse-signed-in.sh` is what a phone in use goes through: the app signs in and syncs on
  the baseline, the server is replaced by the newer one on a fresh copy of the data (with the
  app's session and sync checkpoints in it), and the same app starts again
  (`upgrade_ui_test.dart`). Two things about the simulator had to be worked round, neither to
  do with the server: `flutter test` uninstalls the app when a run ends (the first run uses
  `--no-uninstall`), and the simulator's debug build does not keep the session cookie across a
  restart (the harness puts it back from the stored token, as upstream's migration does). A
  control run against an unchanged server showed the same loss of the session.
- Not covered by any of them: backup from a real photo library. The upload request the app
  sends was replayed by hand for v4.0.1 (see below); check a real upload on the iPhone after an
  upgrade.

A field a newer server no longer sends, and whose old value said nothing, is put back in
`mobile/lib/skylab/compat/server_compat.dart` (called from upstream's `upgradeDto`). Anything
the app acts on needs real support instead, which normally comes with merging the upstream
release.

### Immich v4.0.1, rehearsed on 22 December 2026

| Finding | Effect on a v3.4.2-based app | State |
|---|---|---|
| `POST /search/metadata` and `/search/smart` no longer send `albums`, `assets.total`, `assets.facets` (upstream pull request 33936) | Every search the server answers failed ("Null check operator used on a null value"): text search, text in pictures, tags, and upstream's own search screen. Release 004 has this fault. | Fixed in release 005 (`server_compat.dart`) |
| Page-by-page smart search no longer orders equal distances by asset ID, and vectors are stored with less precision | Postgres may answer one page from the vector index and the next from a full sort. Read page by page, a ranking can repeat a result and leave another out (5 of 1,333 in one reading, none in the next 72, on the test data). The app drops repeats; a result the server leaves out is not shown. | Known limit until the fork pages with v4's cursor. That does not come with upstream's v4 app, which still sends `page`: it is the fork's own work |
| `PUT` replaced by `PATCH` for updating assets, the user, people, stacks, memories, sessions, tags | None: v4 still accepts `PUT` (kept until v5) | Nothing to do before v5 |
| `deviceAssetId` and `deviceId` removed from uploads | None: v4 ignores the two fields the app still sends. Replayed by hand: upload created, a second upload of the same file reported as duplicate, the app's metadata stored. | Nothing to do |
| Sync: `AssetsV1`, `AlbumsV1`, `AlbumAssetsV1`, `AssetFacesV1`, `PartnerAssetsV1` removed | None: the app asks a server from v3.0 on for the V2 types | Nothing to do |
| Empty strings may become `null` (names, descriptions, profile image) | None in v4: the server still sends empty strings ("in v5, null will be returned") | To do before v5 (comes with upstream's v4 app code) |
| `ServerFeaturesDto.backups` removed | None: upstream's v3.4.2 app already supplies a default | Nothing to do |
| The app's version (3.4.2) is older than the server's by more than a patch | Upstream's version check marks the profile picture and says "app update available" in the profile dialog | Cosmetic, until the app is based on v4 |
| "Not available with Immich v3.4.2" in the advanced filter sheet | The notes still hold for v4.0.1 (its search request has gained no field for them) but name the baseline | Re-check and renumber when the baseline moves |

The server side of the rehearsal, in two variants, each on a fresh copy of the v3.4.2 data:

- **v4.0.1 on the existing Postgres 14 image** (VectorChord 0.4.3): the migrations ran without
  error and the CLIP model of the existing installation was kept.
- **v4.0.1 with `ghcr.io/immich-app/postgres:19-vectorchord1.5.0-upgrade`** (what v4's notes
  recommend): the image upgraded the cluster from 14 to 19 at its first start and kept the old
  one as `14.bak` inside the data folder; its log says how to go back. VectorChord 1.5.0.

The app passed the whole test set against both (81 server tests; 7 simulator runs with 11
tests; on Postgres 14 also the upgrade under a signed-in app). The paging behaviour described
above is the same on both.

One observation without a cause: in one of about 40 simulator sign-ins against v4.0.1 the main
screen did not appear within 120 seconds. The server logged nothing. It has not recurred; the
harness now prints why (`SKYLAB_SIGN_IN`).

### After the real server has been upgraded

For v4.0.1 this was done on 22 December 2026, the day the owner confirmed the upgrade: steps 1
and 3 are release `skylab-v4.0.1-001`; step 2 is still open (the tests ran against the upgraded
copy instead).

1. Change `SKYLAB_SERVER_BASELINE` on purpose, in its own commit, and remove the version from
   `SKYLAB_SERVER_ALSO_TESTED`.
2. Raise `IMMICH_VERSION` in `skylab/test-env/.env` and `EXPECTED_VERSION` in `common.py`;
   rebuild the test server's data on that version (`reset.sh`, the three seed scripts).
3. Merge the upstream release (`skylab/upstream/integrate.sh`; for a release that is not a
   patch release, see "Merging a major release" below). `server_compat.dart` and its hook go
   with the client that needed them, and the advanced filter notes are checked again.

## What runs by itself

`.github/workflows/skylab-upstream.yml` runs once a day (and on demand):

1. Reads the latest stable upstream release (GitHub's "latest": no drafts, no pre-releases).
2. If it is newer than the app's version, writes a report with `skylab/upstream/report.sh`:
   release notes; whether it is inside the baseline; what changed under `mobile/`, `i18n/en.json`,
   `open-api/` and `native/`; which hooked files (`skylab/upstream/hooks.txt`) upstream touched;
   whether the search and partner API files behind SL-001 changed (and whether an owner filter
   appeared); what a trial merge conflicts on.
3. Inside the baseline and merging cleanly: creates `skylab/upstream/vX.Y.Z`, pushes it and opens a
   pull request into `skylab/main`. SkyLab CI validates the pull request.
4. Otherwise: files an issue titled `Upstream Immich vX.Y.Z` with the report and what to do.

Merging the pull request is a deliberate step by a person. Once merged, release as usual.

**Known limit, not yet seen in practice** (no upstream release has appeared since the workflow was
written): GitHub does not let a workflow's built-in token push history that touches workflow files,
and upstream releases usually do. If the push is refused the workflow files an issue instead. Two
ways round it: run `skylab/upstream/integrate.sh vX.Y.Z --pr` on the Mac (the `gh` login there has
the `workflow` scope), or add a `SKYLAB_UPSTREAM_TOKEN` secret holding a personal access token with
that scope.

## Doing it by hand

```sh
skylab/upstream/report.sh v3.4.3            # after: git fetch upstream tag v3.4.3 --no-tags
skylab/upstream/integrate.sh v3.4.3 --pr    # branch, merge, push, open the pull request
```

`integrate.sh` removes upstream's workflow files again (the fork runs only `skylab-*.yml`) and
stops with a list if real conflicts remain.

## Merging a major release

Upstream cuts its patch releases (v3.4.1, v3.4.2 ...) from a release branch. The tag of the next
major release is not a descendant of them, so `git merge` sees two histories of the same files:
merging v4.0.1 into the v3.4.2-based fork conflicted in 265 files and, worse, merged 26 more
without a conflict into something that was neither version (a call to a native passkey plugin
that v4 had removed, a translation key, half of a rewritten script).

The rule that sorts it out, path by path:

- A path the fork never changed (`git diff --name-only <old tag> skylab/main` does not list it)
  becomes exactly the new tag's: `git checkout <new tag> -- <path>`, or `git rm` when the new
  tag has no such file. That covers every conflict outside the hooked files and every silent
  mix.
- A file the fork added is kept as it is.
- A hooked file is the new tag's version plus the hook. Compare the hook against both bases
  (`git diff <old tag> skylab/main -- <file>` and `git diff <new tag> -- <file>` must show the
  same change), also for hooked files that merged without a conflict.

Check at the end: `git diff --name-only <new tag> HEAD` lists the same paths as
`git diff --name-only <old tag> skylab/main` did. Then install the new tool pins (`mise
install`; the Flutter version changes), regenerate (`mise run //mobile:install`,
`//mobile:codegen`), and follow the analyser. For v4.0.1 the fork's own code compiled unchanged;
nine analyser errors were all in tests.

## Resolving conflicts

- Conflicts can only be in the hooked files (`skylab/upstream/hooks.txt`). Take upstream's side,
  then re-apply the hook: each is a few lines marked `SKYLAB`.
- `mobile/ios/Runner/Info.plist` and `project.pbxproj`: upstream bumps version numbers here every
  release. The fork never edits those lines; keep upstream's.
- `i18n/en.json`: keep both sides; the `skylab_*` keys sit together after `skip_to_tags`.
- `mobile/lib/presentation/pages/search/*`: if upstream reworks search, read
  [partner-search.md](partner-search.md) first. If upstream moved the app to the structured
  `filter` API or removed `page` from smart search, the scanning code needs the matching change
  (see "What would break it").

After any upstream merge run the full checks, the end-to-end test against the test server
(`skylab/test-env`, with its `IMMICH_VERSION` raised to match), and a simulator run.

## Remotes

```sh
git remote add upstream https://github.com/immich-app/immich.git
git remote set-url --push upstream DISABLED_no_push_to_upstream
```

## Upstream fixes taken ahead of a release

Release 4.0.1-004 carries three fixes upstream merged after v4.0.1, applied as upstream wrote
them (commit `b7646835b`): #34398 (asset metadata stopping the sync), #33816 (a resume that
waited for an unreachable server; `syncLocal` now answers whether it finished) and #33960 (the
timeline keeping an old layout). They are not hooks and carry no `SKYLAB` mark: when the
baseline moves to an upstream release that contains them, the merge takes upstream's side and
they are gone from the difference. The fork's sync manager overrides `syncLocal` with the
signature of #33816.

Two parts of SL-006 copy upstream's SQL and must follow it: `mainTimelinePage` and
`remoteOnlyBuckets` in `mobile/lib/skylab/perf/timeline_window.dart` (upstream's `mergedAsset`
and `mergedBucket` in `merged_asset.drift`). `test/skylab/perf/timeline_window_test.dart`
fails when they differ. Upstream pull request #30445 rewrites both statements; expect that
test to fail at the merge that brings it.
