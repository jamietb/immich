# SkyLab Photos – keeping up with upstream Immich

## The compatibility baseline

`skylab/upstream/baseline.env` names the Immich **server** version that released builds must work
with (currently `3.4.2`). The rule:

- An upstream release in the same `major.minor` line (a patch release such as `v3.4.3`) is treated
  as compatible. It may be merged once validation passes.
- Any other release (`v3.5.0`, `v4.0.0`) is reported but **not** merged. Merge it only after the
  server has been upgraded and `baseline.env` has been changed on purpose, in its own commit.

Nothing changes the baseline automatically.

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
