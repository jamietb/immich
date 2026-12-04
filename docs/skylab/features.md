# SkyLab Photos – feature register

Every change the fork makes on top of upstream Immich is listed here.

| ID | Name | Status | First release | Details |
|---|---|---|---|---|
| – | Independent app identity (bundle IDs, App Group, URL scheme, icon, name) | Done | `skylab-v3.4.2-001` | [signing.md](signing.md) |
| SL-001 | Partner Library Search Filtering | Done, tested | `skylab-v3.4.2-001` | [partner-search.md](partner-search.md) |
| SL-002 | Global Library Filtering | Done, tested | `skylab-v3.4.2-002` (pending) | [library-scope.md](library-scope.md) |
| SL-003 | Saved Searches and Smart Collections | Done, tested | `skylab-v3.4.2-002` (pending) | [smart-collections.md](smart-collections.md) |
| SL-004 | Advanced Search Filters | Done, tested | `skylab-v3.4.2-002` (pending) | [advanced-search.md](advanced-search.md) |

A release tag in "First release" means that build is on TestFlight. "(pending)" after it means the
code is merged but not uploaded yet; see [project-status.md](project-status.md).

## Adding a feature

1. Take the next ID (`SL-002`, …) and add a row above.
2. Branch `skylab/feature/SL-002-short-name` from `skylab/main`.
3. Put the code in `mobile/lib/skylab/<feature>/` and the tests in `mobile/test/skylab/<feature>/`.
   Prefix new translation keys with `skylab_` in `i18n/en.json`.
4. Touch upstream files only for hooks. Mark each with `// SKYLAB(SL-002): why`, and add the file
   to `skylab/upstream/hooks.txt`.
5. Add `docs/skylab/<feature>.md` if the feature has behaviour worth explaining (API limits,
   trade-offs, how it was tested).
6. Run the checks in `CLAUDE.md`, open a pull request into `skylab/main`, and release with
   `skylab/release/release.sh` once it is merged.
