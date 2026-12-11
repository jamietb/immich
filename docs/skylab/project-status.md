# SkyLab Photos – project status

Last updated: 11 December 2026.

## Summary

SkyLab Photos is on TestFlight for the internal testers. **Feature Release 002** added three
features on top of SL-001, all tested against a real Immich v3.4.2 server: the choice of libraries
for the whole app (SL-002), smart collections (SL-003) and advanced search filters (SL-004).
**Release 003** (on TestFlight since 10 December 2026) completes saved searches: what is saved is
chosen and shown, albums and an order in either direction are part of it, and every existing saved
search keeps working. **Release 004** (on TestFlight since 11 December 2026) corrects a fault of
003 that the owner reported: an ordered search no longer adds results among those already shown
while it is scrolled.
Releases from GitHub still need one credential from the account owner (see "Waiting for the
account owner").

| Item | State |
|---|---|
| Fork | https://github.com/jamietb/immich (public, fork of immich-app/immich), default branch `skylab/main` |
| Upstream base | tag `v3.4.2`, commit `b6b4b80df113656bfa4872cab31c7319e89438a9`. Unchanged by release 002. |
| App identity | `uk.co.skylabcards.immich`, "SkyLab Photos", own icon, App Group, URL scheme. Unchanged. |
| SL-001 partner library search | Released in 001. Kept; its stored choice is carried over. |
| SL-002 global library filtering | Done and tested. [library-scope.md](library-scope.md) |
| SL-003 smart collections | Done and tested. [smart-collections.md](smart-collections.md) |
| SL-004 advanced search filters | Done and tested. [advanced-search.md](advanced-search.md) |
| Analysis and format | Clean (`dart analyze --fatal-infos`, `dart format`) |
| Unit and widget tests | 3,302 passed (1,666 of them the fork's own; release 003 had 3,265 and 1,629) |
| Real-server tests (v3.4.2 test server) | 35 passed (5 new: what the server does with an album in a search) |
| Simulator tests of the real app | 8 passed in 5 files (the regression pass three times in a row): the features of release 002 (330 filter results by asset ID, then the UI), saved searches with albums and an order (50 ordered results, then the whole way through the UI with the album changing on the server), a choice of libraries across sign-out and sign-in (the timeline refills), SL-001, and the screens the fork did not change |
| Performance against release 001 | No measurable regression; searches within chosen libraries need no server request any more. [performance.md](performance.md) |
| CI (`SkyLab CI`) | On the release 004 commit the Linux job (analysis, format, tests) passes. The macOS job (unsigned Release build) was not given a runner on its first attempt and was re-run (see "Open items"); the signed archive of the release itself was built on the Mac from the same commit. On the release 003 commit both jobs passed. |
| TestFlight, release 001 | 3.4.2 (30402001), tag `skylab-v3.4.2-001`, in internal testing since 4 December 2026 |
| TestFlight, release 002 | 3.4.2 (30402002), tag `skylab-v3.4.2-002` on commit `083be681d`: uploaded, processed (VALID), "What to Test" set, available to the internal group "Internal Testies" since 4 December 2026. GitHub release published. |
| TestFlight, release 003 | 3.4.2 (30402003), tag `skylab-v3.4.2-003` on commit `ea77b120d`: uploaded, processed (VALID), "What to Test" set, available to the internal group "Internal Testies" since 10 December 2026. GitHub release published by the release script. |
| TestFlight, release 004 | 3.4.2 (30402004), tag `skylab-v3.4.2-004` on commit `9d5d50cc6`: uploaded, processed (VALID), "What to Test" set, available to the internal group "Internal Testies" since 11 December 2026. GitHub release published by the release script. |
| Release from the Mac | Releases 002, 003 and 004 were each one uninterrupted `skylab/release/release.sh` run: checks, all tests (3,302 for 004), signed archive, export, validation, upload, processing, notes, tag, GitHub release. 18, 15 and 21 minutes (Apple took 10 minutes to process 004). |
| Release on GitHub | Workflow written; **cannot run yet**: it needs an App Manager API key and the signing identity as secrets |
| Upstream watch | Workflow written; **not yet exercised** by a real new upstream release |
| Production server | Never contacted. No change of any kind. |

## Release 004 in short: an ordered search is never shown piece by piece

Reported by the owner on 11 December 2026 from release 003: with an order such as "Duration,
longest first", a search showed its first results and then, while scrolling, added more both
below and **among the results already shown**.

| | |
|---|---|
| Cause | A search the server answers (smart text, text in pictures, tags) comes in the server's order, a page at a time. Release 003 ordered the first screenful and sorted every further page in as the list was scrolled. It said "sorted among the best matches looked at so far", which was true and useless. |
| Not affected | Searches the device answers (no text, or file name / description text): the database returns those in order, complete. |
| Fix | Server results in an order of their own are fetched as a whole before anything is shown and ordered once: to the end for text in pictures and tags (20,000 per fetch, then *Keep searching*), the 1,500 best matches for a smart search, which has no end. The end of the list fetches nothing. *Include more matches* fetches the next 1,500 and orders the whole again. |
| Stored format | Unchanged. Saved searches need nothing. |
| Tests | 37 new unit and widget tests (`ordered_server_search_test.dart` and others). On the real server, in `saved_search_ui_test.dart` (with the number set to 500, since the test library holds 1,331 assets): the 500 best matches arrive at once, the list is identical after scrolling to its end, 1,000 after asking, and the whole ranking comes out in exactly the database's order. |

Decision of the owner (11 December 2026): **1,500 best matches** is where an ordered smart
search stops by itself (the first version of the fix had 500). The number is the only cut-off
there is, because the server gives no score: a larger one lets long videos that hardly match the
text come first, a smaller one misses matches. It is three requests of 500, and one constant
(`ScopedSearchLimits.wholeSmartMatches`); with chosen libraries or filters up to 10,000 results
are looked at for those 1,500.

## Release 003 in short: enhanced saved searches

An enhancement of SL-003 and SL-004, not a new feature. What a tester sees is in
`skylab/release/notes/skylab-v3.4.2-003.txt`.

| Area | What changed |
|---|---|
| Saving | The save dialog shows what is saved and has a tick box each for libraries, advanced filters and order. A search needs no text. *Details* shows a saved search in full. Editing ends in *Update* or *Save as new*. |
| Order | A field and a direction for every field (also shortest, smallest, oldest, lowest; date modified). Complete for searches the device answers; for smart searches it covers the best matches looked at, and says so. File size, rating and modified date now also order smart searches. |
| Albums | Stored by ID, shown under today's name. An album and the libraries are two restrictions. An album that is gone is reported and nothing wider is searched. Smart search is limited to the album on the server. |
| Stored format | Unchanged (version 1). Files as release 002 wrote them are fixtures of a test. |

Decisions:

- **With *All libraries*, an album search returns everything in the album**, also what members
  who are not partners added. The album gives access, the album page shows them, and the
  server's own album search returns them. With chosen libraries it is the intersection. Those
  members' assets appear with the album only.
- **Smart search has no cut-off**, so "the longest of the cat videos" has no exact meaning. The
  app orders the best matches it has looked at and says so; it does not pretend otherwise.
- **No format change for the new orders**: new names in the existing field. A build that does
  not know an order leaves that saved search alone.

Found on the way:

- A value read from the database as a type the driver cannot give (`num`): caught by the first
  database test of the new code, before any screen existed.
- Album searches went through the whole library (68 ms on 150,000 assets); they now start from
  the album (0.7 ms).
- The disk filled up: `mobile/.dart_tool/flutter_build` had grown to 9 GB (one build per set of
  test defines). Cleared; noted in `CLAUDE.md`.
- The simulator harness could sync only once per run, because it did not set up the background
  isolates as `main()` does. Fixed in the harness. This also settled release 002's open
  question about signing in again: the app refills its timeline, and a test now proves it.
- Upstream's `main.dart` had lost its CRLF line endings in the fork's first commit, making a
  three-line hook a 650-line diff. Restored.
- A debug-only Flutter assertion about duplicate hero tags comes from upstream's own tagging
  scheme when one asset is on screen in two tabs. Release builds are not affected; noted in
  `CLAUDE.md`.

## Feature Release 002 in short

What a tester sees is in `skylab/release/notes/skylab-v3.4.2-002.txt`. What was built:

| Feature | What it does | Where it stops |
|---|---|---|
| SL-002 | One choice of libraries for the timeline, map, places, people, videos, recently taken/added and search; search can keep its own; owner badge on other people's thumbnails | Memories and favourites are all-or-nothing for the own library; albums, trash, backup and the like are not filtered, on purpose |
| SL-004 | Advanced filters sheet: words, people, dates (also relative), place and radius, media, picture, video and file properties, camera, albums, rating, order | Not possible with v3.4.2 and shown as unavailable: excluding by meaning, frame rate, codec, HDR, flash, exposure compensation, "has tags", a relevance threshold. Screenshot and "edited" are disclosed estimates |
| SL-003 | A search saved as a smart collection that runs again when opened; follows the app's libraries or keeps its own; export and import as a file | On this device only, by design. Not visible in the official Immich app |

How they fit together: one choice of libraries → one search definition → one executor that asks
the app's own database whenever that gives an exact answer and the server only for what only the
server can do (smart ranking, text in pictures, tags). See [architecture.md](architecture.md).

Decisions made on the way are in the table under "Decisions"; found and fixed during testing:

- **Signing out reset a choice of libraries.** Sign-out empties the app's database, the partner
  list with it, and the fork took that for "these partners stopped sharing" and removed them
  from the stored choice. Release 001 had the same defect for its search choice. Found while
  chasing an error in the regression test. Now only the server's own answer removes a partner
  from a stored choice; a round trip through sign-out is a simulator test of its own.
- A timeline whose library changed kept rows of the old list (a `RangeError`). Found by the
  simulator test, not by unit tests. Scoped timelines are now replaced as a whole.
- The same error at sign-out, one run in three, with all libraries shown. Sign-out empties the
  database under the timeline that is still on screen; upstream's timeline can then ask for
  assets that were just deleted. Release 001 never showed it (0 of 7 runs); release 002's extra
  listeners on the partner list changed the timing. Two changes: with all libraries shown the
  fork's timeline parts ignore the partner list, and when sign-out begins the timelines are
  taken off the screen until it is over (one hook in `auth.provider.dart`). In the app the
  error was only ever a line in the log; in a test it fails the run.
- Eleven defects found by the test workstream before any simulator run, among them: closing the
  library sheet without a choice threw; a setting changed before the stored choices were read
  could discard the others; a failed device search counted as complete. All fixed, each with a test.
- The regression test assumed the three photos of a new album share a row. With the new test
  data they do not. The test now checks the album's contents, not the layout.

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

Release 002 then ran `release.sh` from start to finish in one go (18 minutes, Mac unlocked). One
step failed safely on that run: `gh release create` chose the upstream repository, as `gh` does
in a fork with no default set, and `--verify-tag` stopped it because the tag is not there. The
script now names the fork's repository; the GitHub release for 002 was published with the same
command and the right repository.

Not yet run: anything in the GitHub release workflow beyond its credential check.

## Decisions

| Decision | Reason |
|---|---|
| Reuse the existing fork `jamietb/immich` | An account can hold one fork of a repository. Its older branches (`main`, `dev`, `my-mods`, `feature/*`) were left untouched. |
| Default branch changed to `skylab/main` | Scheduled and manually started workflows only run from the default branch. |
| Upstream workflows removed on `skylab/*` | They need upstream's secrets and runners and build parts the fork does not ship. |
| Client-side owner filtering for SL-001 | v3.4.2 has no owner filter and no partner-specific search endpoint. See [partner-search.md](partner-search.md). |
| Searches answered by the app's own database whenever possible (release 002) | The database holds every asset the app may show, with owner and EXIF. That gives exact, complete, countable, offline results and is the only way to filter by owner without scanning the server's pages. The server is asked for what only it can do. |
| "All libraries" keeps upstream's exact request | A search with no fork feature in use must behave, and cost, exactly as upstream's. |
| A partner hidden from the timeline can be chosen by name | Their library is on the device. "All libraries" and "All partner libraries" still respect the timeline setting, and the app never changes that setting. |
| Release 001's stored choice becomes the search screen's own choice | It was a choice for search. Making it app-wide would have limited the timeline without the user asking. |
| No new table, column or index in upstream's database | A schema change means a migration to carry through every upstream release. Two versioned JSON files hold the fork's data; the existing indexes are enough (measured). |
| Smart collections are not synchronised | No new service, no recurring cost, nothing leaves the device. Export and import cover backup and moving. |
| Saved searches are read strictly | A condition this build does not know makes the collection unreadable instead of silently wider. |
| Unsupported filters are shown as unavailable | Faking them (file-name guesses for HDR, a made-up relevance score) would show results that are not what the filter says. |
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

- `integration_test/skylab/features_ui_test.dart` (release 002) passes there. First it asks the
  app's database, through the same search code the screens use, for every one of 67 filter cases
  in five sets of libraries and compares the 330 answers with `expectations.json` by asset ID
  (no mismatch; one case, trashed assets, is not something the app searches). Then it drives the
  UI: the app is limited to one partner; the timeline holds exactly that partner's assets and
  shows the owner badge; the viewer stays inside them; search follows the app, then gets its own
  choice without moving the timeline; the Advanced sheet is filled in (videos of five seconds or
  more) and the results match; the search is saved, appears on the Albums tab, opens with the
  same assets, follows or keeps its libraries, exports a file with the definition and nothing
  else, and is deleted without the server losing an asset. A second test restarts the app and
  finds the choices and the collection still there.
- The numbers in the regression table above are from release 001's data. With the assets added
  for release 002 the timeline holds 1,311 (1,247 own, 34 and 30 from the two partners).

Not covered by automated simulator tests: choosing device albums and switching backup on (the
photo-library permission is stubbed, see above), uploads, the share extension, the widget,
background tasks and notifications. Those need a real iPhone.

## Open items

- **Acceptance on a real iPhone, release 004** (the list is in the TestFlight notes): a text
  search in an order of its own on the real library: one wait, then the results; nothing is
  added or moves while scrolling to the end; *Include more matches* at the end adds the next
  1,500. The real library is where 1,500 best matches and three requests are first seen at
  their real size and speed (the test library holds 1,331 assets).
- **Acceptance on a real iPhone, release 003** (the list is in the TestFlight notes): a search
  saved with an album, filters and "longest first" is the same after closing and opening the
  app; the collections saved with release 002 still open and show the same; an order by
  duration or file size on a real, large library (the test server has 1,329 assets). The speed
  probe on the simulator was not repeated for 003 ([performance.md](performance.md)).
- **Acceptance on a real iPhone, release 002** (the list is in the TestFlight notes): the library
  choice surviving a restart; the Files picker and share sheet for importing and exporting smart
  collections, which no simulator test can drive; scrolling a real library with the owner badge
  on; and, still open from release 001, camera-roll backup, the share extension, the widget,
  background tasks and notifications.
- ~~Signing in again without restarting the app~~ Settled on 9 December 2026: it was the test
  harness, not the app. The harness did not set up the background isolates the way `main()`
  does, so only the first sync of a test run worked. With that fixed, `signout_ui_test.dart`
  signs out and in again and the timeline refills with exactly the chosen library.
- Not built in release 002, by decision or by limit; each is in the capability matrix: picking a
  radius on a map (a place is looked up by name or typed as coordinates instead); frame rate,
  codec, HDR, flash, exposure compensation, "has tags" and a relevance threshold (Immich v3.4.2
  does not give the app the data); narrowing memories or favourites to partners (the server
  builds both from the own library only).
- A stored choice of libraries written by release 001 is rewritten in the new shape when the
  account next saves a choice; until then it is read in the old shape. Nothing to do.
- GitHub releases: the secrets above, then start "SkyLab Release" by hand with *Upload* unticked
  for a first signed trial build. Expect to fix small things on that first run.
- The Xcode-managed store profiles expire on 21 November 2027 together with the distribution
  certificate. Xcode renews them during a release from the Mac.
- The upstream watch's branch push may be refused by GitHub when upstream history touches
  workflow files ([upstream-maintenance.md](upstream-maintenance.md)). Unverified until a new
  upstream release appears.
- GitHub's hosted macOS runners can be slow to start. On 1 December 2026 three attempts at the iOS
  job were dropped after 15 minutes in the queue ("capacity constraints" on macOS arm64 runners); the
  fourth ran and passed. The same on 9 December 2026 for the release 003 commit: two attempts
  dropped, the third ran on 10 December and passed (the same unsigned build had meanwhile been run
  on the Mac). And on 11 December 2026 for the release 004 commit: the first attempt dropped.
  Re-run a job that was not picked up. The runner label can be changed with
  the repository variable `SKYLAB_MACOS_RUNNER` (unset means `xcode-27`, the image upstream uses).
- Local Xcode is 27.2; upstream and CI use 27.1. No difference seen so far.
- Upstream's own location, camera and people chips still list values from all libraries
  ([partner-search.md](partner-search.md)). The pickers in the Advanced sheet list what is in the
  libraries being searched.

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
synthetic users, about 1,370 synthetic assets (1,311 of them in the test account's timeline),
with `expectations.py` computing from the server's own data what each of 67 filters must find for
five sets of libraries. It uses about 5 GB of RAM while running; stop it with
`skylab/test-env/down.sh --vm`.
