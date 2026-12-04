# SL-002 – Global Library Filtering

The whole app can be limited to chosen libraries: everything (the default, exactly as upstream),
my library, all partner libraries, one partner, several partners, or any mix. It builds on SL-001
([partner-search.md](partner-search.md)), which did this for search only, and works against an
unmodified Immich v3.4.2 server.

## What the user sees

- **Library button** in the app bar of the main timeline (the photo-library icon). It opens the
  **Libraries shown in the app** sheet. A dot on the button marks a restricted choice.
- **The sheet** (the same one everywhere): shortcuts *All libraries*, *My library*, *All partner
  libraries*; a checkbox for *My library* and one per partner with name, email and profile
  picture; *Reset* and *Apply filter*. A selection with nothing in it cannot be applied.
- **"Showing: …" line** at the top of every screen that follows the choice, with *Change*. Nothing
  is shown for the default, so an unrestricted app looks exactly as before.
- **Search** follows the app by default. Its own *Libraries* chip opens the same sheet with one more
  switch, *Same as the rest of the app*. With that off the search has its own choice; the banner
  then says "Applies to search only." and offers *Use app setting*.
- **Owner badge**: a small circle with the owner's initial, in their avatar colour, bottom left on
  thumbnails of assets that belong to somebody else. Own assets carry nothing. It can be turned
  off under Settings → Timeline → *Show whose photo it is*.
- The photo information panel already names the owner of other people's assets ("Shared by …");
  that is upstream and unchanged.

## The three levels

| Level | Stored | Used by |
|---|---|---|
| 1. App-wide choice | per server and account | timeline, map, places, people, categories, and search unless overridden |
| 2. Search screen's own choice (optional) | per server and account | the search screen and its results |
| 3. A saved search's own libraries (optional) | in the smart collection | that smart collection, and the search screen while the collection is being edited |

A lower level, when set, replaces the level above it for its screen. It never changes the level
above: choosing libraries on the search screen leaves the timeline alone, and a smart collection
with fixed libraries does not move when the app-wide choice changes.

## Screens

Where the data comes from decides what is possible. The app keeps every asset it may show in its
own database, kept current by the sync, with the owner of each asset. The timeline-like screens
read that database and filter by owner there, in SQL, so nothing is loaded to be thrown away.

| Screen | Support | How |
|---|---|---|
| Main timeline | Full | Database query by owner. With the own library in the choice, upstream's timeline query runs for the chosen owners. For partners only, the fork's own query runs: upstream's always adds the photos on the device, which are the user's own. |
| Photo viewer | Full | It pages through the list it was opened from, so it can never leave the chosen libraries. |
| Search and search results | Full | See [advanced-search.md](advanced-search.md). The choice can be overridden for search. |
| Map (markers and the list under the map) | Full | Database query by owner. A restricted choice replaces the map's own *Include partners* switch. |
| Places (list and one place) | Full | Database query by owner. |
| People (list and one person) | Supported with limits | Only people who appear in the chosen libraries are listed, and a person's page only shows assets from them. Face data of a partner's assets only exists when the server shares it (same face-cluster group); otherwise a partner-only choice lists nobody. |
| Videos, Recently taken, Recently added | Full | Database query by owner. Upstream shows the own library only on these screens. |
| Favourites | Supported with limits | Favourites are personal: the server never reports a partner's asset as a favourite. The screen is shown as upstream when the own library is in the choice and is empty, with the reason, when it is not. |
| Memories | Supported with limits | The server builds memories from the own library only. They are shown when the own library is in the choice and hidden when it is not. A memory cannot be narrowed to part of its assets. |
| Explore | Not applicable | The v3.4.2 mobile app has no Explore screen; its search screen offers the four category links above. |
| Albums, shared links, partner pages, trash, archive, locked folder, folders, backup, photo picker for albums | Not filtered, on purpose | These show an explicit collection, the user's own housekeeping, or device state. Album access and sharing are unchanged. |

## Partners that are hidden from the timeline

A partner can share with you while your own "show in timeline" setting for them is off. Upstream
then leaves them out of the timeline and the server leaves them out of search.

- *All libraries* and *All partner libraries* respect that setting: such a partner is not included.
- Ticking the partner **by name** includes them. Their library is on the device, so the timeline,
  map, categories and every search the device can answer work. The setting on the server is not
  touched.
- Smart search and text-recognition search cannot include them, because the server will not. The
  sheet says so next to the partner, and such a search names the libraries it could not cover.

## Rules the code enforces

- **Never widened.** Nothing is shown of a library the app's partner list does not contain. If
  nothing of a choice is left, the screen is empty and says why; it does not fall back to "my
  library" or "all".
- **Only the server's answer changes a stored choice.** The partner list has two sources: the
  app's database, which the sync keeps current, and the server, asked directly when a sheet
  opens, when a search within chosen libraries starts, and whenever the database stops listing
  a chosen library. The database decides what is *shown*, at once. It never decides what is
  *stored*: it is emptied at sign-out and is empty before the first sync after sign-in, and
  neither means that anyone stopped sharing. A partner is removed from a stored choice, with a
  "no longer shared" notice, only when the server itself says the share has ended
  (`LibraryDirectory.confirmed`). So a choice survives signing out and in again.
- **Nothing before the choice is known.** Until the stored choice has been read at launch (a few
  milliseconds), scoped screens show nothing rather than everything. The one exception is what
  only ever belongs to the user's own library (the memories row): it is shown until the stored
  choice is known to leave the own library out, so that an unrestricted app never flickers.
- **Owners are always explicit.** The database also still holds the assets of people who used to
  share (Immich removes the partner, not their assets, from the device) and of other members of
  shared albums. Every query the fork adds therefore names the allowed owners; none relies on
  "whatever is in the table".
- **Former partners.** As soon as the app learns that a share ended (from the sync, or from asking
  the server when a sheet opens or a restricted search starts), that owner is no longer in any
  list of allowed owners. One upstream screen had no owner condition at all (the photos of one
  place); it now goes through the fork's query in every case.
- **Ownership is never guessed.** It is the owner ID the server sent with the asset. A photo that
  only exists on the device has no owner on the server and gets no badge.

## Persistence

`Application Support/skylab/library_scope.json`, version 2, one entry per server URL and user ID:

```json
{"version": 2, "accounts": {"https://photos.example|<user id>": {
  "global": {"mode": "custom", "ownerIds": ["<partner id>"]},
  "search": {"mode": "all"},
  "ownerBadges": false
}}}
```

`search` is absent while the search follows the app; `ownerBadges` is absent while it is on.
Release 001 stored one bare scope per account, which was the search screen's choice. It is read as
that account's search choice (`search`), so a search that was limited to a partner still is, and
the rest of the app starts with *All libraries*. Nothing is reset, and the file is rewritten in the
new shape the next time a choice is saved.

Signing out and in, switching account or server, and restarting each read the entry of the account
that is signed in. Offline, the choices and every screen that reads the database work as usual;
only the check with the server for ended shares waits for the next connection.

## Where the code is

| What | Where |
|---|---|
| Rules (pure, fully unit tested) | `mobile/lib/skylab/partner_search/library_scope.model.dart` |
| Storage and migration | `…/library_scope_store.dart` |
| State (app-wide, search, editing) | `…/library_scope.provider.dart` |
| Sheet, chip, app-bar button | `…/widgets/library_scope_picker.dart` |
| What each scoped screen shows | `mobile/lib/skylab/library/scoped_screens.dart` |
| "Showing: …" line, owner badge | `mobile/lib/skylab/library/widgets/` |
| Database queries | `mobile/lib/skylab/search/local_search.repository.dart` |

The hooks in upstream screens are one to five lines each, marked `SKYLAB(SL-002)` and listed in
`skylab/upstream/hooks.txt`.

## How it was tested

- `mobile/test/skylab/partner_search/` (rules, storage and its migration from release 001, state,
  sheet) and `mobile/test/skylab/library/` (what each scoped screen asks the database for, the
  "Showing" line, the owner badge). The database tests in `mobile/test/skylab/search/` keep a
  former partner and a stranger from a shared album in the data and check that neither ever
  appears.
- `mobile/integration_test/skylab/features_ui_test.dart`, on a simulator against the test server:
  the app is limited to one partner through the sheet; the timeline then holds exactly that
  partner's assets, compared by ID with what the server says, the viewer pages through them only,
  search follows the choice, search with its own choice leaves the timeline alone, and the stored
  choices survive a restart.
- `signout_ui_test.dart`: the app is limited to one partner, signed out through the profile
  dialog and signed in again. The stored choice is the same afterwards, the server confirms the
  partner, and the timeline never holds anything but that library.
- `regression_ui_test.dart` checks that an unrestricted app behaves as before on the screens the
  fork did not change, and `partner_search_ui_test.dart` that SL-001 still works.
- With all libraries shown, the fork's parts of the timeline (the hook, the "Showing" line, the
  app-bar button) do not react to changes of the partner list at all. That is tested, because
  the partner list changes exactly when the database is emptied at sign-out, and a timeline
  rebuilt at that moment asks for assets that are gone (a race in upstream's timeline that the
  fork must not trigger).
- Sign-out itself: when it begins, the timelines the fork wraps are taken off the screen for
  its duration (`skylabBeforeSignOut`, one hook in upstream's `auth.provider.dart`), so nothing
  is left to ask for deleted assets, whatever the choice of libraries.

## Limits (stated plainly)

1. **Memories and favourites are all-or-nothing** for the own library, for the reasons above.
2. **People in partner libraries** depend on what the server shares about faces.
3. **Smart search and text recognition skip partners hidden from the timeline** (server rule).
4. **The map's time and favourite filters are upstream's** and apply on top of the chosen
   libraries; a partner's asset is never a favourite, so "favourites only" on the map shows the
   own library's favourites.
5. **Assets of a former partner stay in the app's database** until the app's data is reset. They
   are not shown anywhere, but they are not erased: removing them safely is the sync's job, and
   the sync protocol of v3.4.2 does not ask for it.
