# SL-007: View in timeline

Release 4.0.1-005. A photograph or video that is open in the viewer, from a search, a saved
search, an album, a person, the map or anywhere else, can be shown where it lies among
everything taken around the same time: *View in timeline* in the viewer's menu. That very asset
comes into view, in the middle of the screen where the timeline allows, and its thumbnail is
ringed for three seconds. Going back returns to the screen the asset was opened from, as it was.

Nothing was measured on an iPad or an iPhone. Every time below is from a debug build on a
simulator or from the Mac's SQLite: they say what the feature costs next to the rest of the app
and that it does not grow with the library.

## What upstream had

The viewer's menu of Immich v4.0.1 has the item already, in the mobile app and on the web.

| | Web (v4.0.1) | Mobile (v4.0.1) | SkyLab Photos |
|---|---|---|---|
| Goes to | `/photos?at=<asset>`: the asset in the timeline | The Photos tab, at the header of the asset's day | The asset itself, ringed, in the middle of the screen |
| Offered for | Own assets, not locked, archived or in the bin | Own assets, not from the main timeline, the bin, the archive, the locked folder or a device album | Any asset with a place in a timeline, a partner's included; not in the bin, the archive and the locked folder |
| Way back | The browser's | None: switching tabs closes the viewer and every page above the tabs | The screen the asset was opened from, as it was |
| A stack | Its primary asset | The day of the asset | The stack's tile (its primary asset), and a note saying so |
| A partner's asset | Not offered | Not offered | The app's timeline when the partner is in it, else that partner's library for the occasion |

What was reused: the menu item and its label (`ActionButtonType.viewInTimeline`), upstream's
`Timeline` widget and `TimelineService` for every timeline shown, the arithmetic that says where
a row lies (`_getAssetRowPosition`), and SL-006's pages by day. What upstream's mobile app could
not do was position on one asset: `ScrollToDateEvent` finds the first segment of a day and
animates to its header, and `TimelineService.getIndex` only looks in the 1,024 assets it has in
memory, by a hero tag that is not the same for one asset in a search result and in the timeline.
A deep link (`immich://asset?id=`) opens the viewer on a timeline of that one asset.

## Which timeline

No timeline is made for this feature. The asset is shown in one the app already has:

| The asset belongs to | And the app shows | Timeline | Says so |
|---|---|---|---|
| The user, or a partner among the libraries the app shows | – | The app's main timeline, as it is (SL-002's choice of libraries included) | – |
| A partner who shares outside the timeline | all libraries | That partner's library alone, for as long as the page is open | "Casey's library, for this photo or video. The libraries chosen for the app have not changed." |
| A partner who is not among the chosen libraries | chosen libraries | The same | The same |
| The user | partner libraries only | The user's own library alone | "Your own library, for this photo or video. …" |
| A photograph that is on the device only | the user's library | The app's main timeline | – |

The choice of libraries for the app (`library_scope.json`) is never written, and nothing is sent
to the server: "show in timeline" for a partner is the user's setting on the server and stays as
it is. The line that says whose library this is stands above the timeline, not in it, so that it
stays in view wherever the asset lies.

A partner is one for as long as the list of partners says so (`LibraryDirectory`, the list that
decides what the app shows anywhere). When the partner stops sharing while the page is open the
timeline empties and the line says "This library is no longer shared with you". Without a list
at all, nothing of anybody else is shown.

## What has no place in a timeline

The item is offered wherever an asset with a place can be opened. An asset that turns out to
have none is explained in a dialog, and the viewer stays as it was. Nothing is unarchived,
unlocked, restored or changed to give it one.

| The asset | Said |
|---|---|
| is in the archive | "It is in the archive. Archived photos and videos are not shown in a timeline." |
| is in the locked folder, or the bin | the same, for each |
| is hidden by the server (the moving half of a live photo) | "It is hidden by the server …" |
| belongs to somebody who shares no library (seen through a shared album) | "It belongs to Evan, who does not share their library with you. You can see it because it is in a shared album, and Immich has no timeline for it." Nothing of it is looked up. |
| is not in the app's copy of the library | One sync with the server, under a dialog that can be cancelled, at most 20 seconds; then once more. Still not there: "It has not reached this device's copy of the library. …" |
| is on the device only, in Browse-only mode | "… In Browse-only mode the photos and videos of the device are not shown." |
| has no date from the server | "The server has given it no date to show it under." |

An asset behind another in a stack is shown as its stack: the tile of the stack's primary asset,
at the primary's date, with a note ("It is part of a stack. The stack is marked."). A stack whose
primary asset is itself behind another stack (a state a sync can leave for a moment) is given no
place rather than a wrong one.

The item is not in the menu in the bin, the archive and the locked folder: nothing there has a
place, and upstream and the web leave it out there too.

## How the asset is found

1. **Where it lies** is read from the app's database: the asset's row and, for a stack, the row
   of the stack's primary asset, both by their IDs (`searchPlacementSql`), with the owners named
   as every query of the fork names them. It gives the owner, the state, the day the timeline
   shows it under (`group_date`, the local date where it was taken, not the day of its instant)
   and what the timeline orders by within a day (`created_at`). 0.2 ms on the Mac; 1 to 25 ms in
   the simulator while a first sync was still writing.
2. **Its position** is the number of assets in the days before its day, which the timeline knows
   (its buckets; a sum), plus its place in its day. The day is read from the timeline's own
   pages, which for the main timeline are the assets of those days from the index (SL-006), and
   the asset is picked out by its ID. Nothing before the day is read and nothing is scrolled
   through. One page for a day of ordinary size.
3. **A very large day** (more than 4,096 assets: an import under one date, or a month of a
   timeline grouped by month) is narrowed down by halving on the instant first. Within a month
   the order is by day and then by instant, and the day is a local date, so an asset can stand
   before one with a later instant, never by more than 26 hours: within that margin the search
   reads outwards page by page instead of trusting the instant. Assets that share an instant
   (a burst, files without a date of their own) are told apart by ID.
4. **The grid jumps** there (no scrolling through what lies between), with the asset's row in
   the middle of what is visible, clamped at the ends of the timeline.
5. **The tile is ringed** for 3.2 seconds: a line in the theme's colour inside a light one, so
   that it shows on any picture, beating gently, and standing still when the system asks for
   reduced motion. Nothing is selected, opened or changed.

The timeline's read of the day is also the part of the timeline that is then shown: the grid
needs no second read. A timeline that a sync changes under the search is read again, up to four
times. A day the timeline has without the asset (a photograph of the device in an album that is
not backed up, an asset archived a moment ago) is shown without a mark, with a note that says so.

## The way there and the way back

From a timeline that is chronological already (the main timeline, or one this feature opened)
the viewer closes onto the asset: the timeline below jumps to it and marks it.

From anywhere else the viewer closes and the timeline opens as a page on top of the screen the
asset was opened from. That screen stays as it is below: its search is not run again, its
results, filters, relevance setting, order and scroll position are what they were. Going back
returns to it, with the asset that was looked at ringed there for two seconds.

The viewer is closed rather than kept below the timeline, for two reasons. A page pushed above a
page that is leaving belongs to it and leaves with it, so the timeline is pushed once the viewer
is gone (0.3 s). And the app has one "current asset" for all viewers: as upstream's code reads, a
viewer left below a second one answers any timeline's reload by making its own asset the current
one, which the menu of the viewer on screen would then act on. That was read in the code, not
reproduced.

## Performance

What is asked of the database for one "View in timeline": two rows by ID, the buckets of the
timeline that is opened (as for any timeline: 0.03 to 0.1 s for 130,000 to 340,000 assets), and
one page of the asset's day. No request is sent to the server; the thumbnails of the screen that
is shown are loaded as for any timeline.

**The app's database on the Mac** (`test/skylab/locate/locate_large_library_test.dart`; three
owners, eleven years, median of five runs, each from another part of the library):

| 160,000 records (137,360 shown) | Where it lies | Its position | Pages read |
|---|---|---|---|
| The newest, a middle, the oldest asset, by day | 0.2 ms | 1 to 15 ms | 1 |
| One of an import of 6,000 under one date | 0.2 ms | 44 ms | 3 |
| One of 300 at one instant | 0.2 ms | 9 ms | 1 |
| The same assets, timeline grouped by month | 0.2 ms | 5 to 46 ms | 1 to 3 |
| In the month that holds the import of 6,000 | 0.2 ms | 33 to 126 ms | 2 to 8 |
| A partner's library of 19,623 | 0.2 ms | 1 to 9 ms | 1 |

With 410,000 records (343,398 shown; `SKYLAB_BENCH=1`) the same rows read 0.2 ms, 1 to 9 ms and
one page; 42 to 46 ms for the import; 133 ms at most by month. What is read does not grow with
the library or with what lies before the asset.

**The real app on a simulator** (debug build; from the tap on the menu item until the asset is
ringed on screen, which includes the 0.3 s in which the viewer closes):

| Opened from (test server, 1,329 assets) | iPhone 17 | iPad Pro 13-inch |
|---|---|---|
| The main timeline (the viewer closes onto it) | 0.35 to 0.37 s | 0.36 s |
| An album | 0.56 to 0.75 s | 0.87 s |
| An album, a partner's asset | 0.48 to 0.70 s | 0.56 s |
| A partner outside the choice of libraries | 0.48 to 0.52 s | 0.51 s |
| The library of a partner outside the timeline | 0.47 to 0.50 s | 0.46 s |
| A contextual search | 0.51 to 0.62 s | 0.54 s |
| The search with relevance, videos only, longest first | 0.47 to 0.58 s | 0.48 s |
| That search as a smart collection | 0.47 s | 0.51 s |
| View similar photos | 0.46 s | 0.45 s |
| An asset of somebody who shares no library (explained) | 0.04 to 0.07 s | 0.04 s |

| Large library, iPad Pro 13-inch simulator | 150,000 (131,640 in the timeline) | 250,000 (219,215) |
|---|---|---|
| Newest, a quarter, middle, three quarters, oldest | 0.61 to 0.75 s | 0.56 to 0.73 s |
| A partner outside the timeline: newest, middle, oldest | 0.52 to 0.61 s | 0.45 to 0.59 s |
| Where it lies (database) | 1 to 25 ms | 1 to 10 ms |
| The opened timeline's days and the asset's position | 57 to 161 ms | 35 to 192 ms |
| Pages of the timeline read | 1 each | 1 each |
| Requests besides thumbnails | none of its own (the first sync was still running) | the same |
| Memory of the process | 941 MB before the first, 548 MB at the end | 778 MB, 634 MB |

Upstream's own item was not timed next to it (that needs a second checkout, which this Mac's
disk has no room for): it sends no query either, animates for half a second to the day's header,
and leaves the asset to be found by eye.

## Code

| File | Holds |
|---|---|
| `mobile/lib/skylab/locate/locate_model.dart` | The key an asset is known by, what the database holds about it, the rules for which timeline shows it and why some have none (plain values) |
| `locate_search.dart` | The position of an asset in a timeline, from its buckets and its own pages |
| `locate_providers.dart` | What the app shows now, the resolver, and the timelines for the occasion |
| `locate_binding.dart` | The part a `Timeline` widget's state holds: takes a request, finds, jumps, marks |
| `locate_highlight.dart` | The mark and the ring on the tile |
| `locate_action.dart` | The menu item: resolve, explain or go, close the viewer, open the page, mark on the way back |
| `widgets/locate_timeline.page.dart` | The page: upstream's `Timeline` over the chosen timeline, the line that says whose it is |
| `mobile/lib/skylab/search/local_search.*` | `placements` and `devicePlacement`: the two lookups |

Hooks in upstream files (`SKYLAB(SL-007)`):

| File | Hook |
|---|---|
| `mobile/lib/utils/action_button.utils.dart` | When the item is offered, its icon, what it does |
| `mobile/lib/presentation/widgets/timeline/timeline.widget.dart` | The locator, made with the state and disposed with it |
| `mobile/lib/presentation/widgets/images/thumbnail_tile.widget.dart` | The ring, next to the owner badge |
| `mobile/lib/presentation/widgets/memory/memory_bottom_info.widget.dart` | The memory viewer's "View in timeline" button does the same |

## Tests

| Test | What it covers |
|---|---|
| `test/skylab/locate/locate_model_test.dart` (19) | Which timeline, every reason for none, stacks, photographs of the device, the key |
| `locate_search_test.dart` (13) | The bucket of a day; one page for an ordinary day; assets sharing an instant; days of 3,000, 20,000 and 5,000 at one instant; a month across the date line; given up; a timeline that changes |
| `locate_database_test.dart` (14) | The lookups against a real database (owners, stacks, states, the day shown under, the plan reads by ID); every asset of a library found at the position its timeline has it at: upstream's main timeline by day and by month, a partner's library, the fork's timeline of partner libraries, photographs of the device |
| `locate_large_library_test.dart` (4) | 160,000 records (410,000 with `SKYLAB_BENCH=1`): position right, pages and assets read bounded, times printed |
| `locate_widgets_test.dart` (24) | Upstream's `Timeline` jumping and marking (phone and tablet sizes, both ends, reduced motion, a timeline that goes away); the action from an open asset: the app's timeline, a partner in and outside it, a partner who stops sharing, the app limited to a partner, a stranger, archived, locked, hidden, a stack, the one sync and its cancelling, back at once; the menu item |
| `integration_test/skylab/locate_ui_test.dart` | The real app on a simulator against the test server, on a phone and a tablet: ten kinds of screen an asset is opened from (see the table above), the way back, the choice of libraries untouched |
| `integration_test/skylab/locate_big_ui_test.dart` (`skylab/test-env/big-locate.sh`) | The real app with 150,000 and 250,000 assets: newest to oldest, and a partner outside the timeline |

## Limits

1. **Nothing was measured on a device.** A release build on an iPad or iPhone will show other
   times; the claim that stands is that the work is a few reads by ID and one page.
2. **The details panel has no shortcut.** The brief made it optional. The date row there is
   upstream's and a tap on it already edits the date; a second control in that row is a change
   to upstream's panel that deserves a look of its own.
3. **Not every screen was driven on the simulator.** The viewer is one and the same for
   favourites, people, places, the map and memories, and the menu item is offered there by the
   same rule (tested); the simulator test opens assets from the ten kinds of screen listed
   above. The memory viewer has a button of its own, which now does the same; the test server
   has no memory to open, so that button was not pressed in a test.
4. **Landscape was laid out in widget tests** (1366 by 1024), not turned on a simulator.
5. **The viewer is closed.** Going back leads to the screen the asset was opened from, with the
   asset marked, not to the viewer on that asset (see "The way there and the way back").
6. **A photograph of the device that the timeline leaves out** (its album is not backed up, or
   is excluded) is not found in the timeline: its day is shown, with a note.
7. **A timeline for the occasion shows a partner's assets on the server.** Upstream's own page
   of a partner's library does too.
8. **In a debug build** a page pushed from the Search tab can meet upstream's assertion about
   two tabs giving one thumbnail the same hero tag (CLAUDE.md). A release build has no such
   assertion; the simulator test notes it and goes on.
9. **Upstream's own "View in timeline" was not timed** next to this one.
