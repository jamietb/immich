// SL-002, SL-003 and SL-004 on a simulator or device: the real app, signed in to the
// disposable Immich v3.4.2 server in `skylab/test-env`, with the richer data set of
// `seed_extras.py`.
//
//   python3 ../skylab/test-env/expectations.py && python3 ../skylab/test-env/e2e-defines.py > …
//   flutter test integration_test/skylab/features_ui_test.dart -d <simulator> \
//     --dart-define-from-file=<file made by skylab/test-env/e2e-defines.py>
//
// What the app finds is compared with `expectations.json`, which a separate Python script
// computes from the server's own data without looking at the app. Assets are compared by
// ID and owner ID, never by how the screen looks.

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/store.model.dart';
// ignore: library_prefixes
import 'package:immich_mobile/entities/store.entity.dart' as dbStore;
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/presentation/pages/dev/main_timeline.page.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/presentation/widgets/asset_viewer/asset_viewer.page.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail_tile.widget.dart';
import 'package:immich_mobile/providers/api.provider.dart';
import 'package:immich_mobile/providers/asset_viewer/asset_viewer.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collection.page.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_store.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/skylab/search/widgets/active_filter_chips.dart';
import 'package:immich_mobile/widgets/common/search_field.dart';
import 'package:path_provider/path_provider.dart';

import '../test_utils/general_helper.dart';
import 'skylab_app.dart';

const _expectationsPath = String.fromEnvironment('SKYLAB_E2E_EXPECTATIONS');
const _timelineCount = int.fromEnvironment('SKYLAB_E2E_TIMELINE_COUNT');

const _keptCollection = 'Kept across a restart';

NumRange _range(Object? json) {
  final range = json! as Map;
  if (range.containsKey('equals')) {
    final value = (range['equals'] as num).toDouble();
    return NumRange(min: value, max: value);
  }
  return NumRange(min: (range['min'] as num?)?.toDouble(), max: (range['max'] as num?)?.toDouble());
}

DateTime _day(String text) => DateTime.parse('${text}T00:00:00Z');

/// Turns one filter of `expectations.json` into the app's own query, or returns
/// null for a condition the app does not offer in that form.
SkylabQuery? _translate(Map<String, dynamic> filter, {required String scope, required DateTime today}) {
  if (scope == 'trash') {
    return null;
  }
  var base = emptySearchFilter();
  var advanced = AdvancedCriteria.none;
  if (scope == 'archive') {
    base = base.copyWith(display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: true, isFavorite: false));
  }

  AdvancedCriteria media(MediaCriteria Function(MediaCriteria media) change) =>
      advanced.copyWith(media: change(advanced.media));
  AdvancedCriteria camera(CameraCriteria Function(CameraCriteria camera) change) =>
      advanced.copyWith(camera: change(advanced.camera));
  AdvancedCriteria location(LocationCriteria Function(LocationCriteria location) change) =>
      advanced.copyWith(location: change(advanced.location));
  AdvancedCriteria organisation(OrganisationCriteria Function(OrganisationCriteria organisation) change) =>
      advanced.copyWith(organisation: change(advanced.organisation));
  AdvancedCriteria taken(DateCriterion criterion) => advanced.copyWith(
    dates: [
      ...advanced.dates,
      DateFilter(criterion: criterion),
    ],
  );
  String text(Object? json) => (json! as Map)['equals'] as String;

  for (final MapEntry(:key, :value) in filter.entries) {
    switch (key) {
      case 'type':
        advanced = media((m) => m.copyWith(kinds: {value == 'VIDEO' ? MediaKind.video : MediaKind.photo}));
      case 'extensionIn':
        advanced = media((m) => m.copyWith(extensions: (value as List).cast<String>().toSet()));
      case 'megapixels':
        advanced = media((m) => m.copyWith(megapixels: _range(value)));
      case 'width':
        advanced = media((m) => m.copyWith(width: _range(value)));
      case 'height':
        advanced = media((m) => m.copyWith(height: _range(value)));
      case 'orientation':
        advanced = media((m) => m.copyWith(orientations: {PictureOrientation.values.byName(value as String)}));
      case 'aspectRatio':
        final ratio = (value['value'] as num).toDouble();
        final tolerance = (value['tolerance'] as num).toDouble();
        advanced = media(
          (m) => m.copyWith(
            aspectRatio: NumRange(min: ratio - tolerance, max: ratio + tolerance),
          ),
        );
      case 'fileSizeBytes':
        advanced = media((m) => m.copyWith(fileSize: _range(value)));
      case 'durationSeconds':
        advanced = media((m) => m.copyWith(duration: _range(value)));
      case 'make':
        advanced = camera((c) => c.copyWith(makes: {text(value)}));
      case 'model':
        advanced = camera((c) => c.copyWith(models: {text(value)}));
      case 'lensModel':
        advanced = camera((c) => c.copyWith(lenses: {text(value)}));
      case 'iso':
        advanced = camera((c) => c.copyWith(iso: _range(value)));
      case 'fNumber':
        advanced = camera((c) => c.copyWith(aperture: _range(value)));
      case 'focalLength':
        advanced = camera((c) => c.copyWith(focalLength: _range(value)));
      case 'exposureSeconds':
        advanced = camera((c) => c.copyWith(exposure: _range(value)));
      case 'hasCamera':
        advanced = camera((c) => c.copyWith(hasCameraInfo: () => value as bool));
      case 'city':
        advanced = location((l) => l.copyWith(cities: {text(value)}));
      case 'state':
        advanced = location((l) => l.copyWith(states: {text(value)}));
      case 'country':
        advanced = location((l) => l.copyWith(countries: {text(value)}));
      case 'hasGps':
        advanced = location((l) => l.copyWith(hasGps: () => value as bool));
      case 'withinKm':
        advanced = location(
          (l) => l.copyWith(
            near: () => GeoRadius(
              latitude: (value['latitude'] as num).toDouble(),
              longitude: (value['longitude'] as num).toDouble(),
              kilometres: (value['radiusKm'] as num).toDouble(),
            ),
          ),
        );
      case 'takenYear':
        advanced = taken(CalendarDates(years: [value as int]));
      case 'takenMonth':
        advanced = taken(CalendarDates(months: [value as int]));
      case 'takenBeforeYear':
        advanced = taken(FixedDates(end: DateTime.utc((value as int) - 1, 12, 31)));
      case 'takenWithinDays':
        // "today - N days <= taken date <= today": N + 1 calendar days, both ends included.
        advanced = taken(
          FixedDates(
            start: today.subtract(Duration(days: value as int)),
            end: today,
          ),
        );
      case 'onThisDay':
        advanced = taken(const OnThisDay());
      case 'uploadedOnOrAfter':
        advanced = advanced.copyWith(
          dates: [
            ...advanced.dates,
            DateFilter(
              field: DateField.uploaded,
              criterion: FixedDates(start: _day(value as String)),
            ),
          ],
        );
      case 'isFavorite':
        advanced = organisation((o) => o.copyWith(favourite: () => value as bool));
      case 'inAnyAlbum':
        advanced = organisation((o) => o.copyWith(inAnyAlbum: () => value as bool));
      case 'inAlbum':
        advanced = organisation(
          (o) => o.copyWith(
            albumsAny: [NamedRef(id: value['id'] as String, name: value['name'] as String)],
          ),
        );
      case 'isStacked':
        advanced = organisation((o) => o.copyWith(stacked: () => value as bool));
      case 'hasDescription':
        advanced = organisation((o) => o.copyWith(hasDescription: () => value as bool));
      case 'rating':
        advanced = organisation((o) => o.copyWith(rating: _range(value)));
      case 'descriptionContains':
        base = base.copyWith(description: value as String);
      case 'fileNameContains':
        base = base.copyWith(filename: value as String);
      case 'likelyScreenshot':
        advanced = media((m) => m.copyWith(screenshot: () => value as bool));
      case 'isLivePhoto':
        advanced = media((m) => m.copyWith(livePhoto: () => value as bool));
      case 'isEdited':
        advanced = media((m) => m.copyWith(edited: () => value as bool));
      case 'not':
        final inner = (value as Map).cast<String, dynamic>();
        if (inner.length != 1) {
          return null;
        }
        final innerValue = inner.values.single;
        switch (inner.keys.single) {
          case 'likelyScreenshot':
            advanced = media((m) => m.copyWith(screenshot: () => !(innerValue as bool)));
          case 'inAlbum':
            advanced = organisation(
              (o) => o.copyWith(
                albumsNone: [NamedRef(id: innerValue['id'] as String, name: innerValue['name'] as String)],
              ),
            );
          case 'fileNameContains':
            // The app's exclusion looks at the file name and the description; the test data
            // has no description with this word, so the two mean the same here.
            advanced = advanced.copyWith(keywords: KeywordCriteria(exclude: [innerValue as String]));
          default:
            return null;
        }
      default:
        return null;
    }
  }
  return SkylabQuery(base: base, advanced: advanced);
}

Future<Set<String>> _allIds(LocalAssetSearch search, LocalSearchRequest request) async {
  final ids = <String>{};
  for (var offset = 0; ; offset += 500) {
    final page = await search.page(request, offset: offset, limit: 500);
    ids.addAll(page.map((asset) => asset.id));
    if (page.length < 500) {
      return ids;
    }
  }
}

Finder _tab(IconData icon) => find.descendant(of: find.byType(NavigationBar), matching: find.byIcon(icon));

/// Removes what an earlier run stored, so every run starts with the defaults.
Future<void> _forgetStoredChoices() async {
  final directory = Directory('${(await getApplicationSupportDirectory()).path}/skylab');
  if (directory.existsSync()) {
    directory.deleteSync(recursive: true);
  }
}

void main() async {
  await ImmichTestHelper.initialize();

  testWidgets(
    'library choice, advanced filters and smart collections on a real v3.4.2 server',
    semanticsEnabled: false,
    (tester) async {
      expect(_expectationsPath, isNotEmpty, reason: 'run with --dart-define-from-file (see the header of this file)');
      final expectations = (jsonDecode(File(_expectationsPath).readAsStringSync()) as Map).cast<String, dynamic>();
      expect(expectations['problems'], isEmpty, reason: 'expectations.py reported problems; do not test against them');
      final owners = (expectations['owners'] as Map).cast<String, String>();
      final facts = (expectations['assets'] as Map).cast<String, dynamic>();
      final cases = (expectations['cases'] as List).cast<Map<String, dynamic>>();
      final today = _day(expectations['today'] as String);
      final ownerId = owners['owner']!;
      final alexId = owners['alex']!;
      final blakeId = owners['blake']!;
      final caseyId = owners['casey']!;

      Map<String, dynamic> caseNamed(String name) => cases.firstWhere((c) => c['name'] == name);
      Set<String> expectedOf(String name) => (caseNamed(name)['expectedIds'] as List).cast<String>().toSet();
      bool inTimeline(Map fact) => (fact['derived'] as Map)['timelineVisible'] == true;

      await _forgetStoredChoices();
      await loadApp(tester);
      await signIn(tester);

      final root = ProviderScope.containerOf(tester.element(find.byType(MainTimelinePage)));
      final search = root.read(skylabLocalSearchProvider);
      final prefs = root.read(skylabLibraryPrefsProvider.notifier);
      int timelineTotal() => root.read(timelineServiceProvider).totalAssets;

      // --- The first sync: the app's database holds what the server has ------------------------------
      await waitFor(
        tester,
        () => timelineTotal() == _timelineCount,
        () => 'the timeline to hold $_timelineCount assets (it holds ${timelineTotal()})',
        seconds: 300,
      );
      await root.read(skylabLibraryDirectoryProvider.notifier).refresh();
      await waitFor(
        tester,
        () => (root.read(skylabLibraryDirectoryProvider)?.partners.length ?? 0) >= 3,
        'the partner list',
        seconds: 120,
      );
      final now = today.add(const Duration(hours: 12));
      LocalSearchRequest request(SkylabQuery query, Iterable<String> ownerIds) =>
          LocalSearchRequest(query: query, ownerIds: ownerIds.toSet(), currentUserId: ownerId, now: now);

      // EXIF, albums and stacks arrive after the assets. Wait for a case that needs each of them.
      for (final gate in ['make-apple/timeline', 'in-any-album/owner+alex', 'stacked/owner', 'make-canon/casey']) {
        final gateCase = caseNamed(gate);
        final query = _translate(
          (gateCase['filter'] as Map).cast<String, dynamic>(),
          scope: gateCase['scope'] as String,
          today: today,
        )!;
        final ids = (gateCase['ownerIds'] as List).cast<String>();
        var found = -1;
        await waitFor(
          tester,
          () {
            unawaited(search.count(request(query, ids)).then((count) => found = count));
            return found == gateCase['expectedCount'];
          },
          () => 'the sync to finish ($gate: ${gateCase['expectedCount']} expected, $found found)',
          seconds: 300,
        );
      }

      // --- SL-004: every ground-truth case, answered by the app's database -----------------------------
      final mismatches = <String>[];
      final skipped = <String>{};
      var checked = 0;
      for (final testCase in cases) {
        final name = testCase['name'] as String;
        final query = _translate(
          (testCase['filter'] as Map).cast<String, dynamic>(),
          scope: testCase['scope'] as String,
          today: today,
        );
        if (query == null) {
          skipped.add(testCase['case'] as String);
          continue;
        }
        final ownerIds = (testCase['ownerIds'] as List).cast<String>();
        final expected = (testCase['expectedIds'] as List).cast<String>().toSet();
        final found = await _allIds(search, request(query, ownerIds));
        final count = await search.count(request(query, ownerIds));
        checked++;

        final strangers = found.where((id) => !ownerIds.contains(facts[id]?['ownerId'])).toList();
        if (strangers.isNotEmpty) {
          mismatches.add('$name: ${strangers.length} results belong to an owner that was not asked for');
        }
        if (count != found.length) {
          mismatches.add('$name: count() says $count, the pages hold ${found.length}');
        }
        if (!setEquals(found, expected)) {
          String names(Iterable<String> ids) =>
              ids.take(4).map((id) => facts[id]?['originalFileName'] ?? id).join(', ');
          final missing = expected.difference(found);
          final extra = found.difference(expected);
          mismatches.add(
            '$name: expected ${expected.length}, found ${found.length}; '
            'missing ${missing.length} (${names(missing)}); unexpected ${extra.length} (${names(extra)})',
          );
        }
      }
      // ignore: avoid_print
      print('SKYLAB_CASES checked=$checked skipped=${skipped.toList()..sort()} mismatches=${mismatches.length}');
      expect(mismatches, isEmpty, reason: mismatches.join('\n'));
      expect(checked, greaterThan(300));
      expect(skipped, {'trashed'}, reason: 'only the trash has no counterpart in the app search');

      // --- SL-002: the app shows one partner library and nothing else ---------------------------------
      await tapWhenReady(tester, find.byKey(const Key('skylab_app_scope_button')));
      await waitForFinder(tester, find.byKey(const Key('skylab_scope_apply')));
      await checkpoint(tester, '40-app-libraries');
      await tapWhenReady(tester, find.byKey(const Key('skylab_scope_own_library')));
      await tapWhenReady(tester, find.byKey(Key('skylab_scope_partner_$blakeId')));
      final alexTimeline = expectedOf('all/alex');
      await tapAndTime(
        tester,
        find.byKey(const Key('skylab_scope_apply')),
        'timeline_limited_to_one_partner',
        () =>
            setEquals(root.read(skylabGlobalScopeProvider).ownerIds, {alexId}) &&
            timelineTotal() == alexTimeline.length &&
            tester.any(find.byKey(const Key('skylab_app_scope_notice'))),
      );
      await waitFor(
        tester,
        () => setEquals(root.read(skylabGlobalScopeProvider).ownerIds, {alexId}),
        'the app-wide choice to be the one partner',
      );

      await waitFor(
        tester,
        () => timelineTotal() == alexTimeline.length,
        () => 'the timeline to hold the partner\'s ${alexTimeline.length} assets (it holds ${timelineTotal()})',
      );
      final shown = await root.read(timelineServiceProvider).loadAssets(0, alexTimeline.length);
      expect(shown.map((asset) => (asset as RemoteAsset).ownerId).toSet(), {alexId});
      expect(shown.map((asset) => (asset as RemoteAsset).id).toSet(), alexTimeline);
      await waitForFinder(tester, find.byKey(const Key('skylab_app_scope_notice')));
      await waitFor(
        tester,
        () => tester.widgetList<ThumbnailTile>(find.byType(ThumbnailTile)).isNotEmpty,
        'the partner\'s thumbnails',
      );
      expect(
        tester
            .widgetList<ThumbnailTile>(find.byType(ThumbnailTile))
            .map((tile) => tile.asset)
            .whereType<RemoteAsset>()
            .map((asset) => asset.ownerId)
            .toSet(),
        {alexId},
      );
      // Other people's photos carry the owner badge.
      expect(find.byKey(const Key('skylab_owner_badge')), findsWidgets);
      await checkpoint(tester, '41-timeline-one-partner');

      // The viewer pages through the same list, so it cannot leave the chosen library.
      RemoteAsset? viewed() => root.read(assetViewerProvider).currentAsset as RemoteAsset?;
      await tapWhenReady(tester, find.byType(ThumbnailTile).first);
      await waitForFinder(tester, find.byType(AssetViewerPage));
      await waitFor(tester, () => viewed() != null, 'the viewer to show an asset');
      final firstViewed = viewed()!;
      expect(firstViewed.ownerId, alexId);
      await tester.pump(const Duration(seconds: 1));
      await tester.timedDrag(find.byType(AssetViewerPage), const Offset(-320, 0), const Duration(milliseconds: 250));
      await waitFor(tester, () => viewed() != null && viewed()!.id != firstViewed.id, 'the viewer to move on');
      expect(viewed()!.ownerId, alexId);
      await tester.pump(const Duration(milliseconds: 600));
      await tapWhenReady(
        tester,
        find.descendant(of: find.byType(AssetViewerPage), matching: find.byIcon(Icons.arrow_back_rounded)),
      );
      await waitForGone(tester, find.byType(AssetViewerPage));

      // --- Search follows the app-wide choice … --------------------------------------------------------
      await tapWhenReady(tester, _tab(Icons.search_rounded));
      await waitForFinder(tester, find.byKey(const Key('skylab_library_scope_chip')));

      List<RemoteAsset> results() => root.read(paginatedSearchProvider).assets.whereType<RemoteAsset>().toList();
      Future<void> searchSettled(String what) => waitFor(tester, () {
        final state = root.read(paginatedSearchProvider);
        return !state.isLoading && (state.assets.isNotEmpty || state.skylab.lastStop != null);
      }, what);
      Future<void> submit(String text) async {
        final field = tester.widget<SearchField>(find.byKey(const Key('search_text_field')));
        field.controller!.text = text;
        field.onSubmitted!(text);
        await tester.pump(const Duration(milliseconds: 300));
      }

      await tapWhenReady(tester, find.byIcon(Icons.more_vert_rounded));
      await tester.pump(const Duration(milliseconds: 600));
      await tapWhenReady(tester, find.byIcon(Icons.abc_rounded).last);
      await tester.pump(const Duration(milliseconds: 600));
      await submit('adv_');
      await searchSettled('the file name search in the partner library');
      expect(results().map((asset) => asset.id).toSet(), expectedOf('name-contains-adv/alex'));
      expect(results().map((asset) => asset.ownerId).toSet(), {alexId});
      expect(root.read(paginatedSearchProvider).skylab.local, isTrue);
      expect(root.read(paginatedSearchProvider).skylab.total, expectedOf('name-contains-adv/alex').length);
      await checkpoint(tester, '42-search-follows-app');

      // --- … until it gets a choice of its own, which leaves the rest of the app alone -----------------
      await tapWhenReady(tester, find.byKey(const Key('skylab_library_scope_chip')));
      await waitForFinder(tester, find.byKey(const Key('skylab_scope_follow_app')));
      await tapWhenReady(tester, find.byKey(const Key('skylab_scope_all_libraries')));
      await tapWhenReady(tester, find.byKey(const Key('skylab_scope_apply')));
      await waitFor(
        tester,
        () => root.read(skylabLibraryPrefsProvider).prefs.searchOverride == const LibraryScope.all(),
        'the search screen to get its own choice',
      );
      await waitFor(tester, () => results().any((asset) => asset.ownerId == ownerId), 'results from every library');
      await searchSettled('the file name search in all libraries');
      expect(results().map((asset) => asset.ownerId).toSet(), {ownerId, alexId, blakeId});
      expect(find.byKey(const Key('skylab_scope_search_only')), findsOneWidget);
      expect(root.read(skylabGlobalScopeProvider).ownerIds, {alexId}, reason: 'the app-wide choice must not move');
      expect(timelineTotal(), alexTimeline.length);
      await checkpoint(tester, '43-search-own-choice');

      await tapWhenReady(tester, find.byKey(const Key('skylab_scope_banner_reset')));
      await waitFor(
        tester,
        () => root.read(skylabLibraryPrefsProvider).prefs.searchOverride == null,
        'the search screen to follow the app again',
      );
      await waitFor(
        tester,
        () => results().isNotEmpty && results().every((asset) => asset.ownerId == alexId),
        'partner results',
      );

      // --- SL-004 through the sheet: videos of at least five seconds ------------------------------------
      await tapWhenReady(tester, find.byKey(const Key('skylab_advanced_chip')));
      await waitForFinder(tester, find.byKey(const Key('skylab_adv_apply')));
      final sheet = find
          .descendant(of: find.byKey(const Key('skylab_adv_scroll')), matching: find.byType(Scrollable))
          .first;
      Future<void> reveal(Finder finder) async {
        await tester.scrollUntilVisible(finder, 250, scrollable: sheet, maxScrolls: 60);
        await tester.pump(const Duration(milliseconds: 300));
      }

      await reveal(find.byKey(const Key('skylab_adv_section_mediaType')));
      await tapWhenReady(tester, find.byKey(const Key('skylab_adv_section_mediaType')));
      await reveal(find.byKey(const Key('skylab_adv_kind_video')));
      await tapWhenReady(tester, find.byKey(const Key('skylab_adv_kind_video')));
      await reveal(find.byKey(const Key('skylab_adv_section_video')));
      await tapWhenReady(tester, find.byKey(const Key('skylab_adv_section_video')));
      await reveal(find.byKey(const Key('skylab_adv_duration_min')));
      await tester.enterText(find.byKey(const Key('skylab_adv_duration_min')), '5');
      await tester.pump(const Duration(milliseconds: 300));
      await checkpoint(tester, '44-advanced-sheet');

      // Computed here from the server's facts: the partner's videos named adv_ that last five seconds or more.
      final longVideos = {
        for (final MapEntry(key: id, value: fact) in facts.entries)
          if (fact['ownerId'] == alexId &&
              inTimeline(fact as Map) &&
              fact['type'] == 'VIDEO' &&
              (fact['durationSeconds'] as num? ?? 0) >= 5 &&
              (fact['originalFileName'] as String).toLowerCase().contains('adv_'))
            id,
      };
      expect(longVideos, isNotEmpty);
      await tapAndTime(
        tester,
        find.byKey(const Key('skylab_adv_apply')),
        'advanced_filters_applied_to_results',
        () =>
            !root.read(paginatedSearchProvider).isLoading && setEquals(results().map((a) => a.id).toSet(), longVideos),
      );
      await waitFor(
        tester,
        () => root.read(skylabSearchExtrasProvider).criteria.media.kinds.contains(MediaKind.video),
        'the advanced filters to be applied',
      );
      expect(root.read(skylabSearchExtrasProvider).criteria.media.duration, const NumRange(min: 5));
      await waitFor(
        tester,
        () =>
            !root.read(paginatedSearchProvider).isLoading && setEquals(results().map((a) => a.id).toSet(), longVideos),
        () => 'the filtered results (${results().length} shown, ${longVideos.length} expected)',
      );
      expect(find.byKey(ActiveFilterChips.chipKey(const ActiveFilter(AdvancedFilterKey.duration))), findsOneWidget);
      await checkpoint(tester, '45-advanced-results');

      // --- SL-003: save the search; it follows the app's libraries ---------------------------------------
      await tapWhenReady(tester, find.byKey(const Key('skylab_search_save')));
      await waitForFinder(tester, find.byKey(const Key('skylab_collection_save_dialog')));
      await tester.enterText(find.byKey(const Key('skylab_collection_name_field')), 'Long partner videos');
      await tester.pump(const Duration(milliseconds: 300));
      await tapWhenReady(tester, find.byKey(const Key('skylab_collection_save_follow')));
      await checkpoint(tester, '46-save-search');
      await tapWhenReady(tester, find.byKey(const Key('skylab_collection_save')));
      await waitFor(
        tester,
        () => root.read(smartCollectionsProvider).collections.any((c) => c.name == 'Long partner videos'),
        'the smart collection to be saved',
      );
      final saved = root.read(smartCollectionsProvider).collections.singleWhere((c) => c.name == 'Long partner videos');
      expect(saved.libraries, const FollowAppLibraries());
      expect(saved.query.base.filename, 'adv_');
      expect(saved.query.advanced.media.kinds, {MediaKind.video});
      expect(saved.query.advanced.media.duration, const NumRange(min: 5));

      // It is listed above the albums, and opening it runs the saved search.
      await tapWhenReady(tester, _tab(Icons.photo_album_outlined));
      await waitForFinder(tester, find.byKey(Key('skylab_collection_card_${saved.id}')));
      await checkpoint(tester, '47-albums-with-collections');
      List<RemoteAsset> collectionResults() => root.read(smartCollectionResultsProvider(saved.id)).assets;
      await tapAndTime(
        tester,
        find.byKey(Key('skylab_collection_card_${saved.id}')),
        'smart_collection_opened_with_results',
        () =>
            tester.any(find.byType(SmartCollectionPage)) &&
            setEquals(collectionResults().map((asset) => asset.id).toSet(), longVideos),
      );
      await waitForFinder(tester, find.byType(SmartCollectionPage));
      await waitFor(
        tester,
        () => setEquals(collectionResults().map((asset) => asset.id).toSet(), longVideos),
        () => 'the collection to show the saved search (${collectionResults().length} of ${longVideos.length})',
      );
      await checkpoint(tester, '48-smart-collection');

      // A collection that follows the app changes with the app's libraries; nothing else does it.
      final caseyLongVideos = {
        for (final MapEntry(key: id, value: fact) in facts.entries)
          if (fact['ownerId'] == caseyId &&
              inTimeline(fact as Map) &&
              fact['type'] == 'VIDEO' &&
              (fact['durationSeconds'] as num? ?? 0) >= 5 &&
              (fact['originalFileName'] as String).toLowerCase().contains('adv_'))
            id,
      };
      await prefs.setGlobal(LibraryScope.custom({caseyId}));
      await waitFor(
        tester,
        () =>
            !root.read(smartCollectionResultsProvider(saved.id)).isLoading &&
            setEquals(collectionResults().map((asset) => asset.id).toSet(), caseyLongVideos),
        () => 'the collection to follow the app to the hidden partner (${collectionResults().length} shown)',
      );
      expect(collectionResults().map((asset) => asset.ownerId).toSet(), caseyLongVideos.isEmpty ? isEmpty : {caseyId});

      // A copy with fixed libraries stays where it is.
      final collections = root.read(smartCollectionsProvider.notifier);
      final fixed = await collections.create(
        name: _keptCollection,
        query: saved.query,
        libraries: FixedLibraries(LibraryScope.custom({alexId})),
        pinned: true,
      );
      await prefs.setGlobal(LibraryScope.custom({ownerId}));
      await tester.pump(const Duration(seconds: 1));
      final fixedResults = root.listen(smartCollectionResultsProvider(fixed.id), (_, _) {});
      addTearDown(fixedResults.close);
      await waitFor(
        tester,
        () =>
            !fixedResults.read().isLoading &&
            setEquals(fixedResults.read().assets.map((a) => a.id).toSet(), longVideos),
        () => 'the fixed collection to keep its partner (${fixedResults.read().assets.length} shown)',
      );

      // Exporting writes definitions only.
      final exported = await collections.exportText();
      expect(exported, contains('Long partner videos'));
      expect(exported, contains('skylab-smart-collections'));
      final serverUrl = dbStore.Store.tryGet(StoreKey.serverUrl) ?? '';
      expect(serverUrl, isNotEmpty);
      expect(exported.contains(Uri.parse(serverUrl).host), isFalse, reason: 'no server address in an export');
      expect(exported.contains(ownerId), isFalse, reason: 'nothing that identifies the account in an export');
      expect(exported.contains(saved.id), isFalse, reason: 'collection IDs are not exported');

      // Deleting a collection deletes the saved search, never a photo.
      final server = root.read(apiServiceProvider);
      final before = await server.assetsApi.getAssetStatistics();
      await tapWhenReady(tester, find.byKey(const Key('skylab_collection_menu')));
      await tapWhenReady(tester, find.byKey(const Key('skylab_collection_action_delete')));
      await waitForFinder(tester, find.byKey(const Key('skylab_collection_delete_dialog')));
      await checkpoint(tester, '49-delete-collection');
      await tapWhenReady(tester, find.byKey(const Key('skylab_collection_delete_confirm')));
      await waitFor(
        tester,
        () => root.read(smartCollectionsProvider).byId(saved.id) == null,
        'the smart collection to be deleted',
      );
      final after = await server.assetsApi.getAssetStatistics();
      expect(after?.total, before?.total);
      expect(after?.total, greaterThan(0));
      await tester.pump(const Duration(seconds: 1));

      // --- Back to everything: the timeline is whole again -------------------------------------------------
      await prefs.setGlobal(const LibraryScope.all());
      await waitFor(tester, () => timelineTotal() == _timelineCount, () => 'the full timeline (${timelineTotal()})');

      // Left behind for the restart test below.
      await prefs.setGlobal(LibraryScope.custom({alexId}));
      await prefs.setSearchOverride(const LibraryScope.all());
      await prefs.setOwnerBadges(false);
      await tester.pump(const Duration(seconds: 1));
    },
  );

  testWidgets('choices and smart collections are still there after the app restarts', (tester) async {
    // A fresh provider scope over the same on-disk state is what a relaunch gives the app.
    final expectations = (jsonDecode(File(_expectationsPath).readAsStringSync()) as Map).cast<String, dynamic>();
    final owners = (expectations['owners'] as Map).cast<String, String>();
    final accountKey = libraryScopeAccountKey(
      serverUrl: dbStore.Store.tryGet(StoreKey.serverUrl),
      userId: owners['owner']!,
    );

    final stored = await FileLibraryScopeStore(getApplicationSupportDirectory).read(accountKey);
    expect(stored?.global, LibraryScope.custom({owners['alex']!}));
    expect(stored?.searchOverride, const LibraryScope.all());
    expect(stored?.ownerBadges, isFalse);

    final collections = await FileSmartCollectionStore(getApplicationSupportDirectory).read(accountKey);
    final kept = collections.collections.singleWhere((collection) => collection.name == _keptCollection);
    expect(kept.pinned, isTrue);
    expect(kept.libraries, FixedLibraries(LibraryScope.custom({owners['alex']!})));
    expect(kept.query.base.filename, 'adv_');
    expect(kept.query.advanced.media.duration, const NumRange(min: 5));
    expect(collections.collections.any((collection) => collection.name == 'Long partner videos'), isFalse);

    // Other test files expect the defaults.
    await _forgetStoredChoices();
  });
}
