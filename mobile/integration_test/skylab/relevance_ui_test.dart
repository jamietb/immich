// SL-005 on a simulator: relevance before order, through the screens of the real app signed in
// to the disposable Immich v4.0.1 server in `skylab/test-env`, as the account that holds the
// labelled photographs of `seed_relevance.py` (36 categories of Caltech-101, and videos that
// are each a still of one category shown for a known time).
//
//   python3 ../skylab/test-env/e2e-defines.py > ../skylab/test-env/.state/e2e-defines.json
//   flutter test integration_test/skylab/relevance_ui_test.dart -d <simulator> \
//     --dart-define-from-file=../skylab/test-env/.state/e2e-defines.json
//
// The case that was reported: a smart search for "a motorbike", videos only, longest first,
// showed an hour of a piano first. What an asset shows comes from the labels, never from the
// app; assets are compared by ID.

import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/presentation/pages/dev/main_timeline.page.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail_tile.widget.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collection.page.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/widgets/common/search_field.dart';
import 'package:path_provider/path_provider.dart';

import '../test_utils/general_helper.dart';
import 'skylab_app.dart';

const _factsPath = String.fromEnvironment('SKYLAB_E2E_RELEVANCE');
const _email = String.fromEnvironment('SKYLAB_E2E_RELEVANCE_EMAIL');
const _password = String.fromEnvironment('SKYLAB_E2E_RELEVANCE_PASSWORD');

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

  testWidgets('relevance before order on a real v4.0.1 server', semanticsEnabled: false, (tester) async {
    expect(_factsPath, isNotEmpty, reason: 'run with --dart-define-from-file, after seed_relevance.py');
    final facts = ((jsonDecode(File(_factsPath).readAsStringSync()) as Map)['assets'] as Map).cast<String, dynamic>();
    String categoryOf(String id) => (facts[id] as Map)['category'] as String;
    int secondsOf(String id) => ((facts[id] as Map)['durationMs'] as int) ~/ 1000;
    final videos = {
      for (final MapEntry(key: id, value: fact) in facts.entries)
        if ((fact as Map)['kind'] == 'video') id,
    };
    final motorbikeVideos = videos.where((id) => categoryOf(id) == 'Motorbikes').toList()
      ..sort((a, b) => secondsOf(b).compareTo(secondsOf(a)));
    expect(motorbikeVideos.map(secondsOf), [600, 120, 30]);
    expect(videos, hasLength(17));

    await _forgetStoredChoices();
    await loadApp(tester);
    await signIn(tester, email: _email, password: _password);

    final root = ProviderScope.containerOf(tester.element(find.byType(MainTimelinePage)));
    int timelineTotal() => root.read(timelineServiceProvider).totalAssets;
    await waitFor(
      tester,
      () => timelineTotal() == facts.length,
      () => 'the timeline to hold ${facts.length} assets (it holds ${timelineTotal()})',
      seconds: 300,
    );

    await tapWhenReady(tester, _tab(Icons.search_rounded));
    await waitForFinder(tester, find.byKey(const Key('skylab_library_scope_chip')));

    SearchState state() => root.read(paginatedSearchProvider);
    List<String> results() => [for (final asset in state().assets.whereType<RemoteAsset>()) asset.id];
    SearchScreenExtras extras() => root.read(skylabSearchExtrasProvider);
    Future<void> settled(String what, {bool Function()? and}) => waitFor(
      tester,
      () =>
          !state().isLoading &&
          (state().assets.isNotEmpty || state().skylab.lastStop != null) &&
          (and == null || and()),
      what,
    );
    Future<void> submit(String text) async {
      final field = tester.widget<SearchField>(find.byKey(const Key('search_text_field')));
      field.controller!.text = text;
      field.onSubmitted!(text);
      await tester.pump(const Duration(milliseconds: 300));
    }

    // --- A smart search ends where relevance does (the default: Balanced) ----------------------------
    await submit('a motorbike');
    await settled('the smart search', and: () => state().skylab.relevance != null);
    expect(extras().relevance, RelevanceSettings.standard);
    expect(state().skylab.relevance!.evidence, RelevanceEvidence.distance, reason: 'the server gave distances');
    expect(state().skylab.relevance!.stop, RankedStop.boundary);
    final balanced = results();
    final motorbikes = balanced.where((id) => categoryOf(id) == 'Motorbikes').length;
    // ignore: avoid_print
    print('SKYLAB_RELEVANCE_UI balanced: ${balanced.length} results, $motorbikes of them motorbikes');
    expect(balanced.length, inInclusiveRange(20, 60), reason: 'there are 33 motorbikes among 1,097 assets');
    // Balanced lets in more than it did in release 4.0.1-002 (search-relevance.md): on this
    // set it finds 0.95 of what there is and is right for 0.93 of its results on average,
    // 0.71 for the weakest of the 23 labelled searches. This one: all 33 motorbikes and six
    // other pictures (ViT-B-32).
    expect(motorbikes / balanced.length, greaterThan(0.8));
    expect(motorbikes, greaterThanOrEqualTo(30), reason: 'most of the 33 motorbikes there are');
    expect(balanced, containsAll(motorbikeVideos));
    expect(find.byKey(const Key('skylab_search_note_relevance')), findsOneWidget);
    expect(find.byKey(const Key('skylab_adv_chip_relevance')), findsOneWidget);
    await checkpoint(tester, '60-relevance-balanced');

    // --- Search diagnostics: how that search was carried out -----------------------------------------
    await tapWhenReady(tester, find.byKey(const Key('skylab_search_note_diagnostics')));
    await waitForFinder(tester, find.byKey(const Key('skylab_diag_list')));
    expect(find.byKey(const Key('skylab_diag_copy')), findsOneWidget);
    final report = state().skylab.relevance!;
    // ignore: avoid_print
    print(
      'SKYLAB_RELEVANCE_UI diagnostics: ${report.requests} requests, ${report.elapsed.inMilliseconds} ms, '
      'sample ${report.bulk?.sampleSize}, best score ${report.bestScore?.toStringAsFixed(2)}, '
      'library ${report.libraryAssets}, covers the whole library: ${report.reachesFarSide}',
    );
    expect(report.bulk!.sampleSize, 300, reason: 'measured on a sample from the app\'s own database');
    expect(report.libraryAssets, facts.length);
    expect(report.reachesFarSide, isTrue, reason: 'a small server looks at everything');
    expect(report.requests, lessThanOrEqualTo(10));
    await checkpoint(tester, '60b-diagnostics');
    await tester.pageBack();
    await waitForFinder(tester, find.byKey(const Key('skylab_search_note_relevance')));

    // --- The reported case, through the filter sheet: strict, videos only, longest first -------------
    await tapWhenReady(tester, find.byKey(const Key('skylab_advanced_chip')));
    await waitForFinder(tester, find.byKey(const Key('skylab_adv_apply')));
    final sheet = find
        .descendant(of: find.byKey(const Key('skylab_adv_scroll')), matching: find.byType(Scrollable))
        .first;
    Future<void> reveal(Finder finder) async {
      await tester.scrollUntilVisible(finder, 250, scrollable: sheet, maxScrolls: 80);
      await tester.pump(const Duration(milliseconds: 300));
    }

    Future<void> revealAndTap(String key) async {
      await reveal(find.byKey(Key(key)));
      await tapWhenReady(tester, find.byKey(Key(key)));
    }

    // "Search relevance" is the first section and is open for a ranked search.
    await revealAndTap('skylab_rel_preset_strict');
    await checkpoint(tester, '61-relevance-sheet');
    await revealAndTap('skylab_adv_section_mediaType');
    await revealAndTap('skylab_adv_kind_video');
    await revealAndTap('skylab_adv_section_order');
    await revealAndTap('skylab_adv_sort_field_duration');
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_apply')));
    await waitFor(
      tester,
      () => extras().sort == SearchSort.durationLongest && extras().relevance?.preset == RelevancePreset.strict,
      'the sheet to be applied',
    );
    expect(extras().criteria.media.kinds, {MediaKind.video});
    await settled('the strict video search', and: () => results().length == motorbikeVideos.length);

    expect(results(), motorbikeVideos, reason: 'the motorbike videos, longest first, and no other video');
    expect(results().map(secondsOf), [600, 120, 30]);
    expect(state().skylab.sortedOnDevice, isTrue);
    expect(find.byKey(const Key('skylab_search_note_sorted')), findsOneWidget);
    await checkpoint(tester, '62-strict-videos-longest');

    // --- Another order is the same results in another order ------------------------------------------
    root.read(skylabSearchExtrasProvider.notifier).setSort(SearchSort.durationShortest);
    await settled('the same search, shortest first', and: () => results().firstOrNull == motorbikeVideos.last);
    expect(results(), motorbikeVideos.reversed.toList());
    root.read(skylabSearchExtrasProvider.notifier).setSort(SearchSort.fileName);
    await settled('the same search, by name', and: () => state().skylab.sortedOnDevice);
    expect(results().toSet(), motorbikeVideos.toSet());

    // --- "Unrestricted" is the ranking as it is, and only when asked for -----------------------------
    root.read(skylabSearchExtrasProvider.notifier).setSort(SearchSort.durationLongest);
    await tester.pump(const Duration(milliseconds: 300));
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_chip_relevance')));
    await waitForFinder(tester, find.byKey(const Key('skylab_adv_apply')));
    await revealAndTap('skylab_rel_preset_unrestricted');
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_apply')));
    await settled('every video there is', and: () => results().length == videos.length);
    expect(results().toSet(), videos);
    expect(categoryOf(results().first), 'grand_piano', reason: 'an hour of a piano: what was reported, on request');
    expect(secondsOf(results().first), 3600);
    await checkpoint(tester, '63-unrestricted');

    // --- A number of best matches: those, and what follows them apart --------------------------------
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_chip_relevance')));
    await waitForFinder(tester, find.byKey(const Key('skylab_adv_apply')));
    await revealAndTap('skylab_rel_preset_bestMatches');
    await revealAndTap('skylab_rel_best_10');
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_apply')));
    await settled('the ten best videos', and: () => results().length == 10);
    expect(extras().relevance, const RelevanceSettings.bestMatches(10));
    expect(state().skylab.relevance!.rankReason, RankReason.chosen);
    expect(results(), containsAll(motorbikeVideos));
    expect(state().skylab.weaker.map((asset) => asset.id).toSet(), videos.difference(results().toSet()));
    await checkpoint(tester, '63b-best-ten');

    // --- A strictness of one's own, on the scale: where "Strict" is, it finds what "Strict" finds ----
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_chip_relevance')));
    await waitForFinder(tester, find.byKey(const Key('skylab_adv_apply')));
    await revealAndTap('skylab_rel_preset_custom');
    await reveal(find.byKey(const Key('skylab_rel_level')));
    tester.widget<Slider>(find.byKey(const Key('skylab_rel_level'))).onChanged!(10);
    await tester.pump(const Duration(milliseconds: 300));
    await checkpoint(tester, '63c-custom-scale');
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_apply')));
    await settled('the search at a strictness of its own', and: () => results().length == motorbikeVideos.length);
    expect(extras().relevance, const RelevanceSettings.custom(10));
    expect(results(), motorbikeVideos);
    expect(state().skylab.weaker, isNotEmpty, reason: 'the videos that did not make it, to look at');
    expect(find.byKey(const Key('skylab_rel_weaker_section'), skipOffstage: false), findsOneWidget);
    await checkpoint(tester, '63d-custom-results');

    // --- Saved, the search keeps its setting --------------------------------------------------------
    root
        .read(skylabSearchExtrasProvider.notifier)
        .setRelevance(const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 250));
    await settled('the strict search again', and: () => results().length == motorbikeVideos.length);
    await tapWhenReady(tester, find.byKey(const Key('skylab_search_save')));
    await waitForFinder(tester, find.byKey(const Key('skylab_collection_save_dialog')));
    await tester.enterText(find.byKey(const Key('skylab_collection_name_field')), 'Motorbike videos');
    await tester.pump(const Duration(milliseconds: 300));
    await checkpoint(tester, '64-save');
    await tapWhenReady(tester, find.byKey(const Key('skylab_collection_save')));
    await waitFor(
      tester,
      () => root.read(smartCollectionsProvider).collections.any((c) => c.name == 'Motorbike videos'),
      'the search to be saved',
    );
    final saved = root.read(smartCollectionsProvider).collections.singleWhere((c) => c.name == 'Motorbike videos');
    expect(saved.query.base.context, 'a motorbike');
    expect(saved.query.relevance, const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 250));
    expect(saved.query.sort, SearchSort.durationLongest);
    expect(saved.query.advanced.media.kinds, {MediaKind.video});

    await tapWhenReady(tester, _tab(Icons.photo_album_outlined));
    await waitForFinder(tester, find.byKey(Key('skylab_collection_card_${saved.id}')));
    await tapWhenReady(tester, find.byKey(Key('skylab_collection_card_${saved.id}')));
    await waitForFinder(tester, find.byType(SmartCollectionPage));
    List<String> collectionResults() => [
      for (final asset in root.read(smartCollectionResultsProvider(saved.id)).assets) asset.id,
    ];
    await waitFor(
      tester,
      () => listEquals(collectionResults(), motorbikeVideos),
      () => 'the saved search to show the motorbike videos, longest first (it shows ${collectionResults().length})',
    );
    expect(
      root.read(smartCollectionResultsProvider(saved.id)).status.relevance!.settings.preset,
      RelevancePreset.strict,
    );
    await checkpoint(tester, '65-saved-search');
    await tapWhenReady(
      tester,
      find.descendant(of: find.byType(SmartCollectionPage), matching: find.byType(BackButton)),
    );
    await waitForGone(tester, find.byType(SmartCollectionPage));

    // --- A result is taken out by hand: it stays in the library, and out of this search ------------
    await tapWhenReady(tester, _tab(Icons.search_rounded));
    await waitForFinder(tester, find.byKey(const Key('skylab_library_scope_chip')));
    root
        .read(skylabSearchExtrasProvider.notifier)
        .set(
          criteria: const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video})),
          sort: SearchSort.durationLongest,
          relevance: () => const RelevanceSettings(preset: RelevancePreset.strict),
        );
    await tester.pump(const Duration(milliseconds: 300));
    await submit('a motorbike');
    await settled('the strict video search once more', and: () => listEquals(results(), motorbikeVideos));
    await tester.pump(const Duration(seconds: 1));
    await tester.longPress(find.byType(ThumbnailTile).first);
    await waitForFinder(tester, find.text('Take out of this search'));
    await checkpoint(tester, '66-take-out');
    await tapWhenReady(tester, find.text('Take out of this search'));
    await settled('the search without what was taken out', and: () => results().length == 2);
    expect(results(), motorbikeVideos.skip(1).toList());
    expect(extras().excluded, {motorbikeVideos.first});
    expect(timelineTotal(), facts.length, reason: 'nothing left the library');
    await waitForFinder(tester, find.byKey(const Key('skylab_adv_chip_excluded')));
    root.read(skylabSearchExtrasProvider.notifier).restoreExcluded();
    await settled('everything put back', and: () => results().length == 3);

    // --- Search by picture: the likes of a photograph of a motorbike, and not the photograph ---------
    final reference = facts.entries
        .firstWhere(
          (entry) => (entry.value as Map)['kind'] == 'photo' && (entry.value as Map)['category'] == 'Motorbikes',
        )
        .key;
    root.read(skylabSearchExtrasProvider.notifier).clear();
    root.read(paginatedSearchProvider.notifier).clear();
    // What "View similar photos" in the viewer does (presentation/actions/similar_photos.action.dart).
    root.read(searchPreFilterProvider.notifier)
      ..clear()
      ..setFilter(
        const SearchFilter(
          people: {},
          location: SearchLocationFilter(),
          camera: SearchCameraFilter(),
          date: SearchDateFilter(),
          display: SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: false),
          rating: SearchRatingFilter(),
          mediaType: AssetType.other,
        ).copyWith(assetId: reference),
      );
    await settled('the search by picture', and: () => state().skylab.relevance != null && results().isNotEmpty);
    final alike = results();
    final alikeMotorbikes = alike.where((id) => categoryOf(id) == 'Motorbikes').length;
    // ignore: avoid_print
    print('SKYLAB_RELEVANCE_UI similar: ${alike.length} results, $alikeMotorbikes of them motorbikes');
    expect(alike, isNot(contains(reference)), reason: 'the picture itself is the question, not an answer');
    expect(alikeMotorbikes / alike.length, greaterThan(0.8));
    expect(state().skylab.relevance!.evidence, RelevanceEvidence.distance);
    await checkpoint(tester, '67-similar');
  });
}
