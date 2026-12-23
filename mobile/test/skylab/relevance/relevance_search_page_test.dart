// SL-005 – the search screen with a relevance setting, as a person meets it: the real search
// page over a server that ranks by distance (as Immich v4 does) and the fake device database.
//
// What is checked is what the screen shows and says: the results end where relevance does,
// an order re-sorts them and adds none, nothing is broadened or looked at further unless
// asked, and what was taken out by hand stays out.

import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/extensions/asset_extensions.dart';
import 'package:immich_mobile/models/server_info/server_features.model.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/presentation/pages/search/search.page.dart';
import 'package:immich_mobile/providers/server_info.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_default.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/relevance/search_diagnostics.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:mocktail/mocktail.dart';
import 'package:openapi/api.dart' as api;

import '../library/library_harness.dart';
import '../partner_search/helpers.dart';
import 'fake_ranking.dart';

void main() {
  late ScopeWidgetFixture fixture;
  late FakeRankingServer ranking;
  late FakeSearchServer pages;
  late MemoryRelevanceDefaultStore defaults;

  setUp(() async {
    fixture = await ScopeWidgetFixture.create();
    registerFallbackValue(AssetVisibility.timeline);
    when(
      () => fixture.context.repository.remoteAsset.repo.watchDeletedAssetIds(any(), any()),
    ).thenAnswer((_) => Stream.value(const <String>{}));
    pages = FakeSearchServer([]);
    defaults = MemoryRelevanceDefaultStore();
  });

  tearDown(() async => fixture.dispose());

  final searchField = find.byKey(const Key('search_text_field'));
  final relevanceNote = find.byKey(const Key('skylab_search_note_relevance'));
  final relevanceChip = find.byKey(const Key('skylab_adv_chip_relevance'));
  final noneQualify = find.byKey(const Key('skylab_search_empty_notRelevantEnough'));

  List<Override> overrides() => fixture.overrides([
    skylabScopedSearchServiceProvider.overrideWithValue(ScopedSearchService(pages.fetch)),
    skylabRankedSearchServiceProvider.overrideWithValue(RankedSearchService(ranking.fetch, count: ranking.count)),
    skylabRelevanceDefaultStoreProvider.overrideWithValue(defaults),
    skylabDiagnosticsEnvironmentProvider.overrideWith(
      (ref) async => const DiagnosticsEnvironment(appVersion: '4.0.1 (40001003)', serverVersion: '4.0.1'),
    ),
  ]);

  /// The real search page on a server that offers smart search, ranking as [server] does.
  Future<void> pumpSearchPage(WidgetTester tester, FakeRankingServer server) async {
    ranking = server;
    // The app's database holds the library of the signed-in account: what the engine samples.
    fixture.local.assets.addAll([
      for (final ranked in server.ranking) ranked.item.toDto().copyWith(ownerId: fixture.me),
    ]);
    await pumpInOneScope(tester, const SearchPage(), overrides());
    when(() => fixture.context.service.serverInfo.getServerFeatures()).thenAnswer(
      (_) async =>
          const ServerFeatures(map: true, trash: true, oauthEnabled: false, passwordLogin: true, smartSearch: true),
    );
    await tester.container.read(serverInfoProvider.notifier).getServerFeatures();
    await tester.pumpAndSettle();
  }

  /// Takes the page off the screen while its providers are still there, as leaving it does.
  Future<void> leaveSearchPage(WidgetTester tester) => pumpInOneScope(tester, const SizedBox.shrink(), overrides());

  Future<void> tapAndSettle(WidgetTester tester, Finder finder) async {
    await tester.tap(finder);
    await tester.pumpAndSettle();
  }

  Future<void> submit(WidgetTester tester, String query) async {
    await tester.enterText(searchField, query);
    await tester.testTextInput.receiveAction(TextInputAction.search);
    await tester.pumpAndSettle();
  }

  SearchExtrasNotifier extras(WidgetTester tester) => tester.container.read(skylabSearchExtrasProvider.notifier);
  List<String> shown(WidgetTester tester) => [
    for (final asset in tester.container.read(paginatedSearchProvider).assets) (asset as RemoteAsset).id,
  ];
  String textOf(WidgetTester tester, Finder finder) => tester.widget<Text>(finder).data!;

  testWidgets('a smart search ends where relevance does, and the screen says of how many', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical());

    await submit(tester, 'a motorbike');

    expect(shown(tester).toSet(), ranking.idsLabelled('relevant').toSet());
    expect(shown(tester).first, 'relevant-0', reason: 'best match first');
    expect(ranking.asked.first.text, 'a motorbike', reason: 'the text is what the server ranks by');
    expect(pages.requests, isEmpty, reason: 'not the page-by-page search');
    expect(
      textOf(tester, relevanceNote),
      matches(RegExp(r'^Relevance: Balanced · 30 results of 30 candidates looked at · Weaker matches follow')),
    );
    expect(find.descendant(of: relevanceChip, matching: find.text('Relevance: Balanced')), findsOneWidget);
    expect(find.byKey(const Key('skylab_search_incomplete'), skipOffstage: false), findsNothing);
    expect(find.byKey(const Key('skylab_search_best_matches')), findsNothing);

    await leaveSearchPage(tester);
  });

  testWidgets('an order re-sorts the same results, asks the server nothing, and is one tap from undone', (
    tester,
  ) async {
    await pumpSearchPage(
      tester,
      FakeRankingServer.typical(
        durationOfRelevant: (index) => index < 3 ? [30000, 600000, 120000][index] : null,
        durationOfUnrelated: (index) => index % 50 == 0 ? 3600000 : null,
      ),
    );
    await submit(tester, 'a motorbike');
    final byRelevance = shown(tester);
    final asked = ranking.requests.length;

    extras(tester).setSort(SearchSort.durationLongest);
    await tester.pumpAndSettle();

    expect(shown(tester).toSet(), byRelevance.toSet(), reason: 'no hour-long video of something else');
    expect(shown(tester).take(3), ['relevant-1', 'relevant-2', 'relevant-0'], reason: '10 min, 2 min, 30 s');
    expect(shown(tester).skip(3), byRelevance.skip(3), reason: 'photographs have no length: best match first');
    expect(ranking.requests, hasLength(asked));
    expect(
      textOf(tester, find.byKey(const Key('skylab_search_note_sorted'))),
      'Sorted among these results only: the order added none.',
    );

    await tapAndSettle(tester, find.byKey(const Key('skylab_search_note_relevance_order')));
    expect(shown(tester), byRelevance);
    expect(tester.container.read(skylabSearchExtrasProvider).sort, SearchSort.automatic);

    await leaveSearchPage(tester);
  });

  testWidgets('nothing stands out: the screen says so, shows the closest apart, and loosens only when asked', (
    tester,
  ) async {
    await pumpSearchPage(tester, FakeRankingServer.typical(relevant: 0));

    await submit(tester, 'a wedding cake');

    expect(shown(tester), isEmpty, reason: 'nothing is put into an empty answer to fill it');
    expect(noneQualify, findsOneWidget);
    expect(find.textContaining('Nothing stands out enough for "Balanced"'), findsOneWidget);
    // The closest there are, to look at. Not results.
    expect(find.text('The 24 closest matches'), findsOneWidget);
    expect(find.byKey(const Key('skylab_rel_weaker_strip')), findsOneWidget);
    expect(find.byKey(const Key('skylab_rel_weaker_unrelated-0'), skipOffstage: false), findsNothing);
    expect(tester.container.read(skylabSearchExtrasProvider).relevance, RelevanceSettings.standard);

    // Every way out is a button: the next named strictness, a number of best matches, no
    // judgement at all, and the settings themselves.
    final broaden = find.byKey(const Key('skylab_rel_action_broaden'));
    expect(find.descendant(of: broaden, matching: find.text('Broaden to "Broad"')), findsOneWidget);
    expect(find.byKey(const Key('skylab_rel_action_unrestricted')), findsOneWidget);
    expect(find.byKey(const Key('skylab_rel_action_adjust')), findsOneWidget);

    await tapAndSettle(tester, broaden);
    expect(tester.container.read(skylabSearchExtrasProvider).relevance!.preset, RelevancePreset.broad);
    expect(shown(tester), isEmpty, reason: 'still nothing that stands out: said again, not papered over');
    expect(find.textContaining('Nothing stands out enough for "Broad"'), findsOneWidget);
    expect(broaden, findsNothing, reason: 'nothing named is looser than "Broad"');

    final best = find.byKey(const Key('skylab_rel_action_best'));
    expect(find.descendant(of: best, matching: find.text('Best 25 matches')), findsOneWidget);
    await tapAndSettle(tester, best);
    expect(tester.container.read(skylabSearchExtrasProvider).relevance, const RelevanceSettings.bestMatches(25));
    expect(shown(tester), hasLength(25));
    expect(textOf(tester, relevanceNote), 'The 25 best matches of this search, whatever they show.');
    expect(find.descendant(of: relevanceChip, matching: find.text('Relevance: The 25 best matches')), findsOneWidget);
    expect(noneQualify, findsNothing);

    extras(tester).setRelevance(const RelevanceSettings(preset: RelevancePreset.unrestricted));
    await tester.pumpAndSettle();
    expect(shown(tester), hasLength(100), reason: 'the ranking as it is, because that was asked for');
    expect(textOf(tester, relevanceNote), startsWith('The 100 best matches, not limited by relevance.'));
    expect(await defaults.read(fixture.accountKey), isNull, reason: 'loosening one search is not a new default');

    await leaveSearchPage(tester);
  });

  testWidgets('what did not make it is under the results, apart, with the ways to have it', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical());

    await submit(tester, 'a motorbike');

    expect(shown(tester), hasLength(30));
    // Under the results, wherever the list has got to (the test's list lays out no further).
    final section = find.byKey(const Key('skylab_rel_weaker_section'), skipOffstage: false);
    Finder inSection(Finder what) => find.descendant(of: section, matching: what, skipOffstage: false);
    expect(section, findsOneWidget);
    expect(inSection(find.text('The 24 next closest matches', skipOffstage: false)), findsOneWidget);
    expect(
      inSection(find.textContaining('Not part of the results. Best match first', skipOffstage: false)),
      findsOneWidget,
    );
    expect(shown(tester).where((id) => id.startsWith('unrelated')), isEmpty, reason: 'shown apart, never mixed in');

    // In another order the results are re-sorted; what follows them is not part of that.
    extras(tester).setSort(SearchSort.fileName);
    await tester.pumpAndSettle();
    expect(shown(tester), hasLength(30));
    final weaker = tester.container.read(paginatedSearchProvider).skylab.weaker;
    expect(weaker.map((asset) => asset.id), ranking.ranking.skip(30).take(24).map((ranked) => ranked.item.id));

    tester
        .widget<FilledButton>(inSection(find.byKey(const Key('skylab_rel_action_broaden'), skipOffstage: false)))
        .onPressed!();
    await tester.pumpAndSettle();
    expect(tester.container.read(skylabSearchExtrasProvider).relevance!.preset, RelevancePreset.broad);

    await leaveSearchPage(tester);
  });

  testWidgets('a candidate limit is where the search stops until "Look at more" is pressed', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical());
    extras(tester).setRelevance(const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 25));

    await submit(tester, 'a motorbike');

    expect(shown(tester), hasLength(25));
    expect(textOf(tester, relevanceNote), startsWith('Relevance: Strict · 25 results of 25 candidates looked at'));
    expect(textOf(tester, relevanceNote), isNot(contains('Weaker matches follow')), reason: 'the end was not reached');
    // Under the results, wherever the list has got to (the test's list lays out no further).
    final footer = find.byKey(const Key('skylab_search_incomplete'), skipOffstage: false);
    Finder inFooter(Finder what) => find.descendant(of: footer, matching: what, skipOffstage: false);
    expect(footer, findsOneWidget);
    expect(
      inFooter(find.textContaining('25 candidates were looked at, which is the limit', skipOffstage: false)),
      findsOneWidget,
    );
    final more = inFooter(find.byKey(const Key('skylab_search_status_action'), skipOffstage: false));
    expect(inFooter(find.text('Look at more', skipOffstage: false)), findsOneWidget);

    // The end of the list is not a request for more: only the button is.
    await tester.container
        .read(paginatedSearchProvider.notifier)
        .search(emptySearchFilter().copyWith(context: 'a motorbike'));
    await tester.pumpAndSettle();
    expect(shown(tester), hasLength(25));

    tester.widget<FilledButton>(more).onPressed!();
    await tester.pumpAndSettle();

    expect(shown(tester), hasLength(30));
    expect(footer, findsNothing);

    await leaveSearchPage(tester);
  });

  testWidgets('results taken out by hand stay out, and one tap puts them back', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical());
    await submit(tester, 'a motorbike');
    final asked = ranking.requests.length;

    expect(extras(tester).exclude(['relevant-3', 'relevant-4']), isTrue);
    await tester.pumpAndSettle();

    expect(shown(tester), hasLength(28));
    expect(shown(tester), isNot(contains('relevant-3')));
    expect(ranking.requests, hasLength(asked), reason: 'nothing to ask the server for');
    final chip = find.byKey(const Key('skylab_adv_chip_excluded'));
    expect(find.descendant(of: chip, matching: find.text('2 assets taken out by hand')), findsOneWidget);

    await tester.ensureVisible(chip);
    await tapAndSettle(tester, find.descendant(of: chip, matching: find.byTooltip('Put back what was taken out')));
    expect(shown(tester), hasLength(30));
    expect(chip, findsNothing);

    await leaveSearchPage(tester);
  });

  testWidgets('a default of one\'s own is what a new search starts with', (tester) async {
    await defaults.write(fixture.accountKey, const RelevanceSettings(preset: RelevancePreset.veryStrict));
    // The weakest of the relevant lie between "Very strict" and "Balanced".
    await pumpSearchPage(tester, FakeRankingServer.typical(weakest: 0.735));

    await submit(tester, 'a motorbike');

    expect(find.descendant(of: relevanceChip, matching: find.text('Relevance: Very strict')), findsOneWidget);
    final strictly = shown(tester).length;
    expect(strictly, inInclusiveRange(1, 29));

    extras(tester).setRelevance(RelevanceSettings.standard);
    await tester.pumpAndSettle();
    expect(shown(tester).length, greaterThan(strictly));

    await leaveSearchPage(tester);
  });

  testWidgets('a server that gives no distances: a number of best matches, said as that', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical()..opaqueCursors = true);

    await submit(tester, 'a motorbike');

    expect(shown(tester), hasLength(50));
    expect(
      textOf(tester, relevanceNote),
      'These are the 50 best matches, not a judgement of how well they fit: this server gives the app no '
      'distances to judge by.',
    );

    await leaveSearchPage(tester);
  });

  testWidgets('search diagnostics: what happened, in numbers, and nothing that says what or where', (tester) async {
    String? copied;
    tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(SystemChannels.platform, (call) async {
      if (call.method == 'Clipboard.setData') {
        copied = (call.arguments as Map)['text'] as String;
      }
      return null;
    });
    addTearDown(() => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(SystemChannels.platform, null));
    await pumpSearchPage(tester, FakeRankingServer.typical());
    await submit(tester, 'a motorbike');

    await tapAndSettle(tester, find.byKey(const Key('skylab_search_note_diagnostics')));

    expect(find.text('Search diagnostics'), findsOneWidget);
    final list = find.byKey(const Key('skylab_diag_list'));
    Finder row(String label) =>
        find.descendant(of: list, matching: find.text(label, skipOffstage: false), skipOffstage: false);
    for (final label in [
      'Relevance algorithm',
      'Server',
      'Assets a search covers',
      'Server\'s ranking reaches the whole library',
      'Relevance',
      'Judged by',
      'Best match, distance',
      'Centre of the bulk',
      'Spread of the bulk',
      'Score the setting asks for',
      'Sample of the library',
      'Server results looked at',
      'Results',
      'Why it stopped',
      'Requests',
    ]) {
      await tester.scrollUntilVisible(
        row(label),
        200,
        scrollable: find.descendant(of: list, matching: find.byType(Scrollable)).first,
      );
      expect(row(label), findsOneWidget, reason: label);
    }
    expect(
      find.descendant(of: list, matching: find.textContaining('a motorbike', skipOffstage: false), skipOffstage: false),
      findsNothing,
      reason: 'not unless it is asked for',
    );

    await tester.scrollUntilVisible(
      find.byKey(const Key('skylab_diag_copy')),
      -200,
      scrollable: find.descendant(of: list, matching: find.byType(Scrollable)).first,
    );
    await tester.tap(find.byKey(const Key('skylab_diag_copy')));
    await tester.pump();
    final plain = jsonDecode(copied!) as Map<String, dynamic>;
    expect(plain['skylabDiagnostics'], 1);
    expect(plain['app'], '4.0.1 (40001003)');
    expect(plain['server'], '4.0.1');
    expect(plain['relevanceAlgorithm'], relevanceAlgorithmVersion);
    expect(plain['setting'], {'preset': 'balanced'});
    expect(plain['judgedBy'], 'distance');
    expect(plain['search'], {'by': 'text'});
    expect((plain['bulk'] as Map)['centre'], closeTo(0.81, 0.01));
    expect((plain['library'] as Map)['sample'], 300);
    expect((plain['library'] as Map)['assets'], 1530);
    expect((plain['looked'] as Map)['results'], 30);
    expect(plain['stop'], 'boundary');
    expect(plain['requests'], greaterThan(0));
    // Nothing that says what was searched for, where, by whom, or names an asset.
    expect(copied, isNot(contains('motorbike')));
    expect(copied, isNot(contains('relevant-')));
    expect(copied, isNot(contains(fixture.me)));
    expect(copied, isNot(contains('http')));

    // The text goes in when the person turns that on, and only then.
    await tester.tap(find.byKey(const Key('skylab_diag_include_text')));
    await tester.pump();
    await tester.tap(find.byKey(const Key('skylab_diag_copy')));
    await tester.pump();
    expect((jsonDecode(copied!) as Map)['search'], {'by': 'text', 'text': 'a motorbike'});

    // Let both confirmations go before the page does.
    for (var second = 0; second < 12; second++) {
      await tester.pump(const Duration(seconds: 1));
    }
    await tester.pageBack();
    await tester.pumpAndSettle();
    await leaveSearchPage(tester);
  });

  testWidgets('a search by a picture that is gone says so, and searches nothing in its place', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical());
    ranking.failAlways = api.ApiException(400, '{"message":"Not found or no asset.read access"}');

    tester.container.read(searchPreFilterProvider.notifier).setFilter(emptySearchFilter().copyWith(assetId: 'gone'));
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('skylab_search_reference_gone')), findsOneWidget);
    expect(find.textContaining('is no longer available. Nothing else is searched in its place.'), findsOneWidget);
    expect(shown(tester), isEmpty);
    expect(
      ranking.requests.length,
      lessThanOrEqualTo(5),
      reason: 'the requests that go out together, and none after the refusal',
    );
    expect(find.byKey(const Key('skylab_search_error')), findsNothing);

    await leaveSearchPage(tester);
  });
}
