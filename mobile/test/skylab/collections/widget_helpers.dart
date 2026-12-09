// What the SL-003 widget tests share: an app around the widget under test, with
// the store, the search engine, the file picker and the share sheet replaced by
// fakes the test controls.

import 'dart:async';

import 'package:drift/drift.dart' hide Column;
import 'package:drift/native.dart';
import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/locales.dart';
import 'package:immich_mobile/data/db/main/database.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/generated/codegen_loader.g.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail.widget.dart';
import 'package:immich_mobile/providers/infrastructure/settings.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/collections/skylab_files.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_entry_points.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_cover.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';

import '../../unit/presentation/presentation_context.dart';
import 'helpers.dart';

/// A thumbnail that is never downloaded: it only remembers which asset it stands for.
@immutable
class FakeThumbnail extends ImageProvider<FakeThumbnail> {
  final String assetId;

  const FakeThumbnail(this.assetId);

  @override
  Future<FakeThumbnail> obtainKey(ImageConfiguration configuration) => SynchronousFuture(this);

  @override
  ImageStreamCompleter loadImage(FakeThumbnail key, ImageDecoderCallback decode) =>
      OneFrameImageStreamCompleter(Completer<ImageInfo>().future);

  @override
  bool operator ==(Object other) => other is FakeThumbnail && other.assetId == assetId;

  @override
  int get hashCode => assetId.hashCode;
}

/// A thumbnail widget showing [assetId] through the fake provider.
Finder thumbnailOf(String assetId) =>
    find.byWidgetPredicate((widget) => widget is Thumbnail && widget.imageProvider == FakeThumbnail(assetId));

/// A router with one page. The timeline listens for the back button through
/// the app's router, so a page that shows one needs a router above it.
class _SinglePageDelegate extends RouterDelegate<Object> with ChangeNotifier, PopNavigatorRouterDelegateMixin<Object> {
  _SinglePageDelegate(this.child);

  final Widget child;

  @override
  final GlobalKey<NavigatorState> navigatorKey = GlobalKey<NavigatorState>();

  @override
  Widget build(BuildContext context) => Navigator(
    key: navigatorKey,
    pages: [MaterialPage<void>(child: child)],
    onDidRemovePage: (_) {},
  );

  @override
  Future<void> setNewRoutePath(Object configuration) async {}
}

typedef SharedFile = ({String fileName, String text});

/// The app around a widget under test.
class CollectionsApp {
  final PresentationContext context;
  final FlakyStore store = FlakyStore();
  final FakeSearchExecutor executor = FakeSearchExecutor();
  final MemoryLibraryScopeStore scopeStore = MemoryLibraryScopeStore();

  /// The partner list the app starts with. By default Alex and Blake share and are shown, Casey is hidden.
  LibraryDirectory? partners;
  late final FixedDirectory directory = FixedDirectory(partners ?? standardDirectory(ownUserId: ownUserId));
  DateTime now = DateTime.utc(2026, 12, 4, 11, 30);

  /// What the file picker returns: text, null for "cancelled", or an error to throw.
  Object? picked;
  int picks = 0;

  /// What was handed to the share sheet.
  final List<SharedFile> shared = [];

  /// Collections whose "Edit search" was asked for, and how often "New" was.
  final List<SmartCollection> edited = [];
  int newRequests = 0;

  /// What the library sheet answers, and what it was opened with.
  LibraryScopeChoice? libraryChoice;
  final List<({LibraryScope initial, bool followsApp})> libraryRequests = [];

  /// Set to leave the library sheet as the app has it, instead of the stand-in above.
  bool realLibrarySheet = false;

  /// The albums the account can open, ID to current name, as the app's database has them. Null
  /// stands for "not read yet". Change it with [setAlbums] once the widgets are on screen.
  Map<String, String>? albums = const {};
  final StreamController<Map<String, String>> _albumChanges = StreamController.broadcast();

  /// What the database says from now on: an album was renamed, deleted or is no longer shared.
  void setAlbums(Map<String, String> next) {
    albums = next;
    _albumChanges.add(next);
  }

  /// A database nothing is ever read from: the timeline's factory only has to exist.
  static Drift? _db;

  CollectionsApp(this.context) {
    // The presentation context has a database of its own, on another connection.
    driftRuntimeOptions.dontWarnAboutMultipleDatabases = true;
  }

  String get ownUserId => context.currentUser.id;
  String get accountKey => accountKeyOf(ownUserId);

  /// Saves [collections] as what an earlier launch of the app left behind.
  Future<void> seed(List<SmartCollection> collections) => store.write(accountKey, collections).then((_) {
    store.writes = 0;
  });

  Future<List<SmartCollection>> stored() async => (await store.read(accountKey)).collections;

  List<Override> get overrides => [
    ...context.overrides,
    skylabServerUrlProvider.overrideWithValue(serverUrl),
    skylabLibraryScopeStoreProvider.overrideWithValue(scopeStore),
    skylabLibraryDirectoryProvider.overrideWith(() => directory),
    skylabSearchExecutorProvider.overrideWithValue(executor),
    smartCollectionStoreProvider.overrideWithValue(store),
    smartCollectionClockProvider.overrideWithValue(() => now),
    skylabCollectionThumbnailProvider.overrideWithValue(FakeThumbnail.new),
    skylabPickTextFileProvider.overrideWithValue(() async {
      picks++;
      final answer = picked;
      if (answer is Exception) {
        throw answer;
      }
      return answer as String?;
    }),
    skylabShareTextFileProvider.overrideWithValue(({required fileName, required text, origin}) async {
      shared.add((fileName: fileName, text: text));
    }),
    skylabEditCollectionProvider.overrideWithValue((context, collection) => edited.add(collection)),
    skylabNewCollectionProvider.overrideWithValue((context) => newRequests++),
    skylabAlbumsProvider.overrideWith((ref) async* {
      if (albums case final known?) {
        yield known;
      }
      yield* _albumChanges.stream;
    }),
    if (!realLibrarySheet)
      skylabCollectionLibrariesPickerProvider.overrideWithValue((
        context, {
        required title,
        required initial,
        required followsApp,
      }) async {
        libraryRequests.add((initial: initial, followsApp: followsApp));
        return libraryChoice;
      }),
    // The grid of results is the app's own timeline. It only needs somewhere to get its factory from.
    timelineFactoryProvider.overrideWith(
      (ref) => TimelineFactory(
        timelineRepository: (_db ??= Drift(
          DatabaseConnection(NativeDatabase.memory(), closeStreamsSynchronously: true),
        )).timelineRepository,
        settingsRepository: ref.watch(settingsProvider),
      ),
    ),
  ];

  /// Pumps [widget] as the only page of an app, with every override in one
  /// [ProviderScope], on a phone-sized surface. A widget that is not a page of
  /// its own is put on a [Scaffold], as the screen that hosts it would.
  Future<void> pump(
    WidgetTester tester,
    Widget widget, {
    bool isPage = false,
    List<Override> extra = const [],
    ThemeData? theme,
    double textScale = 1,
    bool settle = true,
  }) async {
    tester.view.physicalSize = const Size(1170, 2532);
    tester.view.devicePixelRatio = 3;
    addTearDown(tester.view.reset);

    await tester.pumpWidget(
      EasyLocalization(
        supportedLocales: locales.values.toList(),
        path: translationsPath,
        startLocale: locales.values.first,
        fallbackLocale: locales.values.first,
        saveLocale: false,
        useFallbackTranslations: true,
        assetLoader: const CodegenLoader(),
        child: ProviderScope(
          overrides: [...overrides, ...extra],
          child: Builder(
            builder: (context) => MaterialApp.router(
              debugShowCheckedModeBanner: false,
              theme: theme,
              localizationsDelegates: context.localizationDelegates,
              supportedLocales: context.supportedLocales,
              locale: context.locale,
              builder: (context, child) => MediaQuery(
                data: MediaQuery.of(context).copyWith(textScaler: TextScaler.linear(textScale)),
                child: child!,
              ),
              routerDelegate: _SinglePageDelegate(isPage ? widget : Scaffold(body: widget)),
              backButtonDispatcher: RootBackButtonDispatcher(),
            ),
          ),
        ),
      ),
    );
    if (settle) {
      await tester.pumpAndSettle();
    } else {
      await tester.pump();
    }
  }
}

extension CollectionsTester on WidgetTester {
  /// The container the widgets under test read their providers from.
  ProviderContainer get container => ProviderScope.containerOf(element(find.byType(Navigator).first));

  /// Taps an entry of the menu behind [menu].
  Future<void> chooseFromMenu(Finder menu, Key entry) async {
    await tap(menu);
    await pumpAndSettle();
    await tap(find.byKey(entry));
    await pumpAndSettle();
  }

  /// Whether a saved search that is written out in full has the section [id]
  /// (`search`, `libraries`, `albums`, `filters`, `order`, `limits`, `extra_0`).
  bool hasSavedSearchSection(String id) => find.byKey(Key('skylab_lines_$id')).evaluate().isNotEmpty;

  /// The heading of that section.
  String savedSearchHeading(String id) => _savedSearchTexts(id).first;

  /// The lines of that section, without its heading.
  List<String> savedSearchLines(String id) => _savedSearchTexts(id).skip(1).toList();

  List<String> _savedSearchTexts(String id) => [
    for (final text in widgetList<Text>(
      find.descendant(of: find.byKey(Key('skylab_lines_$id')), matching: find.byType(Text)),
    ))
      text.data!,
  ];
}
