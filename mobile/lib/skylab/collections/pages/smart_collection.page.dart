// SL-003 – one smart collection: what it looks for, and what it finds right now.
//
// Opening the page shows at once what is already known (name, conditions,
// libraries, the count and time of the last refresh) and runs the search. The
// results are shown with the app's own timeline grid, so everything a photo can
// do elsewhere (viewer, share, add to album, delete with the usual permissions)
// works here unchanged. Pulling down runs the search again.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/presentation/widgets/bottom_sheet/general_bottom_sheet.widget.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail.widget.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.widget.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_entry_points.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/collections/widgets/saved_search_details.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_cover.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_dialogs.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_labels.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/scoped_search_status.dart';
import 'package:immich_mobile/skylab/relevance/widgets/relevance_recovery.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/search_results.controller.dart';

enum _Action { details, edit, rename, duplicate, libraries, chooseCover, automaticCover, pin, refresh, delete }

/// How many of the loaded results are offered as a cover.
const _coverChoices = 120;

/// Pull-to-refresh must not react to the sheet of actions being dragged.
bool _isResultListScroll(ScrollNotification notification) =>
    notification.depth == 0 && notification.context?.findAncestorWidgetOfExactType<DraggableScrollableSheet>() == null;

class SmartCollectionPage extends ConsumerWidget {
  final String collectionId;

  const SmartCollectionPage({super.key, required this.collectionId});

  /// Runs the search again and keeps the current results on screen meanwhile.
  Future<void> _refresh(WidgetRef ref) async {
    final collection = ref.read(smartCollectionsProvider).byId(collectionId);
    if (collection != null) {
      await ref.read(smartCollectionResultsProvider(collectionId).notifier).run(collection.query, keepShowing: true);
    }
  }

  Future<void> _chooseLibraries(BuildContext context, WidgetRef ref, SmartCollection collection) async {
    final choice = await ref.read(skylabCollectionLibrariesPickerProvider)(
      context,
      title: context.t.skylab_collection_libraries_title,
      initial: collection.libraries.fixedScope ?? ref.read(skylabLibraryPrefsProvider).prefs.global,
      followsApp: collection.libraries.followsApp,
    );
    if (choice == null || !context.mounted) {
      return;
    }
    final scope = choice.scope;
    await guardCollectionChange(
      context,
      () => ref
          .read(smartCollectionsProvider.notifier)
          .update(
            collection.id,
            libraries: scope == null ? const CollectionLibraries.followApp() : CollectionLibraries.fixed(scope),
          ),
    );
  }

  Future<void> _run(BuildContext context, WidgetRef ref, SmartCollection collection, _Action action) async {
    final notifier = ref.read(smartCollectionsProvider.notifier);
    switch (action) {
      case _Action.details:
        await showSavedSearchDetails(context, collection.id);
      case _Action.edit:
        ref.read(skylabEditCollectionProvider)(context, collection);
      case _Action.rename:
        await renameCollection(context, ref, collection);
      case _Action.duplicate:
        final copy = await duplicateCollection(context, ref, collection);
        if (copy != null && context.mounted) {
          // The copy is what the user wants to work on next.
          await Navigator.of(
            context,
          ).pushReplacement(MaterialPageRoute<void>(builder: (_) => SmartCollectionPage(collectionId: copy.id)));
        }
      case _Action.libraries:
        await _chooseLibraries(context, ref, collection);
      case _Action.chooseCover:
        await Navigator.of(
          context,
        ).push(MaterialPageRoute<void>(builder: (_) => _ChooseCoverPage(collectionId: collection.id)));
      case _Action.automaticCover:
        await guardCollectionChange(context, () => notifier.setCover(collection.id, null));
      case _Action.pin:
        await setCollectionPinned(context, ref, collection, !collection.pinned);
      case _Action.refresh:
        await _refresh(ref);
      case _Action.delete:
        if (await deleteCollection(context, ref, collection) && context.mounted) {
          Navigator.of(context).pop();
        }
    }
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final loaded = ref.watch(smartCollectionsProvider.select((state) => state.loaded));
    final collection = ref.watch(smartCollectionProvider(collectionId));
    if (collection == null) {
      return Scaffold(
        appBar: AppBar(title: Text(context.t.skylab_collection_title)),
        body: Center(
          child: loaded
              ? Padding(
                  padding: const EdgeInsets.all(32),
                  child: Text(
                    context.t.skylab_collection_missing,
                    key: const Key('skylab_collection_missing'),
                    textAlign: TextAlign.center,
                  ),
                )
              : const CircularProgressIndicator(),
        ),
      );
    }

    final results = ref.watch(smartCollectionResultsProvider(collectionId));
    final controller = ref.read(smartCollectionResultsProvider(collectionId).notifier);
    void edit() => ref.read(skylabEditCollectionProvider)(context, collection);
    final header = _Header(collection: collection, results: results, onEdit: edit);

    // A run that never produced a first batch is started again as a whole, so
    // that it counts as a refresh. One that stopped part-way continues from there.
    void onContinue() => unawaited(results.refreshedAt == null ? _refresh(ref) : controller.loadMore(asked: true));

    return Scaffold(
      appBar: AppBar(
        title: Text(collection.name, overflow: TextOverflow.ellipsis),
        actions: [
          PopupMenuButton<_Action>(
            key: const Key('skylab_collection_menu'),
            tooltip: context.t.skylab_collection_more_actions,
            onSelected: (action) => unawaited(_run(context, ref, collection, action)),
            itemBuilder: (context) => [
              PopupMenuItem(
                key: const Key('skylab_collection_menu_details'),
                value: _Action.details,
                child: Text(context.t.skylab_collection_details),
              ),
              PopupMenuItem(
                key: const Key('skylab_collection_action_edit'),
                value: _Action.edit,
                child: Text(context.t.skylab_collection_edit_search),
              ),
              PopupMenuItem(
                key: const Key('skylab_collection_action_rename'),
                value: _Action.rename,
                child: Text(context.t.skylab_collection_rename),
              ),
              PopupMenuItem(
                key: const Key('skylab_collection_action_duplicate'),
                value: _Action.duplicate,
                child: Text(context.t.skylab_collection_duplicate),
              ),
              PopupMenuItem(
                key: const Key('skylab_collection_action_libraries'),
                value: _Action.libraries,
                child: Text(context.t.skylab_collection_libraries),
              ),
              PopupMenuItem(
                key: const Key('skylab_collection_action_choose_cover'),
                value: _Action.chooseCover,
                enabled: results.assets.isNotEmpty,
                child: Text(context.t.skylab_collection_choose_cover),
              ),
              if (collection.coverAssetId != null)
                PopupMenuItem(
                  key: const Key('skylab_collection_action_automatic_cover'),
                  value: _Action.automaticCover,
                  child: Text(context.t.skylab_collection_automatic_cover),
                ),
              PopupMenuItem(
                key: const Key('skylab_collection_action_pin'),
                value: _Action.pin,
                child: Text(collection.pinned ? context.t.skylab_collection_unpin : context.t.skylab_collection_pin),
              ),
              PopupMenuItem(
                key: const Key('skylab_collection_action_refresh'),
                value: _Action.refresh,
                child: Text(context.t.skylab_collection_refresh),
              ),
              PopupMenuItem(
                key: const Key('skylab_collection_action_delete'),
                value: _Action.delete,
                child: Text(context.t.skylab_collection_delete),
              ),
            ],
          ),
        ],
      ),
      body: RefreshIndicator(
        key: const Key('skylab_collection_refresh'),
        onRefresh: () => _refresh(ref),
        notificationPredicate: _isResultListScroll,
        child: results.assets.isEmpty
            ? _NoResults(
                collection: collection,
                results: results,
                header: header,
                onContinue: onContinue,
                onEdit: edit,
                onLibraries: () => unawaited(_chooseLibraries(context, ref, collection)),
              )
            // A new run gets a new grid. The timeline only reloads what it shows when the
            // number of results changes, and a refresh can bring different results in the
            // same number.
            : _ResultGrid(
                key: ValueKey(results.refreshedAt),
                collectionId: collectionId,
                results: results,
                header: header,
                onContinue: onContinue,
                onEdit: edit,
                onScrollEnd: () => unawaited(controller.loadMore()),
              ),
      ),
    );
  }
}

/// Everything above the results: the conditions, the libraries, how much was
/// found and when, and anything the user should know about this run.
class _Header extends ConsumerWidget {
  final SmartCollection collection;
  final SearchResultsState results;

  /// Opens the search for editing: the way out when the search names an album that is gone.
  final VoidCallback onEdit;

  const _Header({required this.collection, required this.results, required this.onEdit});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final t = context.t;
    final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final appScope = ref.watch(skylabLibraryPrefsProvider.select((state) => state.prefs.global));
    final status = results.status;
    final organisation = collection.query.advanced.organisation;
    // Albums are named as they are called today. Only a search that names one needs the list.
    final albums = organisation.albumIds.isEmpty ? null : ref.watch(skylabAlbumsProvider).valueOrNull;

    final conditions = describeCollectionQuery(context, collection.query, albums: albums);
    final libraries = switch (collection.libraries) {
      FollowAppLibraries() => t.skylab_collection_libraries_follow_now(
        libraries: libraryScopeLabel(context, appScope, ownUserId: ownUserId, directory: directory),
      ),
      FixedLibraries(:final scope) => t.skylab_collection_libraries_fixed(
        libraries: libraryScopeLabel(context, scope, ownUserId: ownUserId, directory: directory),
      ),
    };

    // What this run found, once it has found anything; until then what the last refresh recorded.
    final liveAt = results.refreshedAt;
    final cache = collection.cache;
    final exact = results.exactCount;
    final count = liveAt != null
        ? collectionCountLabel(context, count: exact ?? results.assets.length, exact: exact != null)
        : collectionCachedCountLabel(context, collection);
    final refreshedAt = liveAt ?? cache?.refreshedAt;

    final notices = [
      if (status.problem == ScopeProblem.noPartners)
        t.skylab_collection_status_no_partners
      else if (status.problem == ScopeProblem.nothingSelected)
        collection.libraries.followsApp
            ? t.skylab_collection_status_no_libraries_app
            : t.skylab_collection_status_no_libraries_fixed,
      if (status.hasFailed) t.skylab_collection_status_failed,
      if (status.isAtCandidateLimit)
        t.skylab_rel_limit_reached(count: status.relevance!.candidates)
      else if (status.isIncomplete)
        t.skylab_collection_status_partial(count: status.scanned),
      if (status.uncoveredOwnerIds.isNotEmpty)
        t.skylab_collection_status_uncovered(
          libraries: libraryNames(context, status.uncoveredOwnerIds, directory: directory),
        ),
    ];
    // Albums the search names that are gone, under the names they were saved with.
    final goneAlbums = unavailableAlbumsOf(organisation, status.unavailableAlbumIds);
    final notCovered = status.albumAssetsNotCovered;
    // Not problems, but things to know about how the results came about.
    final remarks = [
      if (relevanceSummary(context, status) case final summary?) ('relevance', summary),
      if (status.relevance?.reachesFarSide == false) ('relevance_partial', t.skylab_rel_partial_ranking),
      if (sortedCoverageNote(context, status) case final coverage?) ('sorted', coverage),
      // With nothing found there is nothing that could be in the wrong order.
      if (status.sortUnavailable && results.assets.isNotEmpty) ('sort_unavailable', t.skylab_search_sort_unavailable),
      if (notCovered > 0)
        (
          'album_members',
          organisation.albumsAny.length > 1
              ? t.skylab_search_note_album_members_many(count: notCovered)
              : t.skylab_search_note_album_members(count: notCovered),
        ),
    ];

    final detailStyle = context.textTheme.bodyMedium?.copyWith(color: context.colorScheme.onSurfaceVariant);
    Widget line(IconData icon, String text, {Key? key, Color? color}) => Padding(
      padding: const EdgeInsets.only(top: 6),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(top: 2),
            child: Icon(icon, size: 16, color: color ?? context.colorScheme.onSurfaceVariant),
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Text(text, key: key, style: detailStyle),
          ),
        ],
      ),
    );

    return Padding(
      key: const Key('skylab_collection_header'),
      padding: const EdgeInsets.fromLTRB(16, 4, 16, 12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (conditions.isEmpty)
            line(smartCollectionIcon, t.skylab_collection_no_conditions, key: const Key('skylab_collection_criteria'))
          else
            for (final (index, condition) in conditions.indexed)
              line(
                index == 0 ? smartCollectionIcon : Icons.add_rounded,
                condition,
                key: index == 0 ? const Key('skylab_collection_criteria') : null,
              ),
          line(Icons.photo_library_outlined, libraries, key: const Key('skylab_collection_libraries')),
          if (count != null || refreshedAt != null)
            line(
              Icons.update_rounded,
              [?count, if (refreshedAt != null) collectionRefreshedLabel(context, refreshedAt)].join(' · '),
              key: const Key('skylab_collection_count'),
            ),
          if (results.isLoading)
            Semantics(
              liveRegion: true,
              child: line(Icons.sync_rounded, t.skylab_collection_refreshing, key: const Key('skylab_collection_busy')),
            ),
          for (final notice in notices)
            Semantics(
              liveRegion: true,
              child: line(
                Icons.info_outline_rounded,
                notice,
                key: const Key('skylab_collection_status'),
                color: context.colorScheme.error,
              ),
            ),
          if (goneAlbums.isNotEmpty) ...[
            Semantics(
              liveRegion: true,
              child: line(
                Icons.info_outline_rounded,
                t.skylab_search_note_album_unavailable(
                  count: goneAlbums.length,
                  albums: albumNamesForMessage(context, goneAlbums),
                ),
                key: const Key('skylab_search_note_album_unavailable'),
                color: context.colorScheme.error,
              ),
            ),
            Padding(
              // Under the text of the note, past its icon.
              padding: const EdgeInsets.only(left: 12),
              child: TextButton(
                key: const Key('skylab_search_note_album_unavailable_action'),
                onPressed: onEdit,
                child: Text(t.skylab_collection_edit_search),
              ),
            ),
          ],
          for (final (id, remark) in remarks)
            line(Icons.info_outline_rounded, remark, key: Key('skylab_search_note_$id')),
        ],
      ),
    );
  }
}

/// The page while there is nothing to show in a grid: still loading, nothing
/// found, or a reason why nothing could be looked for.
class _NoResults extends StatelessWidget {
  final SmartCollection collection;
  final SearchResultsState results;
  final Widget header;
  final VoidCallback onContinue;
  final VoidCallback onEdit;
  final VoidCallback onLibraries;

  const _NoResults({
    required this.collection,
    required this.results,
    required this.header,
    required this.onContinue,
    required this.onEdit,
    required this.onLibraries,
  });

  @override
  Widget build(BuildContext context) {
    final t = context.t;
    final status = results.status;

    final IconData icon;
    final String message;
    String? actionLabel;
    VoidCallback? onAction;
    // Set for the one message that is not a kind of "no results", so that it can be told apart.
    Key? messageKind;
    final organisation = collection.query.advanced.organisation;
    if (collection.query.isEmpty) {
      icon = Icons.tune_rounded;
      message = t.skylab_collection_empty_no_conditions;
      actionLabel = t.skylab_collection_edit_search;
      onAction = onEdit;
    } else if (status.problem != ScopeProblem.none) {
      icon = Icons.photo_library_outlined;
      message = t.skylab_collection_empty_no_libraries;
      actionLabel = t.skylab_collection_libraries;
      onAction = onLibraries;
    } else if (status.hasFailed) {
      icon = Icons.cloud_off_rounded;
      message = t.skylab_collection_empty_failed;
      actionLabel = t.retry;
      onAction = onContinue;
    } else if (everyIncludedAlbumIsUnavailable(organisation, status.unavailableAlbumIds)) {
      // The search is limited to albums and every one of them is gone: nothing was searched.
      messageKind = const Key('skylab_search_album_gone');
      icon = Icons.photo_album_outlined;
      message = t.skylab_search_album_gone(
        count: organisation.albumsAny.length,
        albums: albumNamesForMessage(context, organisation.albumsAny),
      );
      actionLabel = t.skylab_collection_edit_search;
      onAction = onEdit;
    } else if (status.referenceUnavailable) {
      messageKind = const Key('skylab_search_reference_gone');
      icon = Icons.image_not_supported_outlined;
      message = t.skylab_similar_unavailable;
      actionLabel = t.skylab_collection_edit_search;
      onAction = onEdit;
    } else if (status.emptyReason != null && status.emptyReason != EmptyReason.stoppedEarly) {
      // Said as what it is. The saved setting is not loosened by the app: changing it is an
      // edit of the search.
      messageKind = Key('skylab_search_empty_${status.emptyReason!.name}');
      icon = status.emptyReason == EmptyReason.notRelevantEnough
          ? Icons.track_changes_rounded
          : Icons.search_off_rounded;
      message = describeEmptyReason(context, status)!;
      actionLabel = t.skylab_collection_edit_search;
      onAction = onEdit;
    } else if (status.isIncomplete) {
      icon = Icons.manage_search_rounded;
      message = status.isAtCandidateLimit
          ? t.skylab_rel_limit_reached(count: status.relevance!.candidates)
          : t.skylab_collection_empty_partial;
      actionLabel = status.isAtCandidateLimit ? t.skylab_rel_look_further : t.skylab_collection_keep_searching;
      onAction = onContinue;
    } else {
      icon = Icons.search_off_rounded;
      message = t.skylab_collection_empty;
    }

    return CustomScrollView(
      key: const Key('skylab_collection_no_results'),
      // Always scrollable, so pulling down to refresh works on an empty page too.
      physics: const AlwaysScrollableScrollPhysics(),
      slivers: [
        SliverToBoxAdapter(child: header),
        SliverFillRemaining(
          hasScrollBody: false,
          child: Padding(
            padding: const EdgeInsets.all(32),
            child: results.isLoading
                ? const Center(child: CircularProgressIndicator())
                : Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      Icon(icon, size: 56, color: context.colorScheme.onSurfaceVariant),
                      const SizedBox(height: 16),
                      KeyedSubtree(
                        key: messageKind,
                        child: Text(
                          message,
                          key: const Key('skylab_collection_empty_message'),
                          textAlign: TextAlign.center,
                          style: context.textTheme.bodyLarge?.copyWith(color: context.colorScheme.onSurfaceVariant),
                        ),
                      ),
                      if (actionLabel != null) ...[
                        const SizedBox(height: 12),
                        FilledButton.tonal(
                          key: const Key('skylab_collection_empty_action'),
                          onPressed: onAction,
                          child: Text(actionLabel),
                        ),
                      ],
                      // The closest of what did not qualify, to look at. Not results.
                      if (status.emptyReason != null && status.weaker.isNotEmpty) ...[
                        const SizedBox(height: 24),
                        WeakerMatchesStrip(assets: status.weaker, closest: true),
                      ],
                    ],
                  ),
          ),
        ),
      ],
    );
  }
}

/// The results in the app's timeline grid, with the header scrolling above them.
class _ResultGrid extends StatelessWidget {
  final String collectionId;
  final SearchResultsState results;
  final Widget header;

  /// The user asked to go on: retry, keep searching, more matches.
  final VoidCallback onContinue;

  /// Opens the saved search for editing: the way its relevance setting is changed.
  final VoidCallback onEdit;

  /// The list reached its end.
  final VoidCallback onScrollEnd;

  const _ResultGrid({
    super.key,
    required this.collectionId,
    required this.results,
    required this.header,
    required this.onContinue,
    required this.onEdit,
    required this.onScrollEnd,
  });

  bool _onScroll(ScrollUpdateNotification notification) {
    final metrics = notification.metrics;
    // A run that failed or stopped at its budget only goes on when the user asks for it.
    if (metrics.axis != Axis.vertical ||
        !_isResultListScroll(notification) ||
        results.status.hasFailed ||
        results.status.isIncomplete) {
      return false;
    }
    if (metrics.maxScrollExtent - metrics.pixels < metrics.viewportDimension) {
      onScrollEnd();
    }
    return false;
  }

  Widget? _footer(BuildContext context) {
    if (results.isLoading) {
      return const SliverToBoxAdapter(
        child: Padding(
          padding: EdgeInsets.all(32),
          child: Center(child: CircularProgressIndicator()),
        ),
      );
    }
    // What a saved search left out is shown; having it is an edit of the search, not a tap here.
    final attention = scopedSearchFooter(
      context,
      results.status,
      onContinue: onContinue,
      waysOut: RelevanceWaysOut(onAdjust: onEdit),
    );
    if (attention != null || results.hasMore) {
      return attention;
    }
    return SliverToBoxAdapter(
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 32),
        child: Center(
          child: Text(
            context.t.skylab_collection_end,
            style: context.textTheme.bodyMedium?.copyWith(color: context.colorScheme.onSurfaceVariant),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return NotificationListener<ScrollUpdateNotification>(
      onNotification: _onScroll,
      child: ProviderScope(
        overrides: [
          timelineServiceProvider.overrideWith((ref) {
            // A changed definition brings a new controller, and with it a new timeline.
            final controller = ref.watch(smartCollectionResultsProvider(collectionId).notifier);
            final service = ref
                .watch(timelineFactoryProvider)
                .fromAssetStream(
                  () => controller.mounted ? controller.assets : const [],
                  controller.assetCount,
                  TimelineOrigin.search,
                );
            ref.onDispose(service.dispose);
            return service;
          }),
        ],
        child: Timeline(
          key: const Key('skylab_collection_grid'),
          groupBy: GroupAssetsBy.none,
          appBar: null,
          bottomSheet: const GeneralBottomSheet(minChildSize: 0.20),
          snapToMonth: false,
          topSliverWidget: SliverToBoxAdapter(child: header),
          loadingWidget: SingleChildScrollView(child: header),
          bottomSliverWidget: _footer(context),
        ),
      ),
    );
  }
}

/// A plain grid of the first loaded results. Tapping one makes it the cover.
class _ChooseCoverPage extends ConsumerWidget {
  final String collectionId;

  const _ChooseCoverPage({required this.collectionId});

  Future<void> _choose(BuildContext context, WidgetRef ref, String assetId) async {
    final saved = await guardCollectionChange(
      context,
      () => ref.read(smartCollectionsProvider.notifier).setCover(collectionId, assetId),
    );
    if (saved != null && context.mounted) {
      Navigator.of(context).pop();
    }
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final assets = ref.watch(smartCollectionResultsProvider(collectionId).select((results) => results.assets));
    final choices = assets.take(_coverChoices).toList();
    final current = ref.watch(smartCollectionProvider(collectionId).select((collection) => collection?.coverAssetId));
    final thumbnail = ref.watch(skylabCollectionThumbnailProvider);

    return Scaffold(
      appBar: AppBar(title: Text(context.t.skylab_collection_choose_cover)),
      body: choices.isEmpty
          ? Center(
              child: Padding(
                padding: const EdgeInsets.all(32),
                child: Text(context.t.skylab_collection_cover_none, textAlign: TextAlign.center),
              ),
            )
          : GridView.builder(
              key: const Key('skylab_collection_cover_grid'),
              padding: EdgeInsets.fromLTRB(4, 4, 4, context.padding.bottom + 16),
              gridDelegate: const SliverGridDelegateWithMaxCrossAxisExtent(
                maxCrossAxisExtent: 130,
                mainAxisSpacing: 4,
                crossAxisSpacing: 4,
              ),
              itemCount: choices.length,
              itemBuilder: (_, index) {
                final asset = choices[index];
                final selected = asset.id == current;
                return Semantics(
                  button: true,
                  selected: selected,
                  label: context.t.skylab_collection_cover_option(position: index + 1),
                  excludeSemantics: true,
                  child: InkWell(
                    key: Key('skylab_collection_cover_option_${asset.id}'),
                    onTap: () => unawaited(_choose(context, ref, asset.id)),
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        Thumbnail(imageProvider: thumbnail(asset.id)),
                        if (selected)
                          DecoratedBox(
                            decoration: BoxDecoration(border: Border.all(color: context.primaryColor, width: 4)),
                            child: Align(
                              alignment: Alignment.topRight,
                              child: Padding(
                                padding: const EdgeInsets.all(6),
                                child: Icon(Icons.check_circle_rounded, color: context.primaryColor),
                              ),
                            ),
                          ),
                      ],
                    ),
                  ),
                );
              },
            ),
    );
  }
}
