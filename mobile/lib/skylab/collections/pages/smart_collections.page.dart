// SL-003 – the list of all smart collections.
//
// Everything the user can do to the list is here: open, reorder by dragging,
// pin, rename, duplicate, delete, import and export. The page shows what the
// last refresh of each collection recorded and never runs a search itself.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/extensions/theme_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/collections/skylab_files.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_entry_points.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_store.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_transfer.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/collections/widgets/saved_search_details.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_cover.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_dialogs.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_labels.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:logging/logging.dart';

final _log = Logger('SmartCollectionsPage');

enum _PageAction { import, export }

enum _RowAction { details, pin, rename, duplicate, delete }

/// How many skipped collections an import report names before it only counts them.
const _problemsListed = 5;

class SmartCollectionsPage extends ConsumerWidget {
  const SmartCollectionsPage({super.key});

  Future<void> _import(BuildContext context, WidgetRef ref) async {
    final t = context.t;
    final String? text;
    try {
      text = await ref.read(skylabPickTextFileProvider)();
    } on PlatformException catch (error) {
      if (error.code == skylabPickBusy) {
        return;
      }
      if (context.mounted) {
        await showCollectionNotice(
          context,
          title: t.skylab_collection_import_failed_title,
          message: error.code == skylabPickTooLarge
              ? t.skylab_collection_import_error_too_large
              : t.skylab_collection_import_error_unreadable,
        );
      }
      return;
    } on MissingPluginException catch (error, stack) {
      _log.severe('The file picker is not available', error, stack);
      if (context.mounted) {
        await showCollectionNotice(
          context,
          title: t.skylab_collection_import_failed_title,
          message: t.skylab_collection_import_error_unreadable,
        );
      }
      return;
    }
    if (text == null || !context.mounted) {
      return;
    }
    final picked = text;

    final result = await guardCollectionChange(
      context,
      () => ref.read(smartCollectionsProvider.notifier).importText(picked),
    );
    if (result == null || !context.mounted) {
      return;
    }

    final error = result.error;
    if (error != null) {
      await showCollectionNotice(
        context,
        title: t.skylab_collection_import_failed_title,
        message: switch (error) {
          SmartCollectionImportError.tooLarge => t.skylab_collection_import_error_too_large,
          SmartCollectionImportError.notJson => t.skylab_collection_import_error_not_json,
          SmartCollectionImportError.wrongFormat => t.skylab_collection_import_error_wrong_format,
          SmartCollectionImportError.newerVersion => t.skylab_collection_import_error_newer_version,
          SmartCollectionImportError.tooMany => t.skylab_collection_import_error_too_many(
            count: smartCollectionsImportMaxCount,
          ),
        },
      );
      return;
    }

    String reason(SmartCollectionImportIssue issue) => switch (issue) {
      SmartCollectionImportIssue.notACollection => t.skylab_collection_import_issue_not_a_collection,
      SmartCollectionImportIssue.name => t.skylab_collection_import_issue_name,
      SmartCollectionImportIssue.query => t.skylab_collection_import_issue_query,
      SmartCollectionImportIssue.libraries => t.skylab_collection_import_issue_libraries,
      SmartCollectionImportIssue.other => t.skylab_collection_import_issue_other,
    };
    final skipped = result.problems;
    final message = [
      if (result.collections.isEmpty && skipped.isEmpty)
        t.skylab_collection_import_nothing
      else
        t.skylab_collection_import_done(count: result.collections.length),
      if (skipped.isNotEmpty) ...[
        t.skylab_collection_import_skipped(count: skipped.length),
        for (final problem in skipped.take(_problemsListed))
          t.skylab_collection_import_skipped_item(
            name: problem.name ?? t.skylab_collection_import_position(position: problem.position),
            reason: reason(problem.issue),
          ),
        if (skipped.length > _problemsListed)
          t.skylab_collection_import_skipped_more(count: skipped.length - _problemsListed),
      ],
      if (result.collections.isNotEmpty) t.skylab_collection_import_note,
    ].join('\n\n');
    await showCollectionNotice(context, title: t.skylab_collection_import_title, message: message);
  }

  Future<void> _export(BuildContext context, WidgetRef ref) async {
    final t = context.t;
    if (ref.read(smartCollectionsProvider).collections.isEmpty) {
      await showCollectionNotice(
        context,
        title: t.skylab_collection_export_title,
        message: t.skylab_collection_export_nothing,
      );
      return;
    }
    // iPad anchors the share sheet to the place it was asked for.
    final box = context.findRenderObject() as RenderBox?;
    final origin = box == null || !box.hasSize ? null : box.localToGlobal(Offset.zero) & box.size;
    try {
      final text = await ref.read(smartCollectionsProvider.notifier).exportText();
      await ref.read(skylabShareTextFileProvider)(
        fileName: smartCollectionsExportFileName(ref.read(smartCollectionClockProvider)()),
        text: text,
        origin: origin,
      );
    } on Exception catch (error, stack) {
      _log.severe('Could not export the smart collections', error, stack);
      if (context.mounted) {
        await showCollectionNotice(
          context,
          title: t.skylab_collection_export_title,
          message: t.skylab_collection_export_failed,
        );
      }
    }
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final state = ref.watch(smartCollectionsProvider);
    final collections = state.ordered;
    final notifier = ref.read(smartCollectionsProvider.notifier);

    final header = _ListHeader(state: state);

    return Scaffold(
      appBar: AppBar(
        title: Text(context.t.skylab_collection_section_title),
        actions: [
          if (state.canSave)
            IconButton(
              key: const Key('skylab_collection_list_new'),
              tooltip: context.t.skylab_collection_new_semantics,
              onPressed: () => ref.read(skylabNewCollectionProvider)(context),
              icon: const Icon(Icons.add_rounded),
            ),
          // The builder gives the menu button's own place to the share sheet.
          Builder(
            builder: (buttonContext) => PopupMenuButton<_PageAction>(
              key: const Key('skylab_collection_list_menu'),
              tooltip: context.t.skylab_collection_more_actions,
              onSelected: (action) => unawaited(switch (action) {
                _PageAction.import => _import(buttonContext, ref),
                _PageAction.export => _export(buttonContext, ref),
              }),
              itemBuilder: (context) => [
                PopupMenuItem(
                  key: const Key('skylab_collection_import'),
                  value: _PageAction.import,
                  enabled: state.canSave,
                  child: Text(context.t.skylab_collection_import),
                ),
                PopupMenuItem(
                  key: const Key('skylab_collection_export'),
                  value: _PageAction.export,
                  child: Text(context.t.skylab_collection_export),
                ),
              ],
            ),
          ),
        ],
      ),
      body: !state.loaded
          ? const Center(child: CircularProgressIndicator())
          : ReorderableListView.builder(
              key: const Key('skylab_collection_list'),
              padding: EdgeInsets.only(bottom: context.padding.bottom + 24),
              buildDefaultDragHandles: false,
              header: header,
              itemCount: collections.length,
              onReorderItem: (from, to) => unawaited(guardCollectionChange(context, () => notifier.reorder(from, to))),
              itemBuilder: (context, index) {
                final collection = collections[index];
                return _CollectionRow(key: ValueKey(collection.id), collection: collection, index: index);
              },
            ),
    );
  }
}

/// What the list says before its rows: what smart collections are, and
/// anything that went wrong reading them.
class _ListHeader extends StatelessWidget {
  final SmartCollectionsState state;

  const _ListHeader({required this.state});

  @override
  Widget build(BuildContext context) {
    final problem = switch (state.problem) {
      SmartCollectionStoreProblem.damaged => context.t.skylab_collection_problem_damaged,
      SmartCollectionStoreProblem.newerVersion => context.t.skylab_collection_problem_newer_version,
      SmartCollectionStoreProblem.unreadable => context.t.skylab_collection_problem_unreadable,
      null => null,
    };
    final noteStyle = context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceVariant);

    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(context.t.skylab_collection_about, key: const Key('skylab_collection_about'), style: noteStyle),
          for (final notice in [
            ?problem,
            if (state.skipped > 0) context.t.skylab_collection_problem_skipped(count: state.skipped),
          ])
            Padding(
              padding: const EdgeInsets.only(top: 12),
              child: Semantics(
                liveRegion: true,
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Icon(Icons.info_outline_rounded, size: 18, color: context.colorScheme.error),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        notice,
                        key: const Key('skylab_collection_storage_notice'),
                        style: context.textTheme.bodySmall,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          if (state.collections.isEmpty && state.canSave)
            Padding(
              padding: const EdgeInsets.only(top: 32),
              child: Center(
                child: Text(
                  context.t.skylab_collection_list_empty,
                  key: const Key('skylab_collection_list_empty'),
                  textAlign: TextAlign.center,
                  style: context.textTheme.bodyLarge?.copyWith(color: context.colorScheme.onSurfaceVariant),
                ),
              ),
            ),
        ],
      ),
    );
  }
}

class _CollectionRow extends ConsumerWidget {
  final SmartCollection collection;
  final int index;

  const _CollectionRow({super.key, required this.collection, required this.index});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    // Albums are named as they are called today. Only a search that names one needs the list,
    // which the app's database keeps: reading it is not a search.
    final albums = collection.query.advanced.organisation.albumIds.isEmpty
        ? null
        : ref.watch(skylabAlbumsProvider).valueOrNull;
    final count = collectionCachedCountLabel(context, collection);
    final cache = collection.cache;
    final refreshed = cache == null
        ? context.t.skylab_collection_never_refreshed
        : collectionRefreshedLabel(context, cache.refreshedAt);
    final libraries = collectionLibrariesLabel(
      context,
      collection.libraries,
      ownUserId: ownUserId,
      directory: directory,
    );
    final detailStyle = context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceSecondary);

    // Three things to touch, side by side: the collection itself, its menu and
    // the handle it is dragged by. To a screen reader the first reads as one item.
    return Row(
      key: Key('skylab_collection_row_${collection.id}'),
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Expanded(
          child: InkWell(
            key: Key('skylab_collection_open_${collection.id}'),
            onTap: () => unawaited(openSmartCollection(context, collection.id)),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 0, 8),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  SizedBox.square(
                    dimension: 72,
                    child: SmartCollectionCover(assetId: collection.effectiveCoverAssetId),
                  ),
                  const SizedBox(width: 16),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            if (collection.pinned)
                              Padding(
                                padding: const EdgeInsets.only(right: 4),
                                child: Icon(
                                  Icons.push_pin_rounded,
                                  key: Key('skylab_collection_pinned_${collection.id}'),
                                  size: 16,
                                  color: context.primaryColor,
                                  semanticLabel: context.t.skylab_collection_pinned,
                                ),
                              ),
                            Flexible(
                              child: Text(
                                collection.name,
                                maxLines: 2,
                                overflow: TextOverflow.ellipsis,
                                style: context.textTheme.titleSmall?.copyWith(fontWeight: FontWeight.w600),
                              ),
                            ),
                          ],
                        ),
                        Text(
                          collectionSummary(context, collection.query, albums: albums),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: detailStyle,
                        ),
                        Text(libraries, maxLines: 1, overflow: TextOverflow.ellipsis, style: detailStyle),
                        Text(
                          [?count, refreshed].join(' · '),
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: detailStyle,
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
        PopupMenuButton<_RowAction>(
          key: Key('skylab_collection_row_menu_${collection.id}'),
          tooltip: context.t.skylab_collection_actions_for(name: collection.name),
          onSelected: (action) => unawaited(switch (action) {
            _RowAction.details => showSavedSearchDetails(context, collection.id),
            _RowAction.pin => setCollectionPinned(context, ref, collection, !collection.pinned),
            _RowAction.rename => renameCollection(context, ref, collection),
            _RowAction.duplicate => duplicateCollection(context, ref, collection),
            _RowAction.delete => deleteCollection(context, ref, collection),
          }),
          itemBuilder: (context) => [
            PopupMenuItem(
              key: const Key('skylab_collection_menu_details'),
              value: _RowAction.details,
              child: Text(context.t.skylab_collection_details),
            ),
            PopupMenuItem(
              key: const Key('skylab_collection_action_pin'),
              value: _RowAction.pin,
              child: Text(collection.pinned ? context.t.skylab_collection_unpin : context.t.skylab_collection_pin),
            ),
            PopupMenuItem(
              key: const Key('skylab_collection_action_rename'),
              value: _RowAction.rename,
              child: Text(context.t.skylab_collection_rename),
            ),
            PopupMenuItem(
              key: const Key('skylab_collection_action_duplicate'),
              value: _RowAction.duplicate,
              child: Text(context.t.skylab_collection_duplicate),
            ),
            PopupMenuItem(
              key: const Key('skylab_collection_action_delete'),
              value: _RowAction.delete,
              child: Text(context.t.skylab_collection_delete),
            ),
          ],
        ),
        ReorderableDragStartListener(
          index: index,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(4, 12, 16, 12),
            child: Icon(
              Icons.drag_handle_rounded,
              key: Key('skylab_collection_drag_${collection.id}'),
              color: context.colorScheme.onSurfaceVariant,
              semanticLabel: context.t.skylab_collection_reorder,
            ),
          ),
        ),
      ],
    );
  }
}
