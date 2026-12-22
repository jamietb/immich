// SL-003 – saving a search as a smart collection.
//
// The dialog asks for a name and shows what is about to be saved. The search
// itself (its text and the filters of the search screen) is always saved. The
// libraries, the advanced filters and the order are each a tick box: ticked,
// that part is saved with the search; unticked, it is simply not part of the
// saved search (it follows the app's libraries, has no advanced filter, comes
// in the default order). "Everything that will be saved" lists the definition
// exactly as it will be stored, and follows the tick boxes.

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/collections/widgets/saved_search_lines.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_dialogs.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_labels.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:logging/logging.dart';

final _log = Logger('SaveSearchDialog');

/// How many advanced filters the dialog names before it says "and 2 more".
const _filtersNamed = 3;

/// Whether the dialog starts with "Libraries" ticked: always these libraries.
///
/// A new collection keeps the libraries of the search when the search had
/// libraries of its own or was narrowed; otherwise it follows the app. A
/// collection that already follows the app keeps doing so while it is edited,
/// unless libraries were chosen for it on the search screen.
@visibleForTesting
bool saveSearchStartsFixed({
  required LibraryScope searchScope,
  required bool searchScopeIsOwnChoice,
  required SmartCollection? editing,
}) {
  if (editing != null && editing.libraries.followsApp) {
    return searchScopeIsOwnChoice;
  }
  return searchScopeIsOwnChoice || !searchScope.isAll;
}

/// Asks for a name and what to keep, then saves [query] as a smart collection:
/// a new one, or with [editing] either the changes to that one ("Update") or a
/// new one beside it ("Save as new"), which leaves [editing] as it was.
///
/// [searchScope] is what the search covered, and [searchScopeIsOwnChoice] says
/// whether that was chosen for the search itself rather than taken from the
/// app-wide choice. Returns the saved collection (compare its ID with
/// [editing]'s to tell an update from a new one), or null when the user cancelled.
Future<SmartCollection?> showSaveSearchDialog(
  BuildContext context, {
  required SkylabQuery query,
  required LibraryScope searchScope,
  required bool searchScopeIsOwnChoice,
  SmartCollection? editing,
}) => showDialog<SmartCollection>(
  context: context,
  builder: (_) => _SaveSearchDialog(
    query: query,
    searchScope: searchScope,
    searchScopeIsOwnChoice: searchScopeIsOwnChoice,
    editing: editing,
  ),
);

class _SaveSearchDialog extends ConsumerStatefulWidget {
  final SkylabQuery query;
  final LibraryScope searchScope;
  final bool searchScopeIsOwnChoice;
  final SmartCollection? editing;

  const _SaveSearchDialog({
    required this.query,
    required this.searchScope,
    required this.searchScopeIsOwnChoice,
    required this.editing,
  });

  @override
  ConsumerState<_SaveSearchDialog> createState() => _SaveSearchDialogState();
}

class _SaveSearchDialogState extends ConsumerState<_SaveSearchDialog> {
  late final TextEditingController _name = TextEditingController(text: widget.editing?.name ?? '');
  late bool _keepLibraries = saveSearchStartsFixed(
    searchScope: widget.searchScope,
    searchScopeIsOwnChoice: widget.searchScopeIsOwnChoice,
    editing: widget.editing,
  );
  late bool _keepFilters = _hasFilters;
  late bool _keepOrder = _hasOrder;
  bool _showDetails = false;
  String? _nameError;
  String? _saveError;
  bool _saving = false;

  bool get _hasFilters => !widget.query.advanced.isEmpty;

  bool get _hasOrder => widget.query.sort != SearchSort.automatic;

  /// Only a search that names albums needs the app's list of albums.
  bool get _namesAlbums => widget.query.advanced.organisation.albumIds.isNotEmpty;

  /// The search as it will be saved: without the parts that are not ticked, and
  /// with every album under the name it has today when [albums] is known.
  SkylabQuery _definition(Map<String, String>? albums) {
    var advanced = _keepFilters ? widget.query.advanced : AdvancedCriteria.none;
    if (albums != null && advanced.organisation.albumIds.isNotEmpty) {
      advanced = advanced.copyWith(organisation: advanced.organisation.withAlbumNames(albums));
    }
    // A copy with two parts changed, so that every other part of the search is saved as it is:
    // the relevance setting and what was taken out by hand (SL-005), and whatever comes later.
    return widget.query.copyWith(
      advanced: advanced,
      sort: _keepOrder ? widget.query.sort : SearchSort.automatic,
      // The second order belongs to the first.
      thenBy: _keepOrder ? null : () => null,
    );
  }

  CollectionLibraries get _libraries =>
      _keepLibraries ? CollectionLibraries.fixed(widget.searchScope) : const CollectionLibraries.followApp();

  @override
  void dispose() {
    _name.dispose();
    super.dispose();
  }

  /// Saves the definition. With [asNew] a collection that is being edited is
  /// left alone and a new one is made beside it.
  Future<void> _save({required bool asNew}) async {
    if (_saving) {
      return;
    }
    final query = _definition(_namesAlbums ? ref.read(skylabAlbumsProvider).valueOrNull : null);
    if (query.isEmpty) {
      // The buttons are disabled; this is the keyboard's "done".
      return;
    }
    final nameError = collectionNameError(context, _name.text);
    if (nameError != null) {
      setState(() => _nameError = nameError);
      return;
    }
    setState(() {
      _saving = true;
      _saveError = null;
    });

    final notifier = ref.read(smartCollectionsProvider.notifier);
    final libraries = _libraries;
    final editing = widget.editing;
    try {
      final SmartCollection? saved;
      if (editing == null) {
        saved = await notifier.create(name: _name.text, query: query, libraries: libraries);
      } else if (asNew) {
        // The names that are taken are only known once the stored collections have been read.
        await notifier.ready;
        if (!mounted) {
          return;
        }
        // Two collections with one name could not be told apart: the new one gets a number.
        final name = uniqueCollectionName(
          normaliseCollectionName(_name.text) ?? _name.text,
          ref.read(smartCollectionsProvider).collections.map((collection) => collection.name),
        );
        saved = await notifier.create(name: name, query: query, libraries: libraries);
      } else {
        saved = await notifier.update(editing.id, name: _name.text, query: query, libraries: libraries);
      }
      if (!mounted) {
        return;
      }
      if (saved == null) {
        // The collection was deleted while its search was being edited.
        setState(() {
          _saving = false;
          _saveError = context.t.skylab_collection_missing;
        });
        return;
      }
      context.pop(saved);
    } on Exception catch (error, stack) {
      _log.warning('Could not save the smart collection', error, stack);
      if (mounted) {
        setState(() {
          _saving = false;
          _saveError = collectionFailureMessage(context, error);
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final t = context.t;
    final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final albums = _namesAlbums ? ref.watch(skylabAlbumsProvider).valueOrNull : null;
    final editing = widget.editing;
    final definition = _definition(albums);
    final nothingToSave = definition.isEmpty;
    final canSave = !_saving && !nothingToSave;

    final scheme = context.colorScheme;
    final noteStyle = context.textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant);

    final base = widget.query.base;
    final searchSummary = [
      describeSearchText(context, base) ?? t.skylab_lines_no_text,
      ...describeBaseFilters(context, base),
    ].join(' · ');

    final filters = describeCriteria(context, widget.query.advanced, albums: albums);
    final named = filters.take(_filtersNamed).join(' · ');
    final filtersSummary = filters.isEmpty
        ? t.skylab_lines_no_filters
        : filters.length > _filtersNamed
        ? t.skylab_lines_more(items: named, count: filters.length - _filtersNamed)
        : named;

    final librariesSummary = _keepLibraries
        ? t.skylab_collection_save_fixed(
            libraries: libraryScopeLabel(context, widget.searchScope, ownUserId: ownUserId, directory: directory),
          )
        : t.skylab_collection_save_follow_note;

    Widget keep({
      required String key,
      required String summaryKey,
      required String title,
      required String summary,
      required bool value,
      required ValueChanged<bool>? onChanged,
    }) => CheckboxListTile(
      key: Key(key),
      value: value,
      onChanged: onChanged == null ? null : (ticked) => onChanged(ticked ?? false),
      controlAffinity: ListTileControlAffinity.leading,
      // Compact rows: with the keyboard up there is room for little, and all three choices
      // should be in view.
      dense: true,
      visualDensity: VisualDensity.compact,
      contentPadding: const EdgeInsets.symmetric(horizontal: 4),
      title: Text(title),
      subtitle: Text(summary, key: Key(summaryKey)),
    );

    return AlertDialog(
      key: const Key('skylab_collection_save_dialog'),
      scrollable: true,
      title: Text(editing == null ? t.skylab_collection_save_title : t.skylab_collection_save_changes_title),
      contentPadding: const EdgeInsets.fromLTRB(8, 16, 8, 0),
      content: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (editing != null)
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
              child: Text(
                t.skylab_save_editing_note(name: editing.name),
                key: const Key('skylab_save_editing_note'),
                style: context.textTheme.bodyMedium,
              ),
            ),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: CollectionNameField(
              key: const Key('skylab_collection_name_field'),
              controller: _name,
              errorText: _nameError,
              onChanged: (_) {
                if (_nameError != null) {
                  setState(() => _nameError = null);
                }
              },
              // A saved search that is being edited has its name: the keyboard stays down and the
              // whole dialog is in view. "Done" on the keyboard only puts the keyboard away. It
              // does not save: what is saved, and whether as an update or as a new saved search,
              // is chosen with the dialog's own controls.
              autofocus: editing == null,
              onSubmitted: () => FocusScope.of(context).unfocus(),
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
            child: Semantics(header: true, child: Text(t.skylab_save_what, style: context.textTheme.titleSmall)),
          ),
          // The search itself has no tick box: there is no saved search without it.
          MergeSemantics(
            child: ListTile(
              dense: true,
              visualDensity: VisualDensity.compact,
              contentPadding: const EdgeInsets.symmetric(horizontal: 4),
              // As wide as the tick boxes below, so that the texts line up.
              leading: SizedBox.square(
                dimension: 40,
                child: Icon(Icons.search_rounded, color: scheme.primary, semanticLabel: t.skylab_save_search_always),
              ),
              title: Text(t.skylab_lines_search),
              subtitle: Text(searchSummary, key: const Key('skylab_save_summary_search')),
            ),
          ),
          keep(
            key: 'skylab_save_keep_libraries',
            summaryKey: 'skylab_save_summary_libraries',
            title: t.skylab_collection_save_libraries,
            summary: librariesSummary,
            value: _keepLibraries,
            onChanged: (ticked) => setState(() => _keepLibraries = ticked),
          ),
          keep(
            key: 'skylab_save_keep_filters',
            summaryKey: 'skylab_save_summary_filters',
            title: t.skylab_lines_filters(count: filters.length),
            summary: filtersSummary,
            value: _keepFilters,
            onChanged: _hasFilters ? (ticked) => setState(() => _keepFilters = ticked) : null,
          ),
          keep(
            key: 'skylab_save_keep_order',
            summaryKey: 'skylab_save_summary_order',
            title: t.skylab_lines_order,
            summary: describeSort(context, widget.query.sort),
            value: _keepOrder,
            onChanged: _hasOrder ? (ticked) => setState(() => _keepOrder = ticked) : null,
          ),
          Semantics(
            button: true,
            expanded: _showDetails,
            child: InkWell(
              key: const Key('skylab_save_details'),
              onTap: () => setState(() => _showDetails = !_showDetails),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                child: Row(
                  children: [
                    Expanded(child: Text(t.skylab_save_details, style: context.textTheme.titleSmall)),
                    Icon(_showDetails ? Icons.expand_less : Icons.expand_more, color: scheme.onSurfaceVariant),
                  ],
                ),
              ),
            ),
          ),
          if (_showDetails)
            Padding(
              key: const Key('skylab_save_details_body'),
              padding: const EdgeInsets.fromLTRB(16, 0, 16, 0),
              child: SavedSearchLines(query: definition, libraries: _libraries),
            ),
          if (nothingToSave)
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 4, 16, 4),
              child: Semantics(
                liveRegion: true,
                child: Text(
                  t.skylab_save_nothing,
                  key: const Key('skylab_save_nothing'),
                  style: context.textTheme.bodySmall?.copyWith(color: scheme.error),
                ),
              ),
            ),
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 0),
            child: Text(t.skylab_collection_device_only_short, style: noteStyle),
          ),
          if (_saveError != null)
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
              child: Semantics(
                liveRegion: true,
                child: Text(
                  _saveError!,
                  key: const Key('skylab_collection_save_error'),
                  style: context.textTheme.bodySmall?.copyWith(color: scheme.error),
                ),
              ),
            ),
        ],
      ),
      actions: [
        TextButton(
          key: const Key('skylab_collection_save_cancel'),
          onPressed: () => context.pop(),
          child: Text(t.cancel),
        ),
        if (editing != null)
          TextButton(
            key: const Key('skylab_collection_save_as_new'),
            onPressed: canSave ? () => _save(asNew: true) : null,
            child: Text(t.skylab_collection_save_as_new),
          ),
        TextButton(
          key: const Key('skylab_collection_save'),
          onPressed: canSave ? () => _save(asNew: false) : null,
          child: Text(editing == null ? t.save : t.skylab_collection_update),
        ),
      ],
    );
  }
}
