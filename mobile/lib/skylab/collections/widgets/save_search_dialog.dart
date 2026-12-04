// SL-003 – saving a search as a smart collection.
//
// The dialog asks for two things only: a name, and whether the collection keeps
// the libraries the search was made with or follows whatever is chosen for the
// whole app. The second question matters, because the answer decides what the
// collection shows after the app-wide choice changes.

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_dialogs.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:logging/logging.dart';

final _log = Logger('SaveSearchDialog');

/// Whether the dialog starts on "always these libraries".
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

/// Asks for a name and how libraries are handled, then saves [query] as a
/// smart collection: a new one, or with [editing] the changes to that one.
///
/// [searchScope] is what the search covered, and [searchScopeIsOwnChoice] says
/// whether that was chosen for the search itself rather than taken from the
/// app-wide choice. Returns the saved collection, or null when the user cancelled.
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
  late bool _fixed = saveSearchStartsFixed(
    searchScope: widget.searchScope,
    searchScopeIsOwnChoice: widget.searchScopeIsOwnChoice,
    editing: widget.editing,
  );
  String? _nameError;
  String? _saveError;
  bool _saving = false;

  @override
  void dispose() {
    _name.dispose();
    super.dispose();
  }

  Future<void> _save() async {
    if (_saving) {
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
    final libraries = _fixed ? CollectionLibraries.fixed(widget.searchScope) : const CollectionLibraries.followApp();
    final editing = widget.editing;
    try {
      final saved = editing == null
          ? await notifier.create(name: _name.text, query: widget.query, libraries: libraries)
          : await notifier.update(editing.id, name: _name.text, query: widget.query, libraries: libraries);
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
    final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final libraries = libraryScopeLabel(context, widget.searchScope, ownUserId: ownUserId, directory: directory);
    final noteStyle = context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceVariant);

    return AlertDialog(
      key: const Key('skylab_collection_save_dialog'),
      scrollable: true,
      title: Text(
        widget.editing == null
            ? context.t.skylab_collection_save_title
            : context.t.skylab_collection_save_changes_title,
      ),
      contentPadding: const EdgeInsets.fromLTRB(8, 16, 8, 0),
      content: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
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
              onSubmitted: _save,
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
            child: Text(context.t.skylab_collection_save_libraries, style: context.textTheme.titleSmall),
          ),
          RadioGroup<bool>(
            groupValue: _fixed,
            onChanged: (value) => setState(() => _fixed = value ?? _fixed),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                RadioListTile<bool>(
                  key: const Key('skylab_collection_save_follow'),
                  value: false,
                  contentPadding: const EdgeInsets.symmetric(horizontal: 4),
                  title: Text(context.t.skylab_collection_save_follow),
                  subtitle: Text(context.t.skylab_collection_save_follow_note),
                ),
                RadioListTile<bool>(
                  key: const Key('skylab_collection_save_fixed'),
                  value: true,
                  contentPadding: const EdgeInsets.symmetric(horizontal: 4),
                  title: Text(context.t.skylab_collection_save_fixed(libraries: libraries)),
                  subtitle: Text(context.t.skylab_collection_save_fixed_note),
                ),
              ],
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 0),
            child: Text(context.t.skylab_collection_device_only_short, style: noteStyle),
          ),
          if (_saveError != null)
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
              child: Semantics(
                liveRegion: true,
                child: Text(
                  _saveError!,
                  key: const Key('skylab_collection_save_error'),
                  style: context.textTheme.bodySmall?.copyWith(color: context.colorScheme.error),
                ),
              ),
            ),
        ],
      ),
      actions: [
        TextButton(
          key: const Key('skylab_collection_save_cancel'),
          onPressed: () => context.pop(),
          child: Text(context.t.cancel),
        ),
        TextButton(
          key: const Key('skylab_collection_save'),
          onPressed: _saving ? null : _save,
          child: Text(context.t.save),
        ),
      ],
    );
  }
}
