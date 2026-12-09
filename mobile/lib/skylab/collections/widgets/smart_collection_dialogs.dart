// SL-003 – the small dialogs and the actions the smart collection screens share:
// rename, duplicate, pin, delete, and saying so when a change could not be kept.

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_store.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:logging/logging.dart';

final _log = Logger('SmartCollectionActions');

/// What is wrong with [text] as the name of a smart collection, or null when it is fine.
String? collectionNameError(BuildContext context, String text) {
  if (text.trim().isEmpty) {
    return context.t.skylab_collection_name_required;
  }
  return normaliseCollectionName(text) == null
      ? context.t.skylab_collection_name_invalid(count: smartCollectionNameMaxLength)
      : null;
}

/// The text field for a collection's name, used when saving and when renaming.
class CollectionNameField extends StatelessWidget {
  final TextEditingController controller;
  final String? errorText;
  final ValueChanged<String>? onChanged;
  final VoidCallback? onSubmitted;

  /// Whether the keyboard comes up with the dialog. Not when there is more in the dialog to
  /// look at than the name: the keyboard would cover it.
  final bool autofocus;

  const CollectionNameField({
    super.key,
    required this.controller,
    this.errorText,
    this.onChanged,
    this.onSubmitted,
    this.autofocus = true,
  });

  @override
  Widget build(BuildContext context) => TextField(
    controller: controller,
    autofocus: autofocus,
    maxLength: smartCollectionNameMaxLength,
    textCapitalization: TextCapitalization.sentences,
    textInputAction: TextInputAction.done,
    onChanged: onChanged,
    onSubmitted: (_) => onSubmitted?.call(),
    decoration: InputDecoration(
      labelText: context.t.skylab_collection_name_label,
      errorText: errorText,
      errorMaxLines: 3,
      border: const OutlineInputBorder(),
    ),
  );
}

/// Tells the user something and waits until it has been read.
Future<void> showCollectionNotice(BuildContext context, {required String title, required String message}) =>
    showDialog<void>(
      context: context,
      builder: (context) => AlertDialog(
        key: const Key('skylab_collection_notice'),
        title: Text(title),
        content: SingleChildScrollView(child: Text(message)),
        actions: [
          TextButton(
            key: const Key('skylab_collection_notice_close'),
            onPressed: () => context.pop(),
            child: Text(context.t.close),
          ),
        ],
      ),
    );

/// Why a change was not kept, in words for the user.
String collectionFailureMessage(BuildContext context, Object error) => switch (error) {
  SmartCollectionStoreException(problem: SmartCollectionStoreProblem.newerVersion) =>
    context.t.skylab_collection_problem_newer_version,
  _ => context.t.skylab_collection_save_failed,
};

/// Runs a change to the smart collections. If it cannot be kept, the user is
/// told and null is returned; the screens then show what is really stored.
Future<T?> guardCollectionChange<T>(BuildContext context, Future<T> Function() change) async {
  try {
    return await change();
  } on Exception catch (error, stack) {
    _log.warning('A change to the smart collections was not kept', error, stack);
    if (context.mounted) {
      await showCollectionNotice(
        context,
        title: context.t.skylab_collection_save_failed_title,
        message: collectionFailureMessage(context, error),
      );
    }
    return null;
  }
}

class _RenameDialog extends StatefulWidget {
  final String initial;

  const _RenameDialog({required this.initial});

  @override
  State<_RenameDialog> createState() => _RenameDialogState();
}

class _RenameDialogState extends State<_RenameDialog> {
  late final TextEditingController _name = TextEditingController(text: widget.initial);
  String? _error;

  @override
  void dispose() {
    _name.dispose();
    super.dispose();
  }

  void _save() {
    final error = collectionNameError(context, _name.text);
    if (error != null) {
      setState(() => _error = error);
      return;
    }
    context.pop(normaliseCollectionName(_name.text));
  }

  @override
  Widget build(BuildContext context) => AlertDialog(
    title: Text(context.t.skylab_collection_rename_title),
    content: SingleChildScrollView(
      child: CollectionNameField(
        key: const Key('skylab_collection_rename_field'),
        controller: _name,
        errorText: _error,
        onChanged: (_) {
          if (_error != null) {
            setState(() => _error = null);
          }
        },
        onSubmitted: _save,
      ),
    ),
    actions: [
      TextButton(
        key: const Key('skylab_collection_rename_cancel'),
        onPressed: () => context.pop(),
        child: Text(context.t.cancel),
      ),
      TextButton(key: const Key('skylab_collection_rename_save'), onPressed: _save, child: Text(context.t.save)),
    ],
  );
}

/// Asks for a new name and saves it. Returns the renamed collection, or null
/// when the user cancelled or the change could not be kept.
Future<SmartCollection?> renameCollection(BuildContext context, WidgetRef ref, SmartCollection collection) async {
  final name = await showDialog<String>(
    context: context,
    builder: (_) => _RenameDialog(initial: collection.name),
  );
  if (name == null || !context.mounted) {
    return null;
  }
  return guardCollectionChange<SmartCollection?>(
    context,
    () => ref.read(smartCollectionsProvider.notifier).rename(collection.id, name),
  );
}

/// Adds a copy of [collection] right after it and returns the copy.
Future<SmartCollection?> duplicateCollection(BuildContext context, WidgetRef ref, SmartCollection collection) {
  final copyName = context.t.skylab_collection_copy_name(name: collection.name);
  return guardCollectionChange<SmartCollection?>(
    context,
    () => ref.read(smartCollectionsProvider.notifier).duplicate(collection.id, copyName: (_) => copyName),
  );
}

Future<void> setCollectionPinned(BuildContext context, WidgetRef ref, SmartCollection collection, bool pinned) =>
    guardCollectionChange(context, () => ref.read(smartCollectionsProvider.notifier).setPinned(collection.id, pinned));

/// Asks before deleting [collection] and says plainly what is and is not
/// removed. Returns whether it was deleted.
Future<bool> deleteCollection(BuildContext context, WidgetRef ref, SmartCollection collection) async {
  final confirmed = await showDialog<bool>(
    context: context,
    builder: (context) => AlertDialog(
      key: const Key('skylab_collection_delete_dialog'),
      title: Text(context.t.skylab_collection_delete_title),
      content: SingleChildScrollView(child: Text(context.t.skylab_collection_delete_message(name: collection.name))),
      actions: [
        TextButton(
          key: const Key('skylab_collection_delete_cancel'),
          onPressed: () => context.pop(false),
          child: Text(context.t.cancel),
        ),
        TextButton(
          key: const Key('skylab_collection_delete_confirm'),
          onPressed: () => context.pop(true),
          child: Text(
            context.t.skylab_collection_delete_confirm,
            style: TextStyle(color: context.colorScheme.error, fontWeight: FontWeight.bold),
          ),
        ),
      ],
    ),
  );
  if (confirmed != true || !context.mounted) {
    return false;
  }
  final deleted = await guardCollectionChange(
    context,
    () => ref.read(smartCollectionsProvider.notifier).delete(collection.id),
  );
  return deleted ?? false;
}
