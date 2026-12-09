// SL-003 – the details of a smart collection: everything its saved search
// consists of, what the last refresh found, and the way to change it.
//
// A sheet over the collection's page or the list. It only reads: nothing here
// runs a search or changes the collection.

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_entry_points.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/collections/widgets/saved_search_lines.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_labels.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_controls.dart';
import 'package:immich_mobile/widgets/search/search_filter/search_filter_utils.dart';

/// Opens the details of the smart collection [collectionId]. "Edit search" in
/// the sheet closes it and hands the collection to the search screen.
Future<void> showSavedSearchDetails(BuildContext context, String collectionId) async {
  final container = ProviderScope.containerOf(context, listen: false);
  final edit = await showFilterBottomSheet<bool?>(
    context: context,
    isScrollControlled: true,
    child: FractionallySizedBox(heightFactor: 0.85, child: SavedSearchDetails(collectionId: collectionId)),
  );
  if (edit != true || !context.mounted) {
    return;
  }
  final collection = container.read(smartCollectionsProvider).byId(collectionId);
  if (collection != null) {
    container.read(skylabEditCollectionProvider)(context, collection);
  }
}

/// The body of the details sheet. Pops with true when "Edit search" is pressed.
class SavedSearchDetails extends ConsumerWidget {
  const SavedSearchDetails({super.key, required this.collectionId});

  final String collectionId;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final t = context.t;
    final collection = ref.watch(smartCollectionProvider(collectionId));

    // With large text the title scrolls with the rest (see [AdvancedSheetTitle]).
    final title = AdvancedSheetTitle(t.skylab_collection_details);
    final titleScrolls = advancedLargeText(context);

    return SafeArea(
      key: const Key('skylab_collection_details'),
      child: Column(
        children: [
          if (!titleScrolls) title,
          Expanded(
            child: SingleChildScrollView(
              key: const Key('skylab_collection_details_scroll'),
              padding: const EdgeInsets.symmetric(horizontal: 16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  if (titleScrolls) title,
                  if (collection == null)
                    Padding(
                      padding: const EdgeInsets.all(16),
                      child: Text(t.skylab_collection_missing, textAlign: TextAlign.center),
                    )
                  else ...[
                    Padding(
                      padding: const EdgeInsets.only(bottom: 16),
                      child: Text(
                        collection.name,
                        key: const Key('skylab_collection_details_name'),
                        style: context.textTheme.titleMedium,
                      ),
                    ),
                    SavedSearchLines(
                      query: collection.query,
                      libraries: collection.libraries,
                      trailing: {t.skylab_lines_refreshed: collectionLastRefreshLabel(context, collection)},
                    ),
                  ],
                ],
              ),
            ),
          ),
          Padding(
            padding: const EdgeInsets.all(8),
            child: Align(
              alignment: AlignmentDirectional.centerEnd,
              // Wraps instead of overflowing when the text is large.
              child: Wrap(
                spacing: 8,
                runSpacing: 4,
                alignment: WrapAlignment.end,
                children: [
                  OutlinedButton(
                    key: const Key('skylab_collection_details_close'),
                    onPressed: () => Navigator.of(context).pop(),
                    child: Text(t.close),
                  ),
                  if (collection != null)
                    ElevatedButton(
                      key: const Key('skylab_collection_details_edit'),
                      onPressed: () => Navigator.of(context).pop(true),
                      child: Text(t.skylab_collection_edit_search),
                    ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
