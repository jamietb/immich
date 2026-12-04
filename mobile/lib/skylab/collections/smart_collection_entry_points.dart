// SL-003 – where the smart collection screens meet the rest of the app.
//
// The screens here do not know the search screen, and the search screen does
// not know them: the two meet through the providers below, which the app
// overrides when it wires the feature in. The pages are pushed on the nearest
// navigator, so the app's generated router is not involved.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collection.page.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collections.page.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/widgets/save_search_dialog.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/skylab/search/widgets/search_page_extras.dart';

/// Opens the search screen to change the search of a smart collection, with the
/// results as a live preview. Saving there goes through
/// `showSaveSearchDialog(…, editing: collection)`. Tests override it.
final skylabEditCollectionProvider = Provider<void Function(BuildContext context, SmartCollection collection)>(
  (ref) => editCollectionOnSearchScreen,
);

/// Starts a new smart collection: on the search screen, where a search is built
/// and then kept with "Save search". [createEmptySmartCollection] is the
/// alternative that needs no search screen. Tests override it.
final skylabNewCollectionProvider = Provider<void Function(BuildContext context)>((ref) => newCollectionOnSearchScreen);

/// Lets the user choose the libraries of one smart collection: particular
/// libraries, or the same as the rest of the app. Returns null when dismissed.
final skylabCollectionLibrariesPickerProvider =
    Provider<
      Future<LibraryScopeChoice?> Function(
        BuildContext context, {
        required String title,
        required LibraryScope initial,
        required bool followsApp,
      })
    >(
      (ref) =>
          (context, {required title, required initial, required followsApp}) => showLibraryScopeSheet(
            context,
            title: title,
            initial: initial,
            offerFollowGlobal: true,
            followsGlobal: followsApp,
          ),
    );

/// Shows the results of the smart collection [collectionId].
Future<void> openSmartCollection(BuildContext context, String collectionId) => Navigator.of(
  context,
).push(MaterialPageRoute<void>(builder: (_) => SmartCollectionPage(collectionId: collectionId)));

/// Shows the list of all smart collections.
Future<void> openSmartCollections(BuildContext context) =>
    Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const SmartCollectionsPage()));

/// Asks for a name, saves a smart collection without conditions and opens it.
Future<void> createEmptySmartCollection(BuildContext context) async {
  final created = await showSaveSearchDialog(
    context,
    query: SkylabQuery.empty(),
    searchScope: const LibraryScope.all(),
    searchScopeIsOwnChoice: false,
  );
  if (created != null && context.mounted) {
    await openSmartCollection(context, created.id);
  }
}
