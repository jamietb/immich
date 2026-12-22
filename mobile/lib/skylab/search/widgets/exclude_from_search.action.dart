// SL-005 – "Take out of this search": an asset that does not belong in the results of the
// search on screen is left out of them, by hand.
//
// Nothing happens to the asset: it stays in the library, in its albums and in every other
// search. The search remembers it, and a saved search keeps it (see `SkylabQuery.excluded`).

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/enums.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/presentation/actions/action.dart';
import 'package:immich_mobile/providers/infrastructure/toast.provider.dart';
import 'package:immich_mobile/services/toast.service.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

/// The server IDs of the selected assets. A search result is always an asset of the server.
final _selectedIdsProvider = Provider.family.autoDispose<List<String>, ActionSource>(
  (ref, source) => [for (final asset in ref.watch(assetsActionProvider(source)).remote()) asset.id],
  dependencies: [assetsActionProvider],
);

class ExcludeFromSearchAction extends AssetActionBuilder {
  const ExcludeFromSearchAction({required super.source});

  @override
  ActionItem? create(BuildContext context, WidgetRef ref) {
    final count = ref.watch(_selectedIdsProvider(source).select((ids) => ids.length));
    if (count == 0) {
      return null;
    }
    return ActionItem(
      icon: Icons.playlist_remove_rounded,
      label: context.t.skylab_exclude_from_search,
      onAction: () => _exclude(context, ref),
    );
  }

  Future<void> _exclude(BuildContext context, WidgetRef ref) async {
    final ids = ref.read(_selectedIdsProvider(source));
    final toast = ref.read(toastServiceProvider);
    final tooMany = context.t.skylab_exclude_too_many(count: maxExcludedAssets);
    final done = context.t.skylab_exclude_from_search_note;
    final clearSelection = ref.read(clearSelectionProvider(source));
    final extras = ref.read(skylabSearchExtrasProvider.notifier);
    final before = ref.read(skylabSearchExtrasProvider).excluded;
    if (!extras.exclude(ids)) {
      await toast.error(tooMany);
      return;
    }
    clearSelection();
    await toast.success(done, toast: ToastOption(onUndo: () => extras.setExcluded(before)));
  }
}
