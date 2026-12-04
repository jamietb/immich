// SL-002 – Global Library Filtering.
//
// A timeline keeps rows on screen that know positions in its list. When the
// choice of libraries changes, the list behind the timeline is replaced by a
// different one, usually shorter, and a row that asks the new list for an old
// position gets an error. Wrapping the timeline in [AppScoped] replaces it as a
// whole at that moment, so no row outlives the list it was built for.

import 'package:flutter/widgets.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';

/// Changes whenever the libraries the app shows change.
final skylabAppScopeIdentityProvider = Provider<String>((ref) {
  final loaded = ref.watch(skylabLibraryPrefsProvider.select((state) => state.loaded));
  final scope = ref.watch(skylabGlobalScopeProvider);
  final owners = scope.ownerIds.toList()..sort();
  return '$loaded|${scope.scope.mode.name}|${scope.problem.name}|${owners.join(',')}';
});

class AppScoped extends ConsumerWidget {
  final Widget child;

  const AppScoped({super.key, required this.child});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final String identity;
    try {
      identity = ref.watch(skylabAppScopeIdentityProvider);
    } on Object {
      // Outside a signed-in session there is no choice of libraries to follow.
      return child;
    }
    return KeyedSubtree(key: ValueKey(identity), child: child);
  }
}
