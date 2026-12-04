// SL-002 – Global Library Filtering.
//
// A timeline keeps rows on screen that know positions in its list. When the
// choice of libraries changes, the list behind the timeline is replaced by a
// different one, usually shorter, and a row that asks the new list for an old
// position gets an error. Wrapping the timeline in [AppScoped] replaces it as a
// whole at that moment, so no row outlives the list it was built for.
//
// The same wrapper takes the timeline down while the app signs out, when the
// database is emptied under it.

import 'package:flutter/scheduler.dart';
import 'package:flutter/widgets.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/skylab/library/scoped_screens.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';

/// Changes whenever the libraries the app shows change. With all libraries shown it is constant:
/// upstream's own timeline then deals with changes to the partner list, as it always did.
final skylabAppScopeIdentityProvider = Provider<String>((ref) {
  final restricted = skylabAppRestricted(ref);
  if (restricted == null) {
    return 'loading';
  }
  if (!restricted) {
    return 'all';
  }
  final scope = ref.watch(skylabGlobalScopeProvider);
  final owners = scope.ownerIds.toList()..sort();
  return '${scope.scope.mode.name}|${scope.problem.name}|${owners.join(',')}';
});

/// True while the app is signing out. Signing out empties the database under whatever is on
/// screen. A timeline that is rebuilt at that moment asks for assets that were just deleted
/// (in upstream's own code too), so the timelines the fork wraps step aside first.
final skylabSigningOutProvider = StateProvider<bool>((ref) => false);

/// Called when sign-out begins, before anything is deleted. Gives the screen one frame to take
/// its timelines down. It never waits long (with the app in the background no frame is drawn)
/// and never fails: signing out must work whatever happens here.
Future<void> skylabBeforeSignOut(Ref ref) async {
  try {
    // Sign-out can be started from a widget that is being built (the splash screen does), and
    // a provider must not change during a build: so this happens in a turn of its own.
    await Future<void>(() {});
    ref.read(skylabSigningOutProvider.notifier).state = true;
    await SchedulerBinding.instance.endOfFrame.timeout(const Duration(milliseconds: 150), onTimeout: () {});
  } on Object {
    // No screen at all (a background isolate, a unit test), or the app is closing.
  }
}

/// Called when sign-out is over, whether it worked or not.
void skylabAfterSignOut(Ref ref) {
  try {
    ref.read(skylabSigningOutProvider.notifier).state = false;
  } on Object {
    // The app is closing: there is nothing left to put back.
  }
}

class AppScoped extends ConsumerWidget {
  final Widget child;

  const AppScoped({super.key, required this.child});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final String identity;
    try {
      if (ref.watch(skylabSigningOutProvider)) {
        return const SizedBox.expand();
      }
      identity = ref.watch(skylabAppScopeIdentityProvider);
    } on Object {
      // Outside a signed-in session there is no choice of libraries to follow.
      return child;
    }
    return KeyedSubtree(key: ValueKey(identity), child: child);
  }
}
