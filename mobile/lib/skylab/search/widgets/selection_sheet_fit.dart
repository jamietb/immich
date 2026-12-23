// SL-005 – the sheet of actions on a selection of search results, tall enough to read.
//
// Upstream gives that sheet a fifth of the height of the list it lies over. On upstream's
// search screen the list is most of the screen. On this one it is what is left under the
// search field, the chips and the lines that say what the search did, which can be less than
// half of the screen: a fifth of that shows the icons of the actions and hides their names
// under the edge of the screen (found by the simulator test of release 4.0.1-003, which taps
// "Take out of this search" by its name).

import 'package:flutter/widgets.dart';

/// Builds the sheet with the share of the list's height that its actions need, and never
/// with less than upstream gives it.
class SelectionSheetFit extends StatelessWidget {
  const SelectionSheetFit({super.key, required this.builder});

  /// Builds the sheet for a least height of [share] of the list.
  final Widget Function(double share) builder;

  /// The handle of the sheet (38) and one row of actions: an icon over a name of two lines.
  static const actionsHeight = 130.0;

  /// What upstream gives the sheet on the search screen.
  static const usualShare = 0.20;

  /// The sheet never starts over more than this much of the list, however short the list.
  static const mostShare = 0.6;

  /// The share of a list [available] high that shows the actions with their names, above
  /// what the device keeps free at the bottom of the screen ([bottomInset]).
  static double shareOf(double available, {double bottomInset = 0}) {
    if (!available.isFinite || available <= 0) {
      return usualShare;
    }
    return ((actionsHeight + bottomInset) / available).clamp(usualShare, mostShare);
  }

  @override
  Widget build(BuildContext context) => LayoutBuilder(
    builder: (context, constraints) =>
        builder(shareOf(constraints.maxHeight, bottomInset: MediaQuery.viewPaddingOf(context).bottom)),
  );
}
