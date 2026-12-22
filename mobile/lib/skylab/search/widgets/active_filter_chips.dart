// SL-004 – Advanced Search Filters: the row of active filters under the search field.
//
// One chip per condition that is switched on, in the order of the filter sheet,
// each with a button that switches just that condition off. It shows what the
// results are limited by without opening the sheet.

import 'package:flutter/material.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

/// A chip longer than this is cut short with an ellipsis; its tooltip and its
/// spoken label still carry the whole text.
const _maxChipLabelWidth = 260.0;

class ActiveFilterChips extends StatelessWidget {
  const ActiveFilterChips({
    super.key,
    required this.criteria,
    required this.onChanged,
    this.sort = SearchSort.automatic,
    this.onSortCleared,
    this.albums,
    this.relevanceLabel,
    this.onRelevanceTap,
    this.excludedCount = 0,
    this.onExcludedRestored,
  });

  /// For a ranked search: its relevance setting in words, shown as the first chip.
  /// It cannot be removed, only changed: [onRelevanceTap] opens where that is done.
  final String? relevanceLabel;
  final VoidCallback? onRelevanceTap;

  /// How many assets were taken out of the results by hand: one more chip, at the end,
  /// whose removal ([onExcludedRestored]) puts them back.
  final int excludedCount;
  final VoidCallback? onExcludedRestored;

  final AdvancedCriteria criteria;

  /// The app's albums, ID to current name, when they are known. An album chip
  /// then shows today's name, and says so when the album is not available any
  /// more. Without it the names the search was made with are shown as they are.
  final Map<String, String>? albums;

  /// Called with [criteria] minus one condition when that condition's chip is removed.
  final ValueChanged<AdvancedCriteria> onChanged;

  /// An order other than the automatic one is shown as one more chip, after the conditions.
  final SearchSort sort;

  /// Called when the order chip is removed. Without it the order chip cannot be removed.
  final VoidCallback? onSortCleared;

  /// The key of the chip for [filter]. Date conditions carry their position,
  /// because there can be several: `skylab_adv_chip_date_0`, `skylab_adv_chip_iso`.
  static Key chipKey(ActiveFilter filter) => Key(
    filter.key == AdvancedFilterKey.date
        ? 'skylab_adv_chip_${filter.key.name}_${filter.index}'
        : 'skylab_adv_chip_${filter.key.name}',
  );

  static const sortChipKey = Key('skylab_adv_chip_sort');
  static const relevanceChipKey = Key('skylab_adv_chip_relevance');
  static const excludedChipKey = Key('skylab_adv_chip_excluded');

  @override
  Widget build(BuildContext context) {
    final filters = criteria.active;
    if (filters.isEmpty && sort == SearchSort.automatic && relevanceLabel == null && excludedCount == 0) {
      return const SizedBox.shrink();
    }
    final scheme = context.colorScheme;

    return Semantics(
      container: true,
      label: context.t.skylab_adv_chips_semantics,
      child: SingleChildScrollView(
        key: const Key('skylab_adv_chips'),
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.symmetric(horizontal: 16),
        child: Row(
          children: [
            if (relevanceLabel != null)
              Padding(
                padding: const EdgeInsetsDirectional.only(end: 8),
                child: ActionChip(
                  key: relevanceChipKey,
                  avatar: Icon(Icons.track_changes_rounded, size: 18, color: scheme.onSecondaryContainer),
                  backgroundColor: scheme.secondaryContainer,
                  tooltip: relevanceLabel,
                  label: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: _maxChipLabelWidth),
                    child: Text(
                      relevanceLabel!,
                      overflow: TextOverflow.ellipsis,
                      style: context.textTheme.labelLarge?.copyWith(color: scheme.onSecondaryContainer),
                    ),
                  ),
                  onPressed: onRelevanceTap,
                ),
              ),
            for (final filter in filters)
              _RemovableChip(
                chipKey: chipKey(filter),
                label: describeActiveFilter(context, criteria, filter, albums: albums),
                onDeleted: () => onChanged(criteria.without(filter)),
              ),
            if (sort != SearchSort.automatic)
              _RemovableChip(
                chipKey: sortChipKey,
                label: describeSort(context, sort),
                removeTooltip: context.t.skylab_adv_chip_sort_remove,
                onDeleted: onSortCleared,
              ),
            if (excludedCount > 0)
              _RemovableChip(
                chipKey: excludedChipKey,
                label: context.t.skylab_excluded_note(count: excludedCount),
                removeTooltip: context.t.skylab_excluded_restore,
                onDeleted: onExcludedRestored,
              ),
          ],
        ),
      ),
    );
  }
}

class _RemovableChip extends StatelessWidget {
  const _RemovableChip({required this.chipKey, required this.label, required this.onDeleted, this.removeTooltip});

  final Key chipKey;
  final String label;
  final VoidCallback? onDeleted;

  /// What the delete button says it does. "Remove filter: <label>" unless given.
  final String? removeTooltip;

  @override
  Widget build(BuildContext context) {
    final scheme = context.colorScheme;
    return Padding(
      padding: const EdgeInsetsDirectional.only(end: 8),
      child: InputChip(
        key: chipKey,
        tooltip: label,
        backgroundColor: scheme.secondaryContainer,
        label: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: _maxChipLabelWidth),
          child: Text(
            label,
            overflow: TextOverflow.ellipsis,
            style: context.textTheme.labelLarge?.copyWith(color: scheme.onSecondaryContainer),
          ),
        ),
        onDeleted: onDeleted,
        deleteIconColor: scheme.onSecondaryContainer,
        deleteButtonTooltipMessage: removeTooltip ?? context.t.skylab_adv_chip_remove(filter: label),
      ),
    );
  }
}
