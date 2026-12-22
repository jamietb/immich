// SL-003 / SL-004 – small helpers for the hooks in upstream's search page.

import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/enums.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/presentation/actions/action.widget.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/skylab/search/widgets/exclude_from_search.action.dart';
import 'package:immich_mobile/utils/option.dart';

/// What the search screen adds to the actions on a selection of results (SL-005).
const skylabSearchSelectionActions = <ActionColumnButton>[
  ActionColumnButton(action: ExcludeFromSearchAction(source: ActionSource.timeline)),
];

/// Whether there is anything to search for: upstream's filter, or advanced
/// conditions on their own ("videos larger than 500 MB" needs no search text).
bool skylabHasSearch(WidgetRef ref, SearchFilter filter) =>
    !filter.isEmpty || !ref.read(skylabSearchExtrasProvider).criteria.isEmpty;

/// What the search field and the filter chips show for a filter that was loaded
/// from a saved search rather than built by tapping the chips.
@immutable
class PreFilterLabels {
  final String text;
  final TextSearchType? textType;
  final String? people;
  final String? location;
  final String? camera;
  final String? date;
  final String? mediaType;
  final String? rating;
  final String? display;

  const PreFilterLabels({
    this.text = '',
    this.textType,
    this.people,
    this.location,
    this.camera,
    this.date,
    this.mediaType,
    this.rating,
    this.display,
  });
}

String? _joined(Iterable<String?> parts, {String separator = ', '}) {
  final present = parts.whereType<String>().where((part) => part.isNotEmpty).toList();
  return present.isEmpty ? null : present.join(separator);
}

/// The labels upstream's own pickers would have produced for [filter].
PreFilterLabels skylabPreFilterLabels(BuildContext context, SearchFilter filter) {
  final format = DateFormat.yMMMd(context.locale.toLanguageTag());
  final after = filter.date.takenAfter;
  final before = filter.date.takenBefore;
  final String? date;
  if (after != null && before != null) {
    final start = format.format(after.toLocal());
    final end = format.format(before.toLocal());
    date = start == end ? start : context.t.search_filter_date_interval(start: start, end: end);
  } else {
    date = after != null
        ? format.format(after.toLocal())
        : before != null
        ? format.format(before.toLocal())
        : null;
  }

  return PreFilterLabels(
    text: filter.searchText,
    textType: switch (filter.textMode) {
      SearchTextMode.smart => TextSearchType.context,
      SearchTextMode.fileName => TextSearchType.filename,
      SearchTextMode.description => TextSearchType.description,
      SearchTextMode.ocr => TextSearchType.ocr,
      null => null,
    },
    people: _joined(filter.people.map((person) => person.name.isNotEmpty ? person.name : context.t.no_name)),
    location: _joined([filter.location.country, filter.location.state, filter.location.city]),
    camera: _joined([filter.camera.make, filter.camera.model], separator: ' '),
    date: date,
    mediaType: switch (filter.mediaType) {
      AssetType.image => context.t.image,
      AssetType.video => context.t.video,
      _ => null,
    },
    rating: switch (filter.rating.rating) {
      Some(:final value) => context.t.rating_count(count: value ?? 0),
      None() => null,
    },
    display: _joined([
      if (filter.display.isNotInAlbum) context.t.search_filter_display_option_not_in_album,
      if (filter.display.isArchive) context.t.archive,
      if (filter.display.isFavorite) context.t.favorite,
    ]),
  );
}

/// A chip label in the style upstream's pickers use, or null for "not set".
Widget? skylabChipLabel(BuildContext context, String? text) =>
    text == null ? null : Text(text, style: context.textTheme.labelLarge);
