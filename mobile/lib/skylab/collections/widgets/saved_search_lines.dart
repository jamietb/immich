// SL-003 – a saved search written out in full.
//
// Everything a definition holds, section by section: the search, the
// libraries, the albums, every advanced filter, the order, and what such a
// search can and cannot promise. The save dialog shows it for what is about to
// be saved and the details sheet for what is saved, so the two always agree.

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_labels.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

/// One line of a section. [warning] marks something the user should look at
/// (an album that is gone); [indented] puts it under the line before it.
@immutable
class _Line {
  final String text;
  final bool warning;
  final bool indented;

  const _Line(this.text, {this.warning = false, this.indented = false});
}

@immutable
class _Section {
  /// Names the section in widget keys: `skylab_lines_<id>` and `skylab_lines_<id>_<index>` for its lines.
  final String id;
  final String title;
  final List<_Line> lines;

  const _Section(this.id, this.title, this.lines);
}

/// The definition ([query] and [libraries]) as sections of plain lines.
///
/// Sections: `search`, `libraries`, `albums` (only when albums are named),
/// `filters` (only when there are advanced filters), `relevance` (only for a
/// search the server ranks), `order`, `excluded` (only when assets were taken
/// out by hand) and `limits`.
/// [trailing] sections are put after them, in the same style.
class SavedSearchLines extends ConsumerWidget {
  const SavedSearchLines({super.key, required this.query, required this.libraries, this.trailing = const {}});

  final SkylabQuery query;
  final CollectionLibraries libraries;

  /// More sections for the end, as title to line: the details sheet adds the last refresh.
  /// The key of a trailing section is `skylab_lines_extra_<position>`.
  final Map<String, String> trailing;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final t = context.t;
    final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final appScope = ref.watch(skylabLibraryPrefsProvider.select((state) => state.prefs.global));
    final organisation = query.advanced.organisation;
    // Only a search that names albums needs to know them.
    final albums = organisation.albumIds.isEmpty ? null : ref.watch(skylabAlbumsProvider).valueOrNull;

    String names(LibraryScope scope) =>
        libraryScopeFullLabel(context, scope, ownUserId: ownUserId, directory: directory);
    final fixed = libraries.fixedScope;
    final scope = fixed ?? appScope;

    List<_Line> albumLines(String heading, List<NamedRef> refs) => [
      if (refs.isNotEmpty) ...[
        _Line(heading),
        for (final album in albumsInDisplayOrder(context, refs, albums: albums))
          _Line(
            describeAlbum(context, album, albums: albums),
            warning: isAlbumUnavailable(album, albums),
            indented: true,
          ),
      ],
    ];

    final filters = describeCriteria(context, query.advanced, albums: albums);
    final limits = describeSearchLimits(context, query, allLibraries: scope.isAll, albums: albums);
    final sections = [
      _Section('search', t.skylab_lines_search, [
        _Line(describeSearchText(context, query.base) ?? t.skylab_lines_no_text),
        for (final filter in describeBaseFilters(context, query.base)) _Line(filter),
      ]),
      _Section('libraries', t.skylab_collection_libraries, [
        _Line(
          fixed != null
              ? t.skylab_lines_libraries_fixed(libraries: names(fixed))
              : t.skylab_lines_libraries_follow(libraries: names(appScope)),
        ),
      ]),
      if (organisation.albumIds.isNotEmpty)
        _Section('albums', t.skylab_lines_albums, [
          ...albumLines(t.skylab_adv_albums_any, organisation.albumsAny),
          ...albumLines(t.skylab_adv_albums_none, organisation.albumsNone),
        ]),
      if (filters.isNotEmpty)
        _Section('filters', t.skylab_lines_filters(count: filters.length), [
          for (final filter in filters) _Line(filter),
        ]),
      if (describeQueryRelevance(context, query) case final relevance?)
        _Section('relevance', t.skylab_rel_section, [
          _Line(relevance),
          if (query.relevance == null) _Line(t.skylab_rel_legacy_note, indented: true),
        ]),
      _Section('order', t.skylab_lines_order, [
        _Line(describeQueryOrder(context, query)),
        if (describeQueryThenBy(context, query) case final thenBy?) _Line(thenBy),
      ]),
      if (query.excluded.isNotEmpty)
        _Section('excluded', t.skylab_exclude_from_search, [
          _Line(t.skylab_summary_excluded(count: query.excluded.length)),
          _Line(t.skylab_exclude_from_search_note, indented: true),
        ]),
      if (limits.isNotEmpty) _Section('limits', t.skylab_lines_limits, [for (final limit in limits) _Line(limit)]),
      for (final (index, MapEntry(key: title, value: line)) in trailing.entries.indexed)
        _Section('extra_$index', title, [_Line(line)]),
    ];

    final scheme = context.colorScheme;
    final lineStyle = context.textTheme.bodyMedium?.copyWith(color: scheme.onSurfaceVariant);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        for (final section in sections)
          Padding(
            key: Key('skylab_lines_${section.id}'),
            padding: const EdgeInsets.only(bottom: 12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                Semantics(header: true, child: Text(section.title, style: context.textTheme.titleSmall)),
                for (final (index, line) in section.lines.indexed)
                  Padding(
                    padding: EdgeInsets.only(top: 4, left: line.indented ? 12 : 0),
                    child: Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        if (line.warning)
                          Padding(
                            padding: const EdgeInsets.only(top: 2, right: 6),
                            child: Icon(Icons.error_outline, size: 16, color: scheme.error),
                          ),
                        Expanded(
                          child: Text(
                            line.text,
                            key: Key('skylab_lines_${section.id}_$index'),
                            style: line.warning ? lineStyle?.copyWith(color: scheme.error) : lineStyle,
                          ),
                        ),
                      ],
                    ),
                  ),
              ],
            ),
          ),
      ],
    );
  }
}
