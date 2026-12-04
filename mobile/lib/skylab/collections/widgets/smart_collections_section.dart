// SL-003 – smart collections at the top of the Albums tab.
//
// A header and one row of compact cards. It shows only what is already known
// about each collection (name, cover, the count of its last refresh) and never
// starts a search: opening the Albums tab must cost nothing.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/extensions/theme_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_entry_points.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_cover.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_labels.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';

/// How many collections the row shows. The rest are behind "See all".
const smartCollectionsSectionLimit = 12;

const _cardWidth = 116.0;

/// A sliver for the Albums tab, between the app bar and the list of albums.
class SmartCollectionsSection extends ConsumerWidget {
  const SmartCollectionsSection({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final signedIn = ref.watch(skylabAccountKeyProvider.select((key) => key != null));
    final state = ref.watch(smartCollectionsProvider);
    if (!signedIn || !state.loaded) {
      return const SliverToBoxAdapter(child: SizedBox.shrink());
    }

    final collections = state.ordered;
    void seeAll() => unawaited(openSmartCollections(context));
    void startNew() => ref.read(skylabNewCollectionProvider)(context);

    final title = Semantics(
      header: true,
      child: Row(
        children: [
          Icon(smartCollectionIcon, size: 18, color: context.primaryColor),
          const SizedBox(width: 8),
          Flexible(child: Text(context.t.skylab_collection_section_title, style: context.textTheme.titleSmall)),
        ],
      ),
    );

    if (collections.isEmpty) {
      // One line, not a large empty block: the albums are what this tab is for.
      return SliverToBoxAdapter(
        child: Padding(
          key: const Key('skylab_collection_section_empty'),
          padding: const EdgeInsets.fromLTRB(16, 4, 8, 4),
          child: Row(
            children: [
              Expanded(child: title),
              if (state.canSave)
                TextButton.icon(
                  key: const Key('skylab_collection_new'),
                  onPressed: startNew,
                  icon: const Icon(Icons.add_rounded, size: 18),
                  label: Text(context.t.skylab_collection_new),
                )
              else
                TextButton(
                  key: const Key('skylab_collection_see_all'),
                  onPressed: seeAll,
                  child: Text(context.t.skylab_collection_see_all),
                ),
            ],
          ),
        ),
      );
    }

    return SliverToBoxAdapter(
      child: Column(
        key: const Key('skylab_collection_section'),
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 4, 8, 0),
            child: Row(
              children: [
                Expanded(child: title),
                TextButton(
                  key: const Key('skylab_collection_see_all'),
                  onPressed: seeAll,
                  child: Text(context.t.skylab_collection_see_all),
                ),
              ],
            ),
          ),
          // A row sized by its tallest card, so large text is never cut off.
          SingleChildScrollView(
            key: const Key('skylab_collection_section_row'),
            scrollDirection: Axis.horizontal,
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                if (state.canSave) ...[_NewCard(onTap: startNew), const SizedBox(width: 12)],
                for (final collection in collections.take(smartCollectionsSectionLimit)) ...[
                  _CollectionCard(collection: collection),
                  const SizedBox(width: 12),
                ],
                if (collections.length > smartCollectionsSectionLimit)
                  _MoreCard(count: collections.length - smartCollectionsSectionLimit, onTap: seeAll),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _CardFrame extends StatelessWidget {
  final Widget cover;
  final String title;
  final String? subtitle;
  final String semanticsLabel;
  final VoidCallback onTap;

  const _CardFrame({
    super.key,
    required this.cover,
    required this.title,
    required this.semanticsLabel,
    required this.onTap,
    this.subtitle,
  });

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: semanticsLabel,
      excludeSemantics: true,
      child: InkWell(
        onTap: onTap,
        borderRadius: const BorderRadius.all(Radius.circular(16)),
        child: SizedBox(
          width: _cardWidth,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              SizedBox.square(dimension: _cardWidth, child: cover),
              Padding(
                padding: const EdgeInsets.fromLTRB(4, 6, 4, 2),
                child: Text(
                  title,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: context.textTheme.titleSmall?.copyWith(fontWeight: FontWeight.w600),
                ),
              ),
              if (subtitle != null)
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 4),
                  child: Text(
                    subtitle!,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: context.textTheme.labelMedium?.copyWith(color: context.colorScheme.onSurfaceSecondary),
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }
}

class _CollectionCard extends StatelessWidget {
  final SmartCollection collection;

  const _CollectionCard({required this.collection});

  @override
  Widget build(BuildContext context) {
    final count = collectionCachedCountLabel(context, collection);
    return _CardFrame(
      key: Key('skylab_collection_card_${collection.id}'),
      cover: SmartCollectionCover(assetId: collection.effectiveCoverAssetId),
      title: collection.name,
      subtitle: count,
      semanticsLabel: [context.t.skylab_collection_semantics(name: collection.name), ?count].join(', '),
      onTap: () => unawaited(openSmartCollection(context, collection.id)),
    );
  }
}

class _OutlinedTile extends StatelessWidget {
  final Widget child;

  const _OutlinedTile({required this.child});

  @override
  Widget build(BuildContext context) => DecoratedBox(
    decoration: BoxDecoration(
      color: context.colorScheme.surfaceContainerLow,
      borderRadius: const BorderRadius.all(Radius.circular(16)),
      border: Border.all(color: context.colorScheme.outline.withAlpha(60)),
    ),
    child: Center(child: child),
  );
}

class _NewCard extends StatelessWidget {
  final VoidCallback onTap;

  const _NewCard({required this.onTap});

  @override
  Widget build(BuildContext context) => _CardFrame(
    key: const Key('skylab_collection_new'),
    cover: _OutlinedTile(child: Icon(Icons.add_rounded, size: 32, color: context.primaryColor)),
    title: context.t.skylab_collection_new,
    semanticsLabel: context.t.skylab_collection_new_semantics,
    onTap: onTap,
  );
}

class _MoreCard extends StatelessWidget {
  final int count;
  final VoidCallback onTap;

  const _MoreCard({required this.count, required this.onTap});

  @override
  Widget build(BuildContext context) => _CardFrame(
    key: const Key('skylab_collection_more'),
    cover: _OutlinedTile(
      child: Text(
        context.t.skylab_collection_more_count(count: count),
        style: context.textTheme.titleLarge?.copyWith(color: context.colorScheme.onSurfaceVariant),
      ),
    ),
    title: context.t.skylab_collection_see_all,
    semanticsLabel: context.t.skylab_collection_more_semantics(count: count),
    onTap: onTap,
  );
}
