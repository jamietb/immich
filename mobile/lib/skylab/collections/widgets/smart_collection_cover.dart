// SL-003 – the cover picture of a smart collection.
//
// A cover is the thumbnail of one asset, loaded through the app's own
// thumbnail pipeline (and its cache). Originals are never fetched. Every cover
// carries the "smart" marker, so a smart collection cannot be taken for an album.

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/presentation/widgets/images/remote_image_provider.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail.widget.dart';

/// The icon that marks something as a smart collection.
const smartCollectionIcon = Icons.auto_awesome_outlined;

/// Makes the image of an asset's thumbnail from the asset's ID. Overridable in tests.
final skylabCollectionThumbnailProvider = Provider<ImageProvider Function(String assetId)>(
  (ref) =>
      (assetId) => RemoteImageProvider.thumbnail(assetId: assetId, thumbhash: ''),
);

class SmartCollectionCover extends ConsumerWidget {
  /// The asset to show, or null for the neutral placeholder.
  final String? assetId;
  final double radius;

  const SmartCollectionCover({super.key, required this.assetId, this.radius = 16});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final id = assetId;
    final borderRadius = BorderRadius.all(Radius.circular(radius));

    // Pictures say nothing to a screen reader here: the name next to the cover does.
    return ExcludeSemantics(
      child: ClipRRect(
        borderRadius: borderRadius,
        child: id == null
            ? DecoratedBox(
                decoration: BoxDecoration(
                  color: context.colorScheme.surfaceContainerHighest,
                  borderRadius: borderRadius,
                  border: Border.all(color: context.colorScheme.outline.withAlpha(50)),
                ),
                child: Center(
                  child: FractionallySizedBox(
                    widthFactor: 0.4,
                    heightFactor: 0.4,
                    child: FittedBox(child: Icon(smartCollectionIcon, color: context.colorScheme.onSurfaceVariant)),
                  ),
                ),
              )
            : Stack(
                fit: StackFit.expand,
                children: [
                  Thumbnail(key: ValueKey(id), imageProvider: ref.watch(skylabCollectionThumbnailProvider)(id)),
                  Positioned(
                    left: 4,
                    top: 4,
                    child: DecoratedBox(
                      decoration: BoxDecoration(
                        color: context.colorScheme.surface.withAlpha(215),
                        borderRadius: const BorderRadius.all(Radius.circular(8)),
                      ),
                      child: Padding(
                        padding: const EdgeInsets.all(3),
                        child: Icon(smartCollectionIcon, size: 14, color: context.colorScheme.onSurface),
                      ),
                    ),
                  ),
                ],
              ),
      ),
    );
  }
}
