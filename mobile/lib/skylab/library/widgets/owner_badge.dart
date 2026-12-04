// SL-002 – ownership indicators.
//
// A small badge on thumbnails of assets that belong to somebody else: the
// owner's initial on their avatar colour. The user's own assets carry nothing,
// so a library of one's own photos looks exactly as before.
//
// Ownership comes from the asset's owner ID as the server reported it, never
// from a file name, an album or the picture. An asset without a known owner
// (a photo that only exists on this device) gets no badge.

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/user.model.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/infrastructure/user.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/library/scoped_screens.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';

/// A user by ID, from the partner list when possible (already in memory) and
/// from the database otherwise (members of shared albums).
final skylabOwnerProvider = StreamProvider.autoDispose.family<User?, String>((ref, userId) {
  final partner = ref.watch(skylabLibraryDirectoryProvider.select((directory) => directory?.partner(userId)?.user));
  if (partner != null) {
    return Stream.value(partner);
  }
  return ref.watch(userServiceProvider).watch(userId);
});

class OwnerBadge extends ConsumerWidget {
  final BaseAsset asset;

  /// Hidden together with the tile's other indicators while a photo opens.
  final bool hidden;

  const OwnerBadge({super.key, required this.asset, this.hidden = false});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    // Ownership first: for the user's own assets (nearly all of them) nothing else is looked at.
    final String? ownUserId;
    try {
      ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
    } on Object {
      // No signed-in user to compare with (a thumbnail shown outside a session): the owner
      // cannot be told apart reliably, so nothing is claimed.
      return const SizedBox.shrink();
    }
    final ownerId = foreignOwnerId(asset, ownUserId);
    if (ownerId == null || !ref.watch(skylabOwnerBadgesProvider)) {
      return const SizedBox.shrink();
    }
    final owner = ref.watch(skylabOwnerProvider(ownerId)).valueOrNull;
    if (owner == null) {
      return const SizedBox.shrink();
    }

    final colour = owner.avatarColor.toColor();
    final name = owner.name.trim().isNotEmpty ? owner.name.trim() : owner.email;
    // Black gives the better contrast than white from a luminance of about 0.18 upwards (WCAG).
    final onColour = colour.computeLuminance() > 0.179 ? Colors.black : Colors.white;

    return AnimatedOpacity(
      duration: Durations.short4,
      opacity: hidden ? 0.0 : 1.0,
      child: Align(
        alignment: Alignment.bottomLeft,
        child: Padding(
          padding: const EdgeInsets.only(left: 6.0, bottom: 6.0),
          child: Semantics(
            label: context.t.skylab_owner_badge_semantics(user: name),
            excludeSemantics: true,
            child: Container(
              key: const Key('skylab_owner_badge'),
              width: 18,
              height: 18,
              alignment: Alignment.center,
              decoration: BoxDecoration(
                color: colour,
                shape: BoxShape.circle,
                border: Border.all(color: Colors.white, width: 1),
                boxShadow: const [BoxShadow(blurRadius: 4, color: Color.fromRGBO(0, 0, 0, 0.5))],
              ),
              // A letter as well as a colour, so the badge does not rely on colour alone.
              child: Text(
                name.isEmpty ? '?' : name.characters.first.toUpperCase(),
                textScaler: TextScaler.noScaling,
                style: TextStyle(color: onColour, fontSize: 10, fontWeight: FontWeight.w700, height: 1),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// The switch in the timeline settings.
class OwnerBadgeSetting extends ConsumerWidget {
  const OwnerBadgeSetting({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    return SwitchListTile.adaptive(
      key: const Key('skylab_owner_badge_setting'),
      value: ref.watch(skylabOwnerBadgesProvider),
      onChanged: (value) => ref.read(skylabLibraryPrefsProvider.notifier).setOwnerBadges(value),
      title: Text(context.t.skylab_owner_badge_setting),
      subtitle: Text(context.t.skylab_owner_badge_setting_detail),
    );
  }
}
