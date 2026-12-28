// SL-007 – View in timeline: where an asset lies, and which timeline can show it.
//
// A photograph or video that is open in the viewer (from a search, a saved search, an album,
// a person, the map) is shown where it lies among everything taken around the same time. The
// timeline that shows it is one the app already has: the libraries chosen for the app when
// the asset is among them, and otherwise the library of its owner for as long as that
// timeline is open. Nothing is stored and nothing on the server is touched.
//
// This file holds what is decided before anything moves on screen. It is all plain values,
// so every rule is tested without a database or a widget.

import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';

/// The asset that is looked for, by the IDs a tile of a timeline can carry.
///
/// A hero tag does not do: the same asset on the server has one tag in a search result and
/// another in the timeline (the tag holds the ID of the copy on the device when there is one).
@immutable
class LocateKey {
  final String? remoteId;
  final String? localId;

  const LocateKey.remote(String this.remoteId) : localId = null;

  const LocateKey.device(String this.localId) : remoteId = null;

  /// The asset as it is in the viewer. Null for one without any ID.
  static LocateKey? of(BaseAsset asset) {
    final remoteId = asset.remoteId;
    if (remoteId != null) {
      return LocateKey.remote(remoteId);
    }
    final localId = asset.localId;
    return localId == null ? null : LocateKey.device(localId);
  }

  bool matches(BaseAsset asset) {
    final remoteId = this.remoteId;
    if (remoteId != null) {
      return asset.remoteId == remoteId;
    }
    return localId != null && asset.localId == localId;
  }

  @override
  bool operator ==(Object other) => other is LocateKey && other.remoteId == remoteId && other.localId == localId;

  @override
  int get hashCode => Object.hash(remoteId, localId);

  @override
  String toString() => remoteId != null ? 'remote' : 'device';
}

/// What the app's database holds about an asset on the server.
@immutable
class AssetPlacement {
  final String assetId;
  final String ownerId;
  final AssetVisibility visibility;
  final bool trashed;

  /// The day the timeline shows it under ("2024-05-17"), as the sync wrote it: the local date
  /// of the place it was taken at, not the day of its instant. Null when the server gave none.
  final String? day;

  /// What the timeline orders by within a day.
  final DateTime createdAt;

  /// The primary asset of its stack, when it is in one. A timeline shows a stack as its
  /// primary asset only.
  final String? stackPrimaryId;

  const AssetPlacement({
    required this.assetId,
    required this.ownerId,
    required this.visibility,
    required this.trashed,
    required this.day,
    required this.createdAt,
    this.stackPrimaryId,
  });

  bool get inAStackBehindAnother => stackPrimaryId != null && stackPrimaryId != assetId;
}

/// What the app's database holds about a photograph that is on the device only.
@immutable
class DevicePlacement {
  final String localId;
  final String? day;
  final DateTime createdAt;

  const DevicePlacement({required this.localId, required this.day, required this.createdAt});
}

/// Which timeline shows the asset.
enum LocateScopeKind {
  /// The libraries the app shows now (its main timeline).
  shown,

  /// The user's own library alone, because the libraries chosen for the app leave it out.
  own,

  /// The library of one partner who is not among the libraries the app shows.
  partner,
}

@immutable
class LocateScope {
  final LocateScopeKind kind;

  /// The partner, for [LocateScopeKind.partner].
  final String? partnerId;

  const LocateScope.shown() : kind = LocateScopeKind.shown, partnerId = null;

  const LocateScope.own() : kind = LocateScopeKind.own, partnerId = null;

  const LocateScope.partner(String this.partnerId) : kind = LocateScopeKind.partner;

  /// Whether this is a timeline for the one occasion, other than what the app shows.
  bool get temporary => kind != LocateScopeKind.shown;

  @override
  bool operator ==(Object other) => other is LocateScope && other.kind == kind && other.partnerId == partnerId;

  @override
  int get hashCode => Object.hash(kind, partnerId);

  @override
  String toString() => kind.name;
}

/// Why an asset has no place in a timeline. Each has a sentence of its own on screen.
enum LocateRefusal {
  /// In the trash.
  trashed,

  /// In the archive.
  archived,

  /// In the locked folder.
  locked,

  /// Hidden by the server (the moving half of a live photo).
  hidden,

  /// It belongs to somebody who shares no library with this account: it is seen through a
  /// shared album, and Immich has no timeline of another person's assets without their library.
  albumOnly,

  /// The app's copy of the library does not hold it (yet).
  notSynchronised,

  /// A photograph of the device, and the device's photographs are not shown (Browse-only mode).
  deviceNotShown,

  /// The server gave it no date to show it under.
  noDate,

  /// Nothing to go by: no ID, or nobody is signed in.
  unknown,
}

sealed class LocateDecision {
  const LocateDecision();
}

/// The asset has a place: [key] on [day], in the timeline of [scope].
@immutable
class LocateGo extends LocateDecision {
  /// The tile to find. For an asset behind another in a stack this is the stack's primary.
  final LocateKey key;
  final String day;
  final DateTime createdAt;
  final LocateScope scope;

  /// The asset that was asked for is shown through the stack it belongs to.
  final bool throughStack;

  const LocateGo({
    required this.key,
    required this.day,
    required this.createdAt,
    required this.scope,
    this.throughStack = false,
  });
}

@immutable
class LocateNo extends LocateDecision {
  final LocateRefusal why;

  /// Whose asset it is, when that is part of the explanation.
  final String? ownerId;

  const LocateNo(this.why, {this.ownerId});
}

/// What is known when the question is asked.
@immutable
class LocateSituation {
  final String ownUserId;

  /// The owners whose assets the app's main timeline shows now.
  final Set<String> shownOwnerIds;

  /// Whether the main timeline also shows the photographs of the device that are not on the
  /// server (it does unless the user's own library is left out or Browse-only mode is on).
  final bool shownIncludesDevice;

  /// Every partner who shares a library with this account at the moment, in the timeline or
  /// not. From the same list that decides what the app shows anywhere else.
  final Set<String> sharingPartnerIds;

  /// Browse-only mode: no timeline shows the device's own photographs.
  final bool browseOnly;

  const LocateSituation({
    required this.ownUserId,
    required this.shownOwnerIds,
    required this.shownIncludesDevice,
    required this.sharingPartnerIds,
    required this.browseOnly,
  });

  /// Whose assets may be looked up at all: the user's and those of partners who share now.
  Set<String> get allowedOwnerIds => {ownUserId, ...sharingPartnerIds};
}

/// The owner of [asset] as the asset itself says, when it is somebody whose library this
/// account cannot open. Asked before the database is: nothing of such an asset is looked up.
String? ownerWithoutLibrary(BaseAsset asset, LocateSituation situation) =>
    asset is RemoteAsset && !situation.allowedOwnerIds.contains(asset.ownerId) ? asset.ownerId : null;

/// Where an asset on the server is shown, from what the database holds about it.
///
/// [placement] is the asset's own row and [primary] the row of its stack's primary asset when
/// it is behind another in a stack. Both were read with [LocateSituation.allowedOwnerIds], so
/// a missing row is an asset the app's copy does not hold or may not show.
LocateDecision decideForRemote({
  required AssetPlacement? placement,
  required AssetPlacement? primary,
  required LocateSituation situation,
}) {
  if (placement == null) {
    return const LocateNo(LocateRefusal.notSynchronised);
  }
  if (!situation.allowedOwnerIds.contains(placement.ownerId)) {
    return LocateNo(LocateRefusal.albumOnly, ownerId: placement.ownerId);
  }
  final refusal = _stateOf(placement);
  if (refusal != null) {
    return LocateNo(refusal);
  }

  // A stack is one tile: its primary asset, at the primary's date.
  final AssetPlacement shown;
  if (placement.inAStackBehindAnother) {
    // The primary must be there, the same owner's, and the tile of this very stack: while a
    // sync is under way a stack can name a primary that still belongs to another.
    if (primary == null ||
        primary.assetId != placement.stackPrimaryId ||
        primary.ownerId != placement.ownerId ||
        primary.stackPrimaryId != primary.assetId) {
      return const LocateNo(LocateRefusal.notSynchronised);
    }
    final primaryRefusal = _stateOf(primary);
    if (primaryRefusal != null) {
      return LocateNo(primaryRefusal);
    }
    shown = primary;
  } else {
    shown = placement;
  }

  final day = shown.day;
  if (day == null) {
    return const LocateNo(LocateRefusal.noDate);
  }
  return LocateGo(
    key: LocateKey.remote(shown.assetId),
    day: day,
    createdAt: shown.createdAt,
    scope: _scopeOf(shown.ownerId, situation),
    throughStack: placement.inAStackBehindAnother,
  );
}

/// Where a photograph that is on the device only is shown.
LocateDecision decideForDevice({required DevicePlacement? placement, required LocateSituation situation}) {
  if (placement == null) {
    return const LocateNo(LocateRefusal.notSynchronised);
  }
  if (situation.browseOnly) {
    return const LocateNo(LocateRefusal.deviceNotShown);
  }
  final day = placement.day;
  if (day == null) {
    return const LocateNo(LocateRefusal.noDate);
  }
  return LocateGo(
    key: LocateKey.device(placement.localId),
    day: day,
    createdAt: placement.createdAt,
    // The device's photographs are the user's own: they are in the main timeline when it
    // shows the user's library, and in the user's own library otherwise.
    scope: situation.shownIncludesDevice ? const LocateScope.shown() : const LocateScope.own(),
  );
}

LocateRefusal? _stateOf(AssetPlacement placement) {
  if (placement.trashed) {
    return LocateRefusal.trashed;
  }
  return switch (placement.visibility) {
    AssetVisibility.timeline => null,
    AssetVisibility.archive => LocateRefusal.archived,
    AssetVisibility.locked => LocateRefusal.locked,
    AssetVisibility.hidden => LocateRefusal.hidden,
  };
}

LocateScope _scopeOf(String ownerId, LocateSituation situation) {
  if (situation.shownOwnerIds.contains(ownerId)) {
    return const LocateScope.shown();
  }
  return ownerId == situation.ownUserId ? const LocateScope.own() : LocateScope.partner(ownerId);
}
