// SL-001 – Partner Library Search Filtering, extended by SL-002 – Global Library Filtering.
//
// Pure models and rules for choosing which libraries the app shows and searches.
// Nothing in this file talks to Flutter, Riverpod, the database or the network,
// so the rules can be unit tested exhaustively. See docs/skylab/library-scope.md.

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/user.model.dart';

const _setEquality = SetEquality<String>();

/// How the set of libraries is chosen.
enum LibraryScopeMode {
  /// The user's own library and every partner shown in their timeline. This is
  /// the upstream behaviour: nothing is filtered.
  all,

  /// Every partner library shown in the timeline and never the user's own.
  /// Follows partners as they are added or removed.
  allPartners,

  /// An explicit list of library owners: the user's own ID and/or partner IDs.
  custom,
}

/// A choice of libraries. Stored per server and account.
@immutable
class LibraryScope {
  final LibraryScopeMode mode;

  /// Owner (user) IDs for [LibraryScopeMode.custom]. Empty for the other modes.
  final Set<String> ownerIds;

  const LibraryScope.all() : mode = LibraryScopeMode.all, ownerIds = const {};

  const LibraryScope.allPartners() : mode = LibraryScopeMode.allPartners, ownerIds = const {};

  LibraryScope.custom(Iterable<String> ownerIds)
    : mode = LibraryScopeMode.custom,
      ownerIds = Set.unmodifiable(ownerIds);

  bool get isAll => mode == LibraryScopeMode.all;

  Map<String, Object?> toJson() => {
    'mode': mode.name,
    if (mode == LibraryScopeMode.custom) 'ownerIds': ownerIds.toList()..sort(),
  };

  /// Parses a stored scope. Returns null for anything unrecognised, so a damaged
  /// preference falls back to the default instead of to a guess.
  static LibraryScope? fromJson(Object? json) {
    if (json is! Map) {
      return null;
    }
    final mode = LibraryScopeMode.values.firstWhereOrNull((mode) => mode.name == json['mode']);
    switch (mode) {
      case null:
        return null;
      case LibraryScopeMode.all:
        return const LibraryScope.all();
      case LibraryScopeMode.allPartners:
        return const LibraryScope.allPartners();
      case LibraryScopeMode.custom:
        final ids = json['ownerIds'];
        if (ids is! List || ids.any((id) => id is! String || id.isEmpty)) {
          return null;
        }
        return LibraryScope.custom(ids.cast<String>());
    }
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is LibraryScope && other.mode == mode && _setEquality.equals(other.ownerIds, ownerIds));

  @override
  int get hashCode => Object.hash(mode, _setEquality.hash(ownerIds));

  @override
  String toString() =>
      'LibraryScope(${mode.name}${mode == LibraryScopeMode.custom ? ', ${ownerIds.length} owners' : ''})';
}

/// Decides, from an asset's owner ID alone, whether a search result is in scope.
@immutable
sealed class OwnerFilter {
  const OwnerFilter();

  bool accepts(String ownerId);

  /// True when nothing is filtered out (the upstream behaviour).
  bool get isUnrestricted => this is UnrestrictedOwners;
}

/// Accepts every owner the server returns.
class UnrestrictedOwners extends OwnerFilter {
  const UnrestrictedOwners();

  @override
  bool accepts(String ownerId) => true;

  @override
  bool operator ==(Object other) => other is UnrestrictedOwners;

  @override
  int get hashCode => (UnrestrictedOwners).hashCode;

  @override
  String toString() => 'OwnerFilter.unrestricted';
}

/// Accepts only assets owned by one of [ownerIds].
class OnlyOwners extends OwnerFilter {
  final Set<String> ownerIds;

  OnlyOwners(Iterable<String> ownerIds) : ownerIds = Set.unmodifiable(ownerIds);

  @override
  bool accepts(String ownerId) => ownerIds.contains(ownerId);

  @override
  bool operator ==(Object other) => other is OnlyOwners && _setEquality.equals(other.ownerIds, ownerIds);

  @override
  int get hashCode => _setEquality.hash(ownerIds);

  @override
  String toString() => 'OwnerFilter.only(${ownerIds.length})';
}

/// Accepts every owner except [ownerId] (used for "all partner libraries").
class AllExceptOwner extends OwnerFilter {
  final String ownerId;

  const AllExceptOwner(this.ownerId);

  @override
  bool accepts(String ownerId) => ownerId != this.ownerId;

  @override
  bool operator ==(Object other) => other is AllExceptOwner && other.ownerId == ownerId;

  @override
  int get hashCode => Object.hash(AllExceptOwner, ownerId);

  @override
  String toString() => 'OwnerFilter.allExceptOwn';
}

/// A partner who shares their library with the signed-in user (incoming share).
@immutable
class PartnerLibrary {
  final User user;

  /// The user's own "show in timeline" setting for this partner. Immich v3.4.2
  /// only includes such partners in the default timeline and in server search.
  /// A partner with it off can still be chosen explicitly: their library is on
  /// the device and can be browsed and filtered there.
  final bool inTimeline;

  const PartnerLibrary({required this.user, required this.inTimeline});

  String get userId => user.id;

  /// Whether the server's own search (smart search, text recognition) covers this partner.
  bool get searchable => inTimeline;

  @override
  bool operator ==(Object other) => other is PartnerLibrary && other.user == user && other.inTimeline == inTimeline;

  @override
  int get hashCode => Object.hash(user, inTimeline);
}

/// The libraries the signed-in user can see: their own plus incoming partners.
@immutable
class LibraryDirectory {
  final String ownUserId;
  final List<PartnerLibrary> partners;

  /// Whether the server itself gave this list. A list read from the app's database is not
  /// confirmed: the database is emptied at sign-out and is empty before the first sync, and
  /// neither says anything about who shares. Only a confirmed list may remove a library from a
  /// stored choice. An unconfirmed one still decides what is shown, so nothing is ever shown of
  /// a library that is missing from it.
  final bool confirmed;

  LibraryDirectory({required this.ownUserId, required Iterable<PartnerLibrary> partners, this.confirmed = true})
    : partners = List.unmodifiable(
        // The user can never be their own partner, and one partner appears once.
        {
          for (final partner in partners)
            if (partner.userId != ownUserId) partner.userId: partner,
        }.values.sortedBy((partner) => partner.user.name.toLowerCase()),
      );

  /// Partners shown in the timeline: the ones the default view and server search cover.
  Set<String> get searchablePartnerIds => {
    for (final partner in partners)
      if (partner.inTimeline) partner.userId,
  };

  /// Every partner who shares with the user, shown in the timeline or not.
  Set<String> get partnerIds => {for (final partner in partners) partner.userId};

  PartnerLibrary? partner(String userId) => partners.firstWhereOrNull((partner) => partner.userId == userId);

  @override
  bool operator ==(Object other) =>
      other is LibraryDirectory &&
      other.ownUserId == ownUserId &&
      other.confirmed == confirmed &&
      const ListEquality<PartnerLibrary>().equals(other.partners, partners);

  @override
  int get hashCode => Object.hash(ownUserId, confirmed, const ListEquality<PartnerLibrary>().hash(partners));
}

/// Why a scope cannot be shown or searched right now.
enum ScopeProblem {
  none,

  /// A custom scope with no usable library left, for example after the only
  /// selected partner stopped sharing.
  nothingSelected,

  /// "All partner libraries" was chosen and no partner is shown in the timeline.
  noPartners,
}

/// A [LibraryScope] checked against the libraries that exist right now.
@immutable
class ResolvedLibraryScope {
  /// The scope with libraries that are no longer shared removed.
  final LibraryScope scope;

  /// The owners whose assets are in scope, as concrete user IDs. Queries on the
  /// device use exactly this set, so a library that is not listed can never
  /// appear. Empty when there is a [problem].
  final Set<String> ownerIds;

  /// The part of [ownerIds] that the server's own search covers (the user and
  /// partners shown in the timeline).
  final Set<String> serverOwnerIds;

  /// The filter for results that come from the server.
  final OwnerFilter owners;

  /// Selected owner IDs that were dropped because they no longer share.
  final Set<String> removedOwnerIds;

  /// False while the partner list is still unknown (not yet loaded).
  final bool directoryKnown;

  /// Partners the server currently searches, for change detection.
  final Set<String> searchablePartnerIds;

  /// Every partner who currently shares, for change detection.
  final Set<String> partnerIds;

  final String ownUserId;

  final ScopeProblem problem;

  const ResolvedLibraryScope({
    required this.scope,
    required this.ownerIds,
    required this.serverOwnerIds,
    required this.owners,
    required this.removedOwnerIds,
    required this.directoryKnown,
    required this.searchablePartnerIds,
    required this.partnerIds,
    required this.ownUserId,
    required this.problem,
  });

  bool get canSearch => problem == ScopeProblem.none;

  /// Whether anything is narrowed compared with the upstream behaviour.
  bool get isRestricted => !scope.isAll;

  /// Whether the user's own library is part of the scope.
  bool get includesOwn => ownerIds.contains(ownUserId);

  /// Chosen libraries that smart search and text recognition cannot cover,
  /// because the server leaves out partners that are hidden from the timeline.
  Set<String> get notServerSearchable => ownerIds.difference(serverOwnerIds);

  /// Whether results fetched under [previous] may be shown under this scope.
  ///
  /// Results must be refetched when the owners change, when the scope stops or
  /// starts being usable, or when the set of partners changes (a revoked
  /// partner's assets must not linger on screen).
  bool invalidatesResultsOf(ResolvedLibraryScope previous) {
    if (owners != previous.owners ||
        scope != previous.scope ||
        problem != previous.problem ||
        (directoryKnown && previous.directoryKnown && !_setEquality.equals(ownerIds, previous.ownerIds))) {
      return true;
    }
    // A restricted scope whose reach changed, for instance when the partner list arrives and
    // one of the chosen partners turns out to be hidden from the timeline.
    if (isRestricted &&
        (!_setEquality.equals(ownerIds, previous.ownerIds) ||
            !_setEquality.equals(serverOwnerIds, previous.serverOwnerIds))) {
      return true;
    }
    return previous.directoryKnown &&
        directoryKnown &&
        (!_setEquality.equals(searchablePartnerIds, previous.searchablePartnerIds) ||
            !_setEquality.equals(partnerIds, previous.partnerIds));
  }

  @override
  bool operator ==(Object other) =>
      other is ResolvedLibraryScope &&
      other.scope == scope &&
      other.owners == owners &&
      other.directoryKnown == directoryKnown &&
      other.problem == problem &&
      other.ownUserId == ownUserId &&
      _setEquality.equals(other.ownerIds, ownerIds) &&
      _setEquality.equals(other.serverOwnerIds, serverOwnerIds) &&
      _setEquality.equals(other.removedOwnerIds, removedOwnerIds) &&
      _setEquality.equals(other.searchablePartnerIds, searchablePartnerIds) &&
      _setEquality.equals(other.partnerIds, partnerIds);

  @override
  int get hashCode => Object.hash(
    scope,
    owners,
    directoryKnown,
    problem,
    ownUserId,
    _setEquality.hash(ownerIds),
    _setEquality.hash(serverOwnerIds),
    _setEquality.hash(removedOwnerIds),
    _setEquality.hash(searchablePartnerIds),
    _setEquality.hash(partnerIds),
  );
}

/// Checks [scope] against the libraries in [directory].
///
/// The result never covers more than the user chose: owners that no longer share
/// are removed, and a scope left with nothing reports a [ScopeProblem] instead
/// of widening to the user's own library or to other partners. A partner who is
/// hidden from the timeline stays selectable when chosen by name, but is never
/// added by "all libraries" or "all partners". While [directory] is null (not
/// loaded yet) a custom scope is used exactly as stored.
ResolvedLibraryScope resolveLibraryScope(
  LibraryScope scope, {
  required String ownUserId,
  required LibraryDirectory? directory,
}) {
  final inTimeline = directory?.searchablePartnerIds ?? const <String>{};
  final partners = directory?.partnerIds ?? const <String>{};
  final known = directory != null;
  final serverUniverse = {ownUserId, ...inTimeline};

  ResolvedLibraryScope resolved({
    required LibraryScope scope,
    required Set<String> ownerIds,
    required OwnerFilter owners,
    Set<String> removed = const {},
    ScopeProblem problem = ScopeProblem.none,
  }) => ResolvedLibraryScope(
    scope: scope,
    ownerIds: problem == ScopeProblem.none ? ownerIds : const {},
    // Until the partner list is known nobody is declared out of the server's reach: the
    // server decides what it searches, and its results are filtered by owner anyway.
    serverOwnerIds: problem != ScopeProblem.none
        ? const {}
        : known
        ? ownerIds.intersection(serverUniverse)
        : ownerIds,
    owners: owners,
    removedOwnerIds: removed,
    directoryKnown: known,
    searchablePartnerIds: inTimeline,
    partnerIds: partners,
    ownUserId: ownUserId,
    problem: problem,
  );

  switch (scope.mode) {
    case LibraryScopeMode.all:
      return resolved(scope: scope, ownerIds: serverUniverse, owners: const UnrestrictedOwners());
    case LibraryScopeMode.allPartners:
      return resolved(
        scope: scope,
        ownerIds: inTimeline,
        // Exactly the partners in the scope once they are known. Before that, "anyone but me"
        // is the closest safe rule for what the server returns.
        owners: known ? OnlyOwners(inTimeline) : AllExceptOwner(ownUserId),
        problem: known && inTimeline.isEmpty ? ScopeProblem.noPartners : ScopeProblem.none,
      );
    case LibraryScopeMode.custom:
      final valid = known
          ? scope.ownerIds.where((id) => id == ownUserId || partners.contains(id)).toSet()
          : scope.ownerIds;
      return resolved(
        scope: known ? LibraryScope.custom(valid) : scope,
        ownerIds: valid,
        owners: OnlyOwners(valid),
        removed: scope.ownerIds.difference(valid),
        problem: valid.isEmpty ? ScopeProblem.nothingSelected : ScopeProblem.none,
      );
  }
}

/// What the user chose about libraries, for one account on one server.
@immutable
class LibraryPreferences {
  /// The app-wide choice: timeline, map, categories and, unless overridden, search.
  final LibraryScope global;

  /// A choice for the search screen only. Null means "same as the rest of the app".
  final LibraryScope? searchOverride;

  /// Whether thumbnails of other people's assets carry a small owner badge.
  final bool ownerBadges;

  const LibraryPreferences({this.global = const LibraryScope.all(), this.searchOverride, this.ownerBadges = true});

  /// The scope the search screen uses.
  LibraryScope get search => searchOverride ?? global;

  LibraryPreferences copyWith({LibraryScope? global, LibraryScope? Function()? searchOverride, bool? ownerBadges}) =>
      LibraryPreferences(
        global: global ?? this.global,
        searchOverride: searchOverride == null ? this.searchOverride : searchOverride(),
        ownerBadges: ownerBadges ?? this.ownerBadges,
      );

  Map<String, Object?> toJson() => {
    'global': global.toJson(),
    if (searchOverride != null) 'search': searchOverride!.toJson(),
    if (!ownerBadges) 'ownerBadges': false,
  };

  /// Parses stored preferences. Also accepts what release 001 stored: a bare
  /// scope, which was the search screen's choice. It becomes the search
  /// override, so the user's search keeps the libraries it had, and the rest of
  /// the app starts with the default.
  static LibraryPreferences? fromJson(Object? json) {
    if (json is! Map) {
      return null;
    }
    if (json.containsKey('mode')) {
      final legacy = LibraryScope.fromJson(json);
      return legacy == null ? null : LibraryPreferences(searchOverride: legacy.isAll ? null : legacy);
    }
    final global = LibraryScope.fromJson(json['global']);
    final search = json['search'] == null ? null : LibraryScope.fromJson(json['search']);
    final badges = json['ownerBadges'];
    if (global == null || (json['search'] != null && search == null) || (badges != null && badges is! bool)) {
      return null;
    }
    return LibraryPreferences(global: global, searchOverride: search, ownerBadges: badges != false);
  }

  @override
  bool operator ==(Object other) =>
      other is LibraryPreferences &&
      other.global == global &&
      other.searchOverride == searchOverride &&
      other.ownerBadges == ownerBadges;

  @override
  int get hashCode => Object.hash(global, searchOverride, ownerBadges);
}
