// SL-001 – Partner Library Search Filtering.
//
// Pure models and rules for choosing which libraries a search covers. Nothing in
// this file talks to Flutter, Riverpod, the database or the network, so the rules
// can be unit tested exhaustively. See docs/skylab/partner-search.md.

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/user.model.dart';

const _setEquality = SetEquality<String>();

/// How the set of libraries to search is chosen.
enum LibraryScopeMode {
  /// Everything the server searches for this account. This is the upstream
  /// behaviour: results are not filtered on the device.
  all,

  /// Every partner library and never the user's own. Follows partners as they
  /// are added or removed.
  allPartners,

  /// An explicit list of library owners: the user's own ID and/or partner IDs.
  custom,
}

/// The user's choice of libraries to search. Stored per server and account.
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

  /// Whether the server includes this partner in search. Immich v3.4.2 only
  /// searches partners whose "show in timeline" setting is on.
  final bool searchable;

  const PartnerLibrary({required this.user, required this.searchable});

  String get userId => user.id;

  @override
  bool operator ==(Object other) => other is PartnerLibrary && other.user == user && other.searchable == searchable;

  @override
  int get hashCode => Object.hash(user, searchable);
}

/// The libraries the signed-in user can see: their own plus incoming partners.
@immutable
class LibraryDirectory {
  final String ownUserId;
  final List<PartnerLibrary> partners;

  LibraryDirectory({required this.ownUserId, required Iterable<PartnerLibrary> partners})
    : partners = List.unmodifiable(
        // The user can never be their own partner, and one partner appears once.
        {
          for (final partner in partners)
            if (partner.userId != ownUserId) partner.userId: partner,
        }.values.sortedBy((partner) => partner.user.name.toLowerCase()),
      );

  Set<String> get searchablePartnerIds => {
    for (final partner in partners)
      if (partner.searchable) partner.userId,
  };

  PartnerLibrary? partner(String userId) => partners.firstWhereOrNull((partner) => partner.userId == userId);

  @override
  bool operator ==(Object other) =>
      other is LibraryDirectory &&
      other.ownUserId == ownUserId &&
      const ListEquality<PartnerLibrary>().equals(other.partners, partners);

  @override
  int get hashCode => Object.hash(ownUserId, const ListEquality<PartnerLibrary>().hash(partners));
}

/// Why a scope cannot be searched right now.
enum ScopeProblem {
  none,

  /// A custom scope with no usable library left, for example after the only
  /// selected partner stopped sharing.
  nothingSelected,

  /// "All partner libraries" was chosen and no partner library is searchable.
  noPartners,
}

/// A [LibraryScope] checked against the libraries that exist right now.
@immutable
class ResolvedLibraryScope {
  /// The scope with libraries that are no longer searchable removed.
  final LibraryScope scope;

  /// The filter to apply to search results.
  final OwnerFilter owners;

  /// Selected owner IDs that were dropped because they are no longer searchable.
  final Set<String> removedOwnerIds;

  /// False while the partner list is still unknown (not yet loaded).
  final bool directoryKnown;

  /// Partners the server currently searches, for change detection.
  final Set<String> searchablePartnerIds;

  final ScopeProblem problem;

  const ResolvedLibraryScope({
    required this.scope,
    required this.owners,
    required this.removedOwnerIds,
    required this.directoryKnown,
    required this.searchablePartnerIds,
    required this.problem,
  });

  bool get canSearch => problem == ScopeProblem.none;

  bool get isRestricted => !owners.isUnrestricted;

  /// Whether results fetched under [previous] may be shown under this scope.
  ///
  /// Results must be refetched when the owner filter changes, when the scope
  /// stops or starts being searchable, or when the set of searchable partners
  /// changes (a revoked partner's assets must not linger on screen).
  bool invalidatesResultsOf(ResolvedLibraryScope previous) {
    if (owners != previous.owners || problem != previous.problem) {
      return true;
    }
    return previous.directoryKnown &&
        directoryKnown &&
        !_setEquality.equals(searchablePartnerIds, previous.searchablePartnerIds);
  }

  @override
  bool operator ==(Object other) =>
      other is ResolvedLibraryScope &&
      other.scope == scope &&
      other.owners == owners &&
      other.directoryKnown == directoryKnown &&
      other.problem == problem &&
      _setEquality.equals(other.removedOwnerIds, removedOwnerIds) &&
      _setEquality.equals(other.searchablePartnerIds, searchablePartnerIds);

  @override
  int get hashCode => Object.hash(
    scope,
    owners,
    directoryKnown,
    problem,
    _setEquality.hash(removedOwnerIds),
    _setEquality.hash(searchablePartnerIds),
  );
}

/// Checks [scope] against the libraries in [directory].
///
/// The result never covers more than the user chose: owners that are no longer
/// searchable are removed, and a scope left with nothing reports a
/// [ScopeProblem] instead of widening to the user's own library or to other
/// partners. While [directory] is null (not loaded yet) a custom scope is used
/// exactly as stored; the server still enforces access.
ResolvedLibraryScope resolveLibraryScope(
  LibraryScope scope, {
  required String ownUserId,
  required LibraryDirectory? directory,
}) {
  final searchable = directory?.searchablePartnerIds ?? const <String>{};
  final known = directory != null;

  switch (scope.mode) {
    case LibraryScopeMode.all:
      return ResolvedLibraryScope(
        scope: scope,
        owners: const UnrestrictedOwners(),
        removedOwnerIds: const {},
        directoryKnown: known,
        searchablePartnerIds: searchable,
        problem: ScopeProblem.none,
      );
    case LibraryScopeMode.allPartners:
      return ResolvedLibraryScope(
        scope: scope,
        owners: AllExceptOwner(ownUserId),
        removedOwnerIds: const {},
        directoryKnown: known,
        searchablePartnerIds: searchable,
        problem: known && searchable.isEmpty ? ScopeProblem.noPartners : ScopeProblem.none,
      );
    case LibraryScopeMode.custom:
      final valid = known
          ? scope.ownerIds.where((id) => id == ownUserId || searchable.contains(id)).toSet()
          : scope.ownerIds;
      return ResolvedLibraryScope(
        scope: known ? LibraryScope.custom(valid) : scope,
        owners: OnlyOwners(valid),
        removedOwnerIds: scope.ownerIds.difference(valid),
        directoryKnown: known,
        searchablePartnerIds: searchable,
        problem: valid.isEmpty ? ScopeProblem.nothingSelected : ScopeProblem.none,
      );
  }
}
