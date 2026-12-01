import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';

import 'helpers.dart';

void main() {
  group('LibraryScope storage format', () {
    test('round-trips every mode', () {
      for (final scope in [
        const LibraryScope.all(),
        const LibraryScope.allPartners(),
        LibraryScope.custom(const {ownerId, alexId}),
        LibraryScope.custom(const {}),
      ]) {
        expect(LibraryScope.fromJson(scope.toJson()), scope);
      }
    });

    test('rejects damaged data instead of guessing a scope', () {
      expect(LibraryScope.fromJson(null), isNull);
      expect(LibraryScope.fromJson('all'), isNull);
      expect(LibraryScope.fromJson({'mode': 'everything'}), isNull);
      expect(LibraryScope.fromJson({'mode': 'custom'}), isNull);
      expect(LibraryScope.fromJson({'mode': 'custom', 'ownerIds': 'a'}), isNull);
      expect(
        LibraryScope.fromJson({
          'mode': 'custom',
          'ownerIds': [1, 2],
        }),
        isNull,
      );
    });

    test('custom scopes compare by their owner IDs, not their order', () {
      expect(LibraryScope.custom(const [alexId, blakeId]), LibraryScope.custom(const [blakeId, alexId]));
      expect(LibraryScope.custom(const [alexId]), isNot(LibraryScope.custom(const [blakeId])));
    });
  });

  group('LibraryDirectory', () {
    test('never lists the user as their own partner and lists each partner once', () {
      final directory = directoryOf([
        partnerLibrary(ownerId, 'Olivia Owner'),
        partnerLibrary(alexId, 'Alex Partner'),
        partnerLibrary(alexId, 'Alex Partner'),
      ]);
      expect(directory.partners.map((partner) => partner.userId), [alexId]);
    });

    test('only partners shown in the timeline are searchable', () {
      expect(standardDirectory().searchablePartnerIds, {alexId, blakeId});
    });
  });

  group('resolveLibraryScope', () {
    ResolvedLibraryScope resolve(LibraryScope scope, {LibraryDirectory? directory}) =>
        resolveLibraryScope(scope, ownUserId: ownerId, directory: directory ?? standardDirectory());

    test('all libraries filters nothing (upstream behaviour)', () {
      final resolved = resolve(const LibraryScope.all());
      expect(resolved.owners.isUnrestricted, isTrue);
      expect(resolved.isRestricted, isFalse);
      expect(resolved.canSearch, isTrue);
      for (final id in [ownerId, alexId, blakeId, caseyId, evanId]) {
        expect(resolved.owners.accepts(id), isTrue);
      }
    });

    test('my library only accepts the user\'s own assets', () {
      final owners = resolve(LibraryScope.custom(const {ownerId})).owners;
      expect(owners.accepts(ownerId), isTrue);
      expect(owners.accepts(alexId), isFalse);
      expect(owners.accepts(blakeId), isFalse);
    });

    test('a single partner accepts that partner only', () {
      final alexOnly = resolve(LibraryScope.custom(const {alexId})).owners;
      expect(alexOnly.accepts(alexId), isTrue);
      expect(alexOnly.accepts(ownerId), isFalse);
      expect(alexOnly.accepts(blakeId), isFalse);

      final blakeOnly = resolve(LibraryScope.custom(const {blakeId})).owners;
      expect(blakeOnly.accepts(blakeId), isTrue);
      expect(blakeOnly.accepts(ownerId), isFalse);
      expect(blakeOnly.accepts(alexId), isFalse);
    });

    test('several partners accept exactly those partners', () {
      final owners = resolve(LibraryScope.custom(const {alexId, blakeId})).owners;
      expect(owners.accepts(alexId), isTrue);
      expect(owners.accepts(blakeId), isTrue);
      expect(owners.accepts(ownerId), isFalse);
      expect(owners.accepts(evanId), isFalse);
    });

    test('my library plus one partner', () {
      final owners = resolve(LibraryScope.custom(const {ownerId, alexId})).owners;
      expect(owners.accepts(ownerId), isTrue);
      expect(owners.accepts(alexId), isTrue);
      expect(owners.accepts(blakeId), isFalse);
    });

    test('all partner libraries excludes the user\'s own assets', () {
      final resolved = resolve(const LibraryScope.allPartners());
      expect(resolved.canSearch, isTrue);
      expect(resolved.owners.accepts(ownerId), isFalse);
      expect(resolved.owners.accepts(alexId), isTrue);
      expect(resolved.owners.accepts(blakeId), isTrue);
    });

    test('an account with no partners cannot search "all partner libraries"', () {
      final resolved = resolve(const LibraryScope.allPartners(), directory: directoryOf(const []));
      expect(resolved.problem, ScopeProblem.noPartners);
      expect(resolved.canSearch, isFalse);
      expect(resolved.owners.accepts(ownerId), isFalse);
    });

    test('an account with no partners can still search everything or its own library', () {
      final none = directoryOf(const []);
      expect(resolve(const LibraryScope.all(), directory: none).canSearch, isTrue);
      expect(resolve(LibraryScope.custom(const {ownerId}), directory: none).canSearch, isTrue);
    });

    test('a revoked partner is removed and the search is not widened', () {
      final withoutAlex = directoryOf([partnerLibrary(blakeId, 'Blake Partner')]);

      final onlyAlex = resolve(LibraryScope.custom(const {alexId}), directory: withoutAlex);
      expect(onlyAlex.removedOwnerIds, {alexId});
      expect(onlyAlex.problem, ScopeProblem.nothingSelected);
      expect(onlyAlex.canSearch, isFalse);
      expect(onlyAlex.scope, LibraryScope.custom(const {}));
      for (final id in [ownerId, alexId, blakeId]) {
        expect(onlyAlex.owners.accepts(id), isFalse, reason: 'must not broaden to $id');
      }

      final alexAndBlake = resolve(LibraryScope.custom(const {alexId, blakeId}), directory: withoutAlex);
      expect(alexAndBlake.removedOwnerIds, {alexId});
      expect(alexAndBlake.canSearch, isTrue);
      expect(alexAndBlake.scope, LibraryScope.custom(const {blakeId}));
      expect(alexAndBlake.owners.accepts(blakeId), isTrue);
      expect(alexAndBlake.owners.accepts(alexId), isFalse);
      expect(alexAndBlake.owners.accepts(ownerId), isFalse);
    });

    test('a partner with timeline display off is not searchable and is removed from a selection', () {
      final resolved = resolve(LibraryScope.custom(const {caseyId, alexId}));
      expect(resolved.removedOwnerIds, {caseyId});
      expect(resolved.scope, LibraryScope.custom(const {alexId}));
      expect(resolved.owners.accepts(caseyId), isFalse);
    });

    test('a stored selection is used as it is while the partner list is unknown', () {
      final resolved = resolveLibraryScope(LibraryScope.custom(const {alexId}), ownUserId: ownerId, directory: null);
      expect(resolved.directoryKnown, isFalse);
      expect(resolved.removedOwnerIds, isEmpty);
      expect(resolved.owners.accepts(alexId), isTrue);
      expect(resolved.owners.accepts(ownerId), isFalse);
    });

    test('results are invalidated when the filter or the searchable partners change', () {
      final before = resolve(const LibraryScope.allPartners());
      final same = resolve(const LibraryScope.allPartners());
      final partnerGone = resolve(
        const LibraryScope.allPartners(),
        directory: directoryOf([partnerLibrary(blakeId, 'Blake Partner')]),
      );
      final otherScope = resolve(LibraryScope.custom(const {alexId}));

      expect(same.invalidatesResultsOf(before), isFalse);
      expect(partnerGone.invalidatesResultsOf(before), isTrue);
      expect(otherScope.invalidatesResultsOf(before), isTrue);
    });

    test('a partner list that has just loaded does not by itself invalidate results', () {
      final unknown = resolveLibraryScope(const LibraryScope.all(), ownUserId: ownerId, directory: null);
      final loaded = resolve(const LibraryScope.all());
      expect(loaded.invalidatesResultsOf(unknown), isFalse);
    });

    test('a renamed partner keeps the same selection', () {
      final renamed = directoryOf([
        partnerLibrary(alexId, 'Alexandra Renamed'),
        partnerLibrary(blakeId, 'Blake Partner'),
      ]);
      final resolved = resolve(LibraryScope.custom(const {alexId}), directory: renamed);
      expect(resolved.removedOwnerIds, isEmpty);
      expect(resolved.owners.accepts(alexId), isTrue);
    });
  });
}
