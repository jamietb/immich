import 'dart:convert';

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
        expect(LibraryScope.fromJson(jsonDecode(jsonEncode(scope.toJson()))), scope, reason: 'through a real file');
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
      expect(
        LibraryScope.fromJson({
          'mode': 'custom',
          'ownerIds': [alexId, ''],
        }),
        isNull,
      );
    });

    test('custom scopes compare by their owner IDs, not their order', () {
      expect(LibraryScope.custom(const [alexId, blakeId]), LibraryScope.custom(const [blakeId, alexId]));
      expect(
        LibraryScope.custom(const [alexId, blakeId]).hashCode,
        LibraryScope.custom(const [blakeId, alexId]).hashCode,
      );
      expect(LibraryScope.custom(const [alexId]), isNot(LibraryScope.custom(const [blakeId])));
      expect(LibraryScope.custom(const {}), isNot(const LibraryScope.all()));
    });

    test('only "all libraries" is the default', () {
      expect(const LibraryScope.all().isAll, isTrue);
      expect(const LibraryScope.allPartners().isAll, isFalse);
      expect(LibraryScope.custom(const {ownerId}).isAll, isFalse);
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
      expect(directory.partnerIds, {alexId});
    });

    test('every partner who shares is listed; only those shown in the timeline are server-searchable', () {
      final directory = standardDirectory();
      expect(directory.partnerIds, {alexId, blakeId, caseyId});
      expect(directory.searchablePartnerIds, {alexId, blakeId});
      expect(directory.partner(caseyId)!.inTimeline, isFalse);
      expect(directory.partner(evanId), isNull);
    });

    test('"searchable" means "shown in the timeline"', () {
      expect(partnerLibrary(alexId, 'Alex Partner').searchable, isTrue);
      expect(partnerLibrary(caseyId, 'Casey Hidden', inTimeline: false).searchable, isFalse);
      expect(
        partnerLibrary(alexId, 'Alex Partner'),
        isNot(partnerLibrary(alexId, 'Alex Partner', inTimeline: false)),
        reason: 'hiding a partner is a change of the directory',
      );
    });

    test('partners are ordered by name, whatever their case', () {
      final directory = directoryOf([
        partnerLibrary(blakeId, 'blake'),
        partnerLibrary(caseyId, 'Casey'),
        partnerLibrary(alexId, 'Alex'),
      ]);
      expect(directory.partners.map((partner) => partner.userId), [alexId, blakeId, caseyId]);
    });
  });

  group('resolveLibraryScope', () {
    ResolvedLibraryScope resolve(LibraryScope scope, {LibraryDirectory? directory}) =>
        resolveLibraryScope(scope, ownUserId: ownerId, directory: directory ?? standardDirectory());

    ResolvedLibraryScope resolveUnknown(LibraryScope scope) =>
        resolveLibraryScope(scope, ownUserId: ownerId, directory: null);

    final noPartners = directoryOf(const []);
    final onlyHidden = directoryOf([partnerLibrary(caseyId, 'Casey Hidden', inTimeline: false)]);
    final withoutAlex = directoryOf([
      partnerLibrary(blakeId, 'Blake Partner'),
      partnerLibrary(caseyId, 'Casey Hidden', inTimeline: false),
    ]);

    group('all libraries', () {
      test('filters nothing (upstream behaviour) and names the user and timeline partners as owners', () {
        final resolved = resolve(const LibraryScope.all());
        expect(resolved.owners.isUnrestricted, isTrue);
        expect(resolved.isRestricted, isFalse);
        expect(resolved.canSearch, isTrue);
        expect(resolved.problem, ScopeProblem.none);
        for (final id in [ownerId, alexId, blakeId, caseyId, evanId]) {
          expect(resolved.owners.accepts(id), isTrue);
        }
        expect(resolved.ownerIds, {ownerId, alexId, blakeId}, reason: 'a hidden partner is never added by "all"');
        expect(resolved.serverOwnerIds, {ownerId, alexId, blakeId});
        expect(resolved.notServerSearchable, isEmpty);
        expect(resolved.includesOwn, isTrue);
        expect(resolved.removedOwnerIds, isEmpty);
        expect(resolved.scope, const LibraryScope.all());
      });

      test('with no partners it is the own library', () {
        final resolved = resolve(const LibraryScope.all(), directory: noPartners);
        expect(resolved.ownerIds, {ownerId});
        expect(resolved.serverOwnerIds, {ownerId});
        expect(resolved.canSearch, isTrue);
        expect(resolved.partnerIds, isEmpty);
      });

      test('with only a hidden partner it is the own library', () {
        final resolved = resolve(const LibraryScope.all(), directory: onlyHidden);
        expect(resolved.ownerIds, {ownerId});
        expect(resolved.partnerIds, {caseyId});
        expect(resolved.searchablePartnerIds, isEmpty);
      });

      test('while the partner list is unknown it covers the own library and stays usable', () {
        final resolved = resolveUnknown(const LibraryScope.all());
        expect(resolved.directoryKnown, isFalse);
        expect(resolved.ownerIds, {ownerId});
        expect(resolved.serverOwnerIds, {ownerId});
        expect(resolved.owners.isUnrestricted, isTrue);
        expect(resolved.canSearch, isTrue);
        expect(resolved.isRestricted, isFalse);
      });
    });

    group('all partner libraries', () {
      test('covers the partners shown in the timeline and never the own library', () {
        final resolved = resolve(const LibraryScope.allPartners());
        expect(resolved.canSearch, isTrue);
        expect(resolved.isRestricted, isTrue);
        expect(resolved.ownerIds, {alexId, blakeId}, reason: 'a hidden partner is never added by "all partners"');
        expect(resolved.serverOwnerIds, {alexId, blakeId});
        expect(resolved.notServerSearchable, isEmpty);
        expect(resolved.includesOwn, isFalse);
        expect(resolved.owners.accepts(ownerId), isFalse);
        expect(resolved.owners.accepts(alexId), isTrue);
        expect(resolved.owners.accepts(blakeId), isTrue);
        expect(resolved.scope, const LibraryScope.allPartners());
      });

      test('an account with no partners cannot use it', () {
        final resolved = resolve(const LibraryScope.allPartners(), directory: noPartners);
        expect(resolved.problem, ScopeProblem.noPartners);
        expect(resolved.canSearch, isFalse);
        expect(resolved.ownerIds, isEmpty);
        expect(resolved.serverOwnerIds, isEmpty);
        expect(resolved.owners.accepts(ownerId), isFalse);
        expect(resolved.includesOwn, isFalse);
      });

      test('a partner who is hidden from the timeline does not count', () {
        final resolved = resolve(const LibraryScope.allPartners(), directory: onlyHidden);
        expect(resolved.problem, ScopeProblem.noPartners);
        expect(resolved.ownerIds, isEmpty, reason: 'not widened to the hidden partner');
        expect(resolved.partnerIds, {caseyId});
      });

      test('the filter for server results accepts exactly the partners in the scope', () {
        final resolved = resolve(const LibraryScope.allPartners());
        for (final id in [ownerId, alexId, blakeId, caseyId, evanId]) {
          expect(resolved.owners.accepts(id), resolved.ownerIds.contains(id), reason: id);
        }
      });

      test('follows partners as they stop sharing', () {
        final resolved = resolve(const LibraryScope.allPartners(), directory: withoutAlex);
        expect(resolved.ownerIds, {blakeId});
        expect(resolved.removedOwnerIds, isEmpty, reason: 'nothing was selected by name');
      });

      test('while the partner list is unknown it names no owner and reports no problem yet', () {
        final resolved = resolveUnknown(const LibraryScope.allPartners());
        expect(resolved.directoryKnown, isFalse);
        expect(resolved.problem, ScopeProblem.none);
        expect(resolved.ownerIds, isEmpty);
        expect(resolved.owners.accepts(ownerId), isFalse);
        expect(resolved.includesOwn, isFalse);
      });
    });

    group('chosen libraries', () {
      test('my library only accepts the user\'s own assets', () {
        final resolved = resolve(LibraryScope.custom(const {ownerId}));
        expect(resolved.owners.accepts(ownerId), isTrue);
        expect(resolved.owners.accepts(alexId), isFalse);
        expect(resolved.owners.accepts(blakeId), isFalse);
        expect(resolved.ownerIds, {ownerId});
        expect(resolved.serverOwnerIds, {ownerId});
        expect(resolved.includesOwn, isTrue);
        expect(resolved.isRestricted, isTrue);
      });

      test('a single partner accepts that partner only', () {
        final alexOnly = resolve(LibraryScope.custom(const {alexId}));
        expect(alexOnly.owners.accepts(alexId), isTrue);
        expect(alexOnly.owners.accepts(ownerId), isFalse);
        expect(alexOnly.owners.accepts(blakeId), isFalse);
        expect(alexOnly.ownerIds, {alexId});
        expect(alexOnly.serverOwnerIds, {alexId});
        expect(alexOnly.includesOwn, isFalse);

        final blakeOnly = resolve(LibraryScope.custom(const {blakeId})).owners;
        expect(blakeOnly.accepts(blakeId), isTrue);
        expect(blakeOnly.accepts(ownerId), isFalse);
        expect(blakeOnly.accepts(alexId), isFalse);
      });

      test('several partners accept exactly those partners', () {
        final resolved = resolve(LibraryScope.custom(const {alexId, blakeId}));
        expect(resolved.owners.accepts(alexId), isTrue);
        expect(resolved.owners.accepts(blakeId), isTrue);
        expect(resolved.owners.accepts(ownerId), isFalse);
        expect(resolved.owners.accepts(evanId), isFalse);
        expect(resolved.ownerIds, {alexId, blakeId});
      });

      test('my library plus one partner', () {
        final resolved = resolve(LibraryScope.custom(const {ownerId, alexId}));
        expect(resolved.owners.accepts(ownerId), isTrue);
        expect(resolved.owners.accepts(alexId), isTrue);
        expect(resolved.owners.accepts(blakeId), isFalse);
        expect(resolved.ownerIds, {ownerId, alexId});
        expect(resolved.includesOwn, isTrue);
      });

      test('an account with no partners can still use everything or its own library', () {
        expect(resolve(const LibraryScope.all(), directory: noPartners).canSearch, isTrue);
        expect(resolve(LibraryScope.custom(const {ownerId}), directory: noPartners).canSearch, isTrue);
      });

      test('a partner hidden from the timeline stays selected, and is known not to be server-searchable', () {
        final resolved = resolve(LibraryScope.custom(const {caseyId, alexId}));
        expect(resolved.removedOwnerIds, isEmpty, reason: 'Casey still shares');
        expect(resolved.scope, LibraryScope.custom(const {caseyId, alexId}));
        expect(resolved.ownerIds, {caseyId, alexId});
        expect(resolved.owners.accepts(caseyId), isTrue);
        expect(resolved.serverOwnerIds, {alexId});
        expect(resolved.notServerSearchable, {caseyId});
        expect(resolved.canSearch, isTrue);
      });

      test('a hidden partner alone is a usable choice the server cannot search', () {
        final resolved = resolve(LibraryScope.custom(const {caseyId}));
        expect(resolved.problem, ScopeProblem.none);
        expect(resolved.ownerIds, {caseyId});
        expect(resolved.serverOwnerIds, isEmpty);
        expect(resolved.notServerSearchable, {caseyId});
        expect(resolved.includesOwn, isFalse);
      });

      test('my library plus a hidden partner: the server covers my library only', () {
        final resolved = resolve(LibraryScope.custom(const {ownerId, caseyId}));
        expect(resolved.ownerIds, {ownerId, caseyId});
        expect(resolved.serverOwnerIds, {ownerId});
        expect(resolved.notServerSearchable, {caseyId});
      });

      test('a revoked partner is removed and the choice is not widened', () {
        final onlyAlex = resolve(LibraryScope.custom(const {alexId}), directory: withoutAlex);
        expect(onlyAlex.removedOwnerIds, {alexId});
        expect(onlyAlex.problem, ScopeProblem.nothingSelected);
        expect(onlyAlex.canSearch, isFalse);
        expect(onlyAlex.scope, LibraryScope.custom(const {}));
        expect(onlyAlex.ownerIds, isEmpty);
        expect(onlyAlex.serverOwnerIds, isEmpty);
        expect(onlyAlex.notServerSearchable, isEmpty);
        expect(onlyAlex.includesOwn, isFalse);
        expect(onlyAlex.isRestricted, isTrue, reason: 'an emptied choice is still a restriction');
        for (final id in [ownerId, alexId, blakeId, caseyId]) {
          expect(onlyAlex.owners.accepts(id), isFalse, reason: 'must not broaden to $id');
        }

        final alexAndBlake = resolve(LibraryScope.custom(const {alexId, blakeId}), directory: withoutAlex);
        expect(alexAndBlake.removedOwnerIds, {alexId});
        expect(alexAndBlake.canSearch, isTrue);
        expect(alexAndBlake.scope, LibraryScope.custom(const {blakeId}));
        expect(alexAndBlake.ownerIds, {blakeId});
        expect(alexAndBlake.owners.accepts(blakeId), isTrue);
        expect(alexAndBlake.owners.accepts(alexId), isFalse);
        expect(alexAndBlake.owners.accepts(ownerId), isFalse);
      });

      test('a revoked hidden partner is removed like any other', () {
        final resolved = resolve(LibraryScope.custom(const {ownerId, caseyId}), directory: noPartners);
        expect(resolved.removedOwnerIds, {caseyId});
        expect(resolved.ownerIds, {ownerId});
        expect(resolved.notServerSearchable, isEmpty);
      });

      test('somebody who never shared cannot be part of a choice', () {
        final resolved = resolve(LibraryScope.custom(const {evanId, alexId}));
        expect(resolved.removedOwnerIds, {evanId});
        expect(resolved.ownerIds, {alexId});
        expect(resolved.owners.accepts(evanId), isFalse);
      });

      test('an empty choice is a problem, never "everything"', () {
        for (final resolved in [
          resolve(LibraryScope.custom(const {})),
          resolveUnknown(LibraryScope.custom(const {})),
        ]) {
          expect(resolved.problem, ScopeProblem.nothingSelected);
          expect(resolved.ownerIds, isEmpty);
          expect(resolved.owners.accepts(ownerId), isFalse);
          expect(resolved.owners.isUnrestricted, isFalse);
        }
      });

      test('a stored selection is used as it is while the partner list is unknown', () {
        final resolved = resolveUnknown(LibraryScope.custom(const {alexId, caseyId}));
        expect(resolved.directoryKnown, isFalse);
        expect(resolved.removedOwnerIds, isEmpty);
        expect(resolved.scope, LibraryScope.custom(const {alexId, caseyId}));
        expect(resolved.ownerIds, {alexId, caseyId});
        expect(resolved.owners.accepts(alexId), isTrue);
        expect(resolved.owners.accepts(ownerId), isFalse);
        expect(resolved.partnerIds, isEmpty);
        expect(resolved.searchablePartnerIds, isEmpty);
      });

      test('while the partner list is unknown no chosen partner is declared out of the server\'s reach', () {
        final resolved = resolveUnknown(LibraryScope.custom(const {alexId}));
        expect(resolved.notServerSearchable, isEmpty, reason: 'nothing is known about Alex yet');
        expect(resolved.serverOwnerIds, {alexId});
      });

      test('a renamed partner keeps the same selection', () {
        final renamed = directoryOf([
          partnerLibrary(alexId, 'Alexandra Renamed'),
          partnerLibrary(blakeId, 'Blake Partner'),
        ]);
        final resolved = resolve(LibraryScope.custom(const {alexId}), directory: renamed);
        expect(resolved.removedOwnerIds, isEmpty);
        expect(resolved.owners.accepts(alexId), isTrue);
        expect(resolved.ownerIds, {alexId});
      });
    });

    test('whatever the choice and the partner list, the owners are a subset of what was chosen and is shared', () {
      final scopes = [
        const LibraryScope.all(),
        const LibraryScope.allPartners(),
        for (final ids in [
          <String>{},
          {ownerId},
          {alexId},
          {caseyId},
          {evanId},
          {ownerId, alexId, blakeId, caseyId, evanId},
        ])
          LibraryScope.custom(ids),
      ];
      final directories = [null, standardDirectory(), noPartners, onlyHidden, withoutAlex];

      for (final scope in scopes) {
        for (final directory in directories) {
          final resolved = resolveLibraryScope(scope, ownUserId: ownerId, directory: directory);
          final reason = '$scope with ${directory == null ? 'unknown' : '${directory.partners.length} partner(s)'}';
          final shared = {ownerId, ...?directory?.partnerIds};

          if (directory != null) {
            expect(shared.containsAll(resolved.ownerIds), isTrue, reason: 'only libraries that are shared: $reason');
          }
          if (scope.mode == LibraryScopeMode.custom) {
            expect(scope.ownerIds.containsAll(resolved.ownerIds), isTrue, reason: 'never widened: $reason');
            expect(resolved.removedOwnerIds, scope.ownerIds.difference(resolved.scope.ownerIds), reason: reason);
            // The filter for server results is exactly the owner set.
            for (final id in [ownerId, alexId, blakeId, caseyId, evanId]) {
              expect(resolved.owners.accepts(id), resolved.ownerIds.contains(id), reason: '$id in $reason');
            }
          }
          for (final id in resolved.ownerIds) {
            expect(resolved.owners.accepts(id), isTrue, reason: reason);
          }
          expect(resolved.ownerIds.containsAll(resolved.serverOwnerIds), isTrue, reason: reason);
          expect(resolved.notServerSearchable, resolved.ownerIds.difference(resolved.serverOwnerIds), reason: reason);
          expect(resolved.canSearch, resolved.problem == ScopeProblem.none, reason: reason);
          if (!resolved.canSearch) {
            expect(resolved.ownerIds, isEmpty, reason: 'a problem names no owner: $reason');
            expect(resolved.serverOwnerIds, isEmpty, reason: reason);
          }
          expect(resolved.isRestricted, !scope.isAll, reason: reason);
          expect(resolved.includesOwn, resolved.ownerIds.contains(ownerId), reason: reason);
          expect(resolved.ownUserId, ownerId);
          expect(resolved.directoryKnown, directory != null, reason: reason);
        }
      }
    });

    group('invalidatesResultsOf', () {
      test('nothing changed: results stay', () {
        for (final scope in [
          const LibraryScope.all(),
          const LibraryScope.allPartners(),
          LibraryScope.custom(const {alexId, caseyId}),
        ]) {
          expect(resolve(scope).invalidatesResultsOf(resolve(scope)), isFalse, reason: '$scope');
          expect(resolve(scope), resolve(scope));
          expect(resolve(scope).hashCode, resolve(scope).hashCode);
        }
      });

      test('another choice of libraries', () {
        final before = resolve(const LibraryScope.allPartners());
        expect(resolve(LibraryScope.custom(const {alexId})).invalidatesResultsOf(before), isTrue);
        expect(resolve(const LibraryScope.all()).invalidatesResultsOf(before), isTrue);
        expect(
          resolve(LibraryScope.custom(const {alexId, blakeId})).invalidatesResultsOf(before),
          isTrue,
          reason: 'the same owners today, but a different rule',
        );
      });

      test('a partner stopped sharing', () {
        for (final scope in [
          const LibraryScope.all(),
          const LibraryScope.allPartners(),
          LibraryScope.custom(const {alexId, blakeId}),
          LibraryScope.custom(const {blakeId}),
        ]) {
          expect(
            resolve(scope, directory: withoutAlex).invalidatesResultsOf(resolve(scope)),
            isTrue,
            reason: 'a revoked partner\'s assets must not linger on screen ($scope)',
          );
        }
      });

      test('a partner was hidden from or returned to the timeline', () {
        final caseyShown = directoryOf([
          partnerLibrary(alexId, 'Alex Partner'),
          partnerLibrary(blakeId, 'Blake Partner'),
          partnerLibrary(caseyId, 'Casey Hidden'),
        ]);
        for (final scope in [
          const LibraryScope.all(),
          const LibraryScope.allPartners(),
          LibraryScope.custom(const {caseyId}),
        ]) {
          expect(resolve(scope, directory: caseyShown).invalidatesResultsOf(resolve(scope)), isTrue, reason: '$scope');
          expect(resolve(scope).invalidatesResultsOf(resolve(scope, directory: caseyShown)), isTrue, reason: '$scope');
        }
      });

      test('the choice became unusable, or usable again', () {
        final usable = resolve(const LibraryScope.allPartners());
        final unusable = resolve(const LibraryScope.allPartners(), directory: noPartners);
        expect(unusable.invalidatesResultsOf(usable), isTrue);
        expect(usable.invalidatesResultsOf(unusable), isTrue);
      });

      test('a renamed partner changes nothing', () {
        final renamed = directoryOf([
          partnerLibrary(alexId, 'Alexandra Renamed'),
          partnerLibrary(blakeId, 'Blake Partner'),
          partnerLibrary(caseyId, 'Casey Hidden', inTimeline: false),
        ]);
        final scope = LibraryScope.custom(const {alexId});
        expect(resolve(scope, directory: renamed).invalidatesResultsOf(resolve(scope)), isFalse);
      });

      test('a partner list that has just loaded does not by itself invalidate results', () {
        expect(
          resolve(const LibraryScope.all()).invalidatesResultsOf(resolveUnknown(const LibraryScope.all())),
          isFalse,
        );
        final custom = LibraryScope.custom(const {alexId});
        expect(resolve(custom).invalidatesResultsOf(resolveUnknown(custom)), isFalse);
      });

      test('a partner list that has just loaded and removes a chosen library does invalidate them', () {
        final custom = LibraryScope.custom(const {alexId, blakeId});
        expect(resolve(custom, directory: withoutAlex).invalidatesResultsOf(resolveUnknown(custom)), isTrue);
      });
    });
  });

  group('LibraryPreferences', () {
    final custom = LibraryScope.custom(const {alexId, caseyId});

    test('by default the app shows everything, search follows the app and badges are on', () {
      const prefs = LibraryPreferences();
      expect(prefs.global, const LibraryScope.all());
      expect(prefs.searchOverride, isNull);
      expect(prefs.search, const LibraryScope.all());
      expect(prefs.ownerBadges, isTrue);
    });

    test('search uses its own choice when it has one, else the app-wide one', () {
      expect(LibraryPreferences(global: custom).search, custom);
      expect(
        LibraryPreferences(global: custom, searchOverride: const LibraryScope.allPartners()).search,
        const LibraryScope.allPartners(),
      );
      expect(
        LibraryPreferences(global: custom, searchOverride: const LibraryScope.all()).search,
        const LibraryScope.all(),
        reason: 'an own choice of "all" is still an own choice',
      );
    });

    test('copyWith changes one thing at a time', () {
      final prefs = LibraryPreferences(global: custom, searchOverride: const LibraryScope.allPartners());

      final otherGlobal = prefs.copyWith(global: const LibraryScope.all());
      expect(otherGlobal.global, const LibraryScope.all());
      expect(otherGlobal.searchOverride, const LibraryScope.allPartners());
      expect(otherGlobal.ownerBadges, isTrue);

      final otherSearch = prefs.copyWith(searchOverride: () => LibraryScope.custom(const {ownerId}));
      expect(otherSearch.global, custom);
      expect(otherSearch.searchOverride, LibraryScope.custom(const {ownerId}));

      final following = prefs.copyWith(searchOverride: () => null);
      expect(following.searchOverride, isNull);
      expect(following.search, custom);
      expect(following.global, custom);

      final noBadges = prefs.copyWith(ownerBadges: false);
      expect(noBadges.ownerBadges, isFalse);
      expect(noBadges.global, custom);
      expect(noBadges.searchOverride, const LibraryScope.allPartners());

      expect(prefs.copyWith(), prefs);
    });

    test('compares by value', () {
      expect(
        LibraryPreferences(global: custom, searchOverride: const LibraryScope.all(), ownerBadges: false),
        LibraryPreferences(
          global: LibraryScope.custom(const {caseyId, alexId}),
          searchOverride: const LibraryScope.all(),
          ownerBadges: false,
        ),
      );
      expect(
        LibraryPreferences(global: custom).hashCode,
        LibraryPreferences(global: LibraryScope.custom(const {caseyId, alexId})).hashCode,
      );
      expect(LibraryPreferences(global: custom), isNot(const LibraryPreferences()));
      expect(
        const LibraryPreferences(searchOverride: LibraryScope.all()),
        isNot(const LibraryPreferences()),
        reason: 'following the app and choosing "all" for search are different states',
      );
      expect(const LibraryPreferences(ownerBadges: false), isNot(const LibraryPreferences()));
    });

    group('storage format', () {
      test('writes only what differs from the default', () {
        expect(const LibraryPreferences().toJson(), {
          'global': {'mode': 'all'},
        });
        expect(
          LibraryPreferences(global: custom, searchOverride: const LibraryScope.all(), ownerBadges: false).toJson(),
          {
            'global': {
              'mode': 'custom',
              'ownerIds': [alexId, caseyId],
            },
            'search': {'mode': 'all'},
            'ownerBadges': false,
          },
        );
      });

      test('round-trips every combination, also through a real file', () {
        final scopes = [
          const LibraryScope.all(),
          const LibraryScope.allPartners(),
          custom,
          LibraryScope.custom(const {}),
        ];
        for (final global in scopes) {
          for (final search in <LibraryScope?>[null, ...scopes]) {
            for (final badges in [true, false]) {
              final prefs = LibraryPreferences(global: global, searchOverride: search, ownerBadges: badges);
              expect(LibraryPreferences.fromJson(prefs.toJson()), prefs);
              expect(LibraryPreferences.fromJson(jsonDecode(jsonEncode(prefs.toJson()))), prefs);
            }
          }
        }
      });

      test('an absent or null search choice means "same as the app"', () {
        final prefs = LibraryPreferences.fromJson({
          'global': {'mode': 'allPartners'},
          'search': null,
        });
        expect(prefs, const LibraryPreferences(global: LibraryScope.allPartners()));
        expect(prefs!.searchOverride, isNull);
      });

      test('rejects damaged data instead of guessing', () {
        const all = {'mode': 'all'};
        final damaged = <Object?>[
          null,
          'all',
          42,
          const <Object?>[],
          const <String, Object?>{},
          {'global': null},
          {'global': 'all'},
          {
            'global': {'mode': 'everything'},
          },
          {
            'global': {'mode': 'custom'},
          },
          {'search': all},
          {'global': all, 'search': 'all'},
          {
            'global': all,
            'search': {'mode': 'everything'},
          },
          {
            'global': all,
            'search': {
              'mode': 'custom',
              'ownerIds': [1],
            },
          },
          {'global': all, 'ownerBadges': 'no'},
          {'global': all, 'ownerBadges': 0},
        ];
        for (final json in damaged) {
          expect(LibraryPreferences.fromJson(json), isNull, reason: '$json');
        }
      });
    });

    group('what release 001 stored (a bare search scope)', () {
      test('chosen libraries become the search screen\'s own choice; the app starts with everything', () {
        final migrated = LibraryPreferences.fromJson({
          'mode': 'custom',
          'ownerIds': [alexId, blakeId],
        });
        expect(migrated, isNotNull);
        expect(migrated!.global, const LibraryScope.all(), reason: 'release 001 never limited the rest of the app');
        expect(migrated.searchOverride, LibraryScope.custom(const {alexId, blakeId}));
        expect(migrated.search, LibraryScope.custom(const {alexId, blakeId}), reason: 'search keeps its libraries');
        expect(migrated.ownerBadges, isTrue);
      });

      test('"all partner libraries" becomes the search screen\'s own choice', () {
        final migrated = LibraryPreferences.fromJson({'mode': 'allPartners'})!;
        expect(migrated.global, const LibraryScope.all());
        expect(migrated.searchOverride, const LibraryScope.allPartners());
      });

      test('"all libraries" leaves the search following the app', () {
        final migrated = LibraryPreferences.fromJson({'mode': 'all'});
        expect(migrated, const LibraryPreferences());
        expect(migrated!.searchOverride, isNull);
      });

      test('a selection that had been emptied stays empty: it is not widened by the migration', () {
        final migrated = LibraryPreferences.fromJson({'mode': 'custom', 'ownerIds': <String>[]})!;
        expect(migrated.searchOverride, LibraryScope.custom(const {}));
        expect(
          resolveLibraryScope(migrated.search, ownUserId: ownerId, directory: standardDirectory()).problem,
          ScopeProblem.nothingSelected,
        );
      });

      test('garbage is rejected, not guessed', () {
        final garbage = <Object?>[
          {'mode': 'everything'},
          {'mode': null},
          {'mode': 3},
          {'mode': 'custom'},
          {'mode': 'custom', 'ownerIds': alexId},
          {
            'mode': 'custom',
            'ownerIds': [alexId, 7],
          },
          {
            'mode': 'custom',
            'ownerIds': [''],
          },
        ];
        for (final json in garbage) {
          expect(LibraryPreferences.fromJson(json), isNull, reason: '$json');
        }
      });

      test('exactly what release 001 wrote to its file is understood', () {
        // The text release 001 produced for LibraryScope.custom({alex, blake}).toJson().
        final stored = jsonDecode('{"mode":"custom","ownerIds":["$alexId","$blakeId"]}');
        expect(LibraryPreferences.fromJson(stored)!.searchOverride, LibraryScope.custom(const {alexId, blakeId}));
        expect(
          LibraryPreferences.fromJson(jsonDecode('{"mode":"allPartners"}'))!.searchOverride?.mode,
          LibraryScopeMode.allPartners,
        );
        expect(LibraryPreferences.fromJson(jsonDecode('{"mode":"all"}'))!.searchOverride, isNull);
      });

      test('once migrated it is written in the new shape and reads back the same', () {
        final migrated = LibraryPreferences.fromJson({
          'mode': 'custom',
          'ownerIds': [alexId],
        })!;
        final json = migrated.toJson();
        expect(json.containsKey('mode'), isFalse);
        expect(json, {
          'global': {'mode': 'all'},
          'search': {
            'mode': 'custom',
            'ownerIds': [alexId],
          },
        });
        expect(LibraryPreferences.fromJson(json), migrated);
      });

      test('new preferences are never mistaken for the old shape', () {
        final prefs = LibraryPreferences(global: custom);
        expect(LibraryPreferences.fromJson(prefs.toJson())!.global, custom);
        expect(LibraryPreferences.fromJson(prefs.toJson())!.searchOverride, isNull);
      });
    });
  });
}
