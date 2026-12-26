// SL-006 – the diagnostics: what is counted of a library, and that it is written out as
// numbers under the app's own labels.

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/skylab/perf/diagnostics_report.dart';

import '../../medium/repository_context.dart';
import '../../widget_tester_extensions.dart';

void main() {
  group('counting the library on the device', () {
    late MediumRepositoryContext ctx;

    setUp(() => ctx = MediumRepositoryContext());
    tearDown(() => ctx.dispose());

    test('own, each partner library by size, and what only albums show: numbers, no names', () async {
      final me = (await ctx.newUser(email: 'me@example.test')).id;
      final big = (await ctx.newUser(email: 'big.partner@example.test')).id;
      final small = (await ctx.newUser(email: 'small.partner@example.test')).id;
      final stranger = (await ctx.newUser(email: 'stranger@example.test')).id;
      await ctx.newPartner(sharedById: big, sharedWithId: me, inTimeline: true);
      await ctx.newPartner(sharedById: small, sharedWithId: me, inTimeline: false);
      // The other direction is not a library the user sees.
      await ctx.newPartner(sharedById: me, sharedWithId: stranger);
      for (var i = 0; i < 7; i++) {
        await ctx.newRemoteAsset(ownerId: me, createdAt: DateTime(2026, 1, 1 + i));
      }
      for (var i = 0; i < 5; i++) {
        await ctx.newRemoteAsset(ownerId: big, createdAt: DateTime(2026, 1, 1));
      }
      for (var i = 0; i < 2; i++) {
        await ctx.newRemoteAsset(ownerId: small, createdAt: DateTime(2025, 6, 1 + i));
      }
      for (var i = 0; i < 3; i++) {
        await ctx.newRemoteAsset(ownerId: stranger, createdAt: DateTime(2024, 6, 1));
      }
      await ctx.newLocalAsset();
      await ctx.newRemoteAlbum(ownerId: me, name: 'Holiday in Wales');

      final counts = await countLibrary(ctx.db, userId: me);
      expect(counts.assets, 17);
      expect(counts.own, 7);
      expect(counts.partnerSizes, [5, 2]);
      expect(counts.others, 3);
      expect(counts.local, 1);
      expect(counts.albums, 1);
      expect(
        counts.days,
        10,
        reason: '7 days of mine (one shared with the big partner), 2 of the small one, 1 of the stranger',
      );
    });

    test('without a user: the totals still come', () async {
      final owner = (await ctx.newUser()).id;
      await ctx.newRemoteAsset(ownerId: owner);
      final counts = await countLibrary(ctx.db, userId: null);
      expect(counts.assets, 1);
      expect(counts.own, isNull);
      expect(counts.partnerSizes, isEmpty);
    });
  });

  group('written out', () {
    testWidgets('a duration the way a person says it', (tester) async {
      late Translations t;
      await tester.pumpConsumerWidget(
        Builder(
          builder: (context) {
            t = context.t;
            return const SizedBox.shrink();
          },
        ),
      );
      expect(describeDuration(t, const Duration(seconds: 42)), '42 s');
      expect(describeDuration(t, const Duration(seconds: 119)), '119 s');
      expect(describeDuration(t, const Duration(minutes: 3, seconds: 10)), '3 min');
      expect(describeDuration(t, const Duration(hours: 5, minutes: 59)), '5 h');
      expect(describeDuration(t, const Duration(days: 3)), '3 d');
      expect(describeDuration(t, const Duration(seconds: -30)), '30 s');
    });

    test('as text: a title, sections, labelled rows and lines of their own', () {
      final text = diagnosticsAsText('SkyLab Photos: Performance diagnostics', const [
        DiagnosticsSection('Memory', [('Memory in use', '512 MB'), ('Memory warnings', '0')]),
        DiagnosticsSection('Recent events', [('', '    12.3 s  sync.remote.done 40210')]),
      ]);
      expect(
        text,
        '''
SkyLab Photos: Performance diagnostics

Memory
  Memory in use: 512 MB
  Memory warnings: 0

Recent events
      12.3 s  sync.remote.done 40210
'''
            .trimLeft(),
      );
    });
  });
}
