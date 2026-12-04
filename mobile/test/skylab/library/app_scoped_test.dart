// SL-002: the wrapper around the timelines that follow the app's choice of libraries.

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/skylab/library/widgets/app_scoped.dart';

final _ref = Provider<Ref>((ref) => ref);

void main() {
  Widget app(ProviderContainer container, Widget child) => UncontrolledProviderScope(
    container: container,
    child: Directionality(textDirection: TextDirection.ltr, child: child),
  );

  testWidgets('the timeline is replaced as a whole when the libraries shown change', (tester) async {
    final identity = StateProvider<String>((ref) => 'all');
    final container = ProviderContainer(
      overrides: [skylabAppScopeIdentityProvider.overrideWith((ref) => ref.watch(identity))],
    );
    addTearDown(container.dispose);
    var created = 0;
    await tester.pumpWidget(app(container, AppScoped(child: _Counted(onCreate: () => created++))));
    expect(created, 1);

    await tester.pump();
    expect(created, 1, reason: 'an unchanged choice leaves the timeline alone');

    container.read(identity.notifier).state = 'custom|none|alex';
    await tester.pump();
    expect(created, 2, reason: 'no row of the old list is kept');
  });

  testWidgets('the timeline is taken down while the app signs out and is back afterwards', (tester) async {
    final container = ProviderContainer(overrides: [skylabAppScopeIdentityProvider.overrideWithValue('all')]);
    addTearDown(container.dispose);
    await tester.pumpWidget(app(container, const AppScoped(child: Text('timeline'))));
    expect(find.text('timeline'), findsOneWidget);

    // What the sign-out hook does first, before anything is deleted.
    final before = skylabBeforeSignOut(container.read(_ref));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 200));
    await before;
    expect(container.read(skylabSigningOutProvider), isTrue);
    expect(find.text('timeline'), findsNothing, reason: 'nothing is on screen to ask for deleted assets');

    // A sign-out that failed half-way ends the same way: the timeline returns.
    skylabAfterSignOut(container.read(_ref));
    await tester.pump();
    expect(find.text('timeline'), findsOneWidget);
  });

  test('beginning to sign out never waits long for a frame', () async {
    final container = ProviderContainer();
    addTearDown(container.dispose);
    final watch = Stopwatch()..start();

    await skylabBeforeSignOut(container.read(_ref));

    expect(container.read(skylabSigningOutProvider), isTrue);
    expect(
      watch.elapsed,
      lessThan(const Duration(seconds: 2)),
      reason: 'with the app in the background no frame comes',
    );
  });

  testWidgets('sign-out may begin while a widget is being built', (tester) async {
    // The splash screen signs out from its own start-up code when the stored session is unusable.
    final container = ProviderContainer(overrides: [skylabAppScopeIdentityProvider.overrideWithValue('all')]);
    addTearDown(container.dispose);
    Future<void>? begun;
    await tester.pumpWidget(
      app(
        container,
        AppScoped(
          child: Builder(
            builder: (context) {
              begun ??= skylabBeforeSignOut(container.read(_ref));
              return const Text('timeline');
            },
          ),
        ),
      ),
    );
    expect(tester.takeException(), isNull, reason: 'no provider was changed during the build');

    await tester.pump(const Duration(milliseconds: 200));
    await begun;
    expect(container.read(skylabSigningOutProvider), isTrue);
    expect(find.text('timeline'), findsNothing);
  });

  testWidgets('outside a signed-in session the child is shown as it is', (tester) async {
    final container = ProviderContainer(
      overrides: [skylabAppScopeIdentityProvider.overrideWith((ref) => throw StateError('no session'))],
    );
    addTearDown(container.dispose);
    await tester.pumpWidget(app(container, const AppScoped(child: Text('timeline'))));
    expect(find.text('timeline'), findsOneWidget);
  });
}

class _Counted extends StatefulWidget {
  final VoidCallback onCreate;

  const _Counted({required this.onCreate});

  @override
  State<_Counted> createState() => _CountedState();
}

class _CountedState extends State<_Counted> {
  @override
  void initState() {
    super.initState();
    widget.onCreate();
  }

  @override
  Widget build(BuildContext context) => const SizedBox.shrink();
}
