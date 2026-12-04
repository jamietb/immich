import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/skylab/collections/skylab_files.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const channel = MethodChannel('skylab/files');
  final calls = <MethodCall>[];
  late ProviderContainer container;

  void answer(Future<Object?> Function(MethodCall call) handler) =>
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger.setMockMethodCallHandler(channel, (call) {
        calls.add(call);
        return handler(call);
      });

  setUp(() {
    calls.clear();
    container = ProviderContainer();
  });

  tearDown(() {
    container.dispose();
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger.setMockMethodCallHandler(channel, null);
  });

  group('picking a text file', () {
    test('asks the native side for a file of at most 1 MB and returns its text', () async {
      answer((_) async => '{"format": "skylab-smart-collections"}');

      final text = await container.read(skylabPickTextFileProvider)();

      expect(text, '{"format": "skylab-smart-collections"}');
      expect(calls.single.method, 'pickTextFile');
      expect(calls.single.arguments, {'maxBytes': 1048576});
    });

    test('returns nothing when the user cancels', () async {
      answer((_) async => null);

      expect(await container.read(skylabPickTextFileProvider)(), isNull);
    });

    for (final code in [skylabPickTooLarge, skylabPickUnreadable]) {
      test('passes on the native error "$code"', () async {
        answer((_) async => throw PlatformException(code: code));

        await expectLater(
          container.read(skylabPickTextFileProvider)(),
          throwsA(isA<PlatformException>().having((error) => error.code, 'code', code)),
        );
      });
    }

    test('the error codes are the ones the native side uses', () {
      expect(skylabPickTooLarge, 'too_large');
      expect(skylabPickUnreadable, 'unreadable');
      expect(skylabPickBusy, 'busy');
      expect(skylabPickTextFileMaxBytes, 1048576);
    });
  });
}
