// SL-005 – the relevance setting new searches start with, as it is kept on the device.

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/relevance/relevance_default.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:path/path.dart' as p;

const olivia = 'https://photos.skylab.test|user-olivia';
const alex = 'https://photos.skylab.test|user-alex';
const strict = RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 250);

void main() {
  late Directory directory;
  late FileRelevanceDefaultStore store;
  File file() => File(p.join(directory.path, 'skylab', FileRelevanceDefaultStore.fileName));

  setUp(() {
    directory = Directory.systemTemp.createTempSync('skylab-relevance-default-');
    store = FileRelevanceDefaultStore(() async => directory);
  });

  tearDown(() => directory.deleteSync(recursive: true));

  test('nothing was ever chosen: there is no default, and no file is made by asking', () async {
    expect(await store.read(olivia), isNull);
    expect(file().existsSync(), isFalse);
  });

  test('a default is kept per server and account, in a versioned file of its own', () async {
    await store.write(olivia, strict);
    await store.write(alex, const RelevanceSettings(preset: RelevancePreset.unrestricted));

    expect(await store.read(olivia), strict);
    expect(await store.read(alex), const RelevanceSettings(preset: RelevancePreset.unrestricted));
    expect(await FileRelevanceDefaultStore(() async => directory).read(olivia), strict, reason: 'after a restart');
    expect(jsonDecode(file().readAsStringSync()), {
      'version': 1,
      'accounts': {
        olivia: {
          'relevance': {'preset': 'strict', 'candidates': 250},
        },
        alex: {
          'relevance': {'preset': 'unrestricted'},
        },
      },
    });
    expect(file().path, endsWith('skylab/search_preferences.json'));
  });

  test('a setting this version does not know means no default, not another one', () async {
    file().parent.createSync(recursive: true);
    file().writeAsStringSync(
      jsonEncode({
        'version': 1,
        'accounts': {
          olivia: {
            'relevance': {'preset': 'telepathic'},
          },
          alex: {
            'relevance': {'preset': 'strict', 'candidates': 123},
          },
        },
      }),
    );

    expect(await store.read(olivia), isNull);
    expect(await store.read(alex), isNull, reason: 'a limit that cannot be chosen');
  });

  test('a file of a newer version is read as nothing and left exactly as it is', () async {
    file().parent.createSync(recursive: true);
    final newer = jsonEncode({
      'version': 2,
      'accounts': {
        olivia: {'relevance': 'something else entirely'},
      },
    });
    file().writeAsStringSync(newer);

    expect(await store.read(olivia), isNull);
    await store.write(olivia, strict);
    expect(file().readAsStringSync(), newer);
  });

  test('a damaged file means no default, and the next choice starts a good one', () async {
    file().parent.createSync(recursive: true);
    file().writeAsStringSync('{"version": 1, "accounts": ');

    expect(await store.read(olivia), isNull);
    await store.write(olivia, strict);
    expect(await store.read(olivia), strict);
  });

  test('writes do not interleave', () async {
    await Future.wait([
      for (final preset in RelevancePreset.values)
        store.write('account-${preset.name}', RelevanceSettings(preset: preset)),
    ]);

    for (final preset in RelevancePreset.values) {
      expect(await store.read('account-${preset.name}'), RelevanceSettings(preset: preset));
    }
  });
}
