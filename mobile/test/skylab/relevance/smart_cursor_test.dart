import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/relevance/smart_cursor.dart';

String cursorOf(Object? payload) => base64Url.encode(utf8.encode(jsonEncode(payload))).replaceAll('=', '');

void main() {
  group('the distance in a smart-search cursor of Immich v4.0.1', () {
    test('is read from the cursor as the server writes it', () {
      // `Buffer.from(JSON.stringify({ distance })).toString('base64url')`: no padding.
      expect(smartCursorDistance('eyJkaXN0YW5jZSI6MC43MzQyMTV9'), 0.734215);
      expect(smartCursorDistance(cursorOf({'distance': 0.5})), 0.5);
      expect(smartCursorDistance(cursorOf({'distance': 0})), 0);
      expect(smartCursorDistance(cursorOf({'distance': 1})), 1);
      expect(smartCursorDistance(cursorOf({'distance': 1.9999})), 1.9999);
    });

    test('is read whatever the length of the cursor leaves to pad', () {
      for (final distance in [0.7, 0.71, 0.712, 0.7123, 0.71234, 0.712345, 0.7123456]) {
        expect(smartCursorDistance(cursorOf({'distance': distance})), distance);
      }
    });

    test('is not made up when there is no cursor', () {
      expect(smartCursorDistance(null), isNull);
      expect(smartCursorDistance(''), isNull);
    });

    test('is not read from a cursor of another form', () {
      expect(smartCursorDistance('not base64 at all !!'), isNull);
      expect(smartCursorDistance(base64Url.encode(utf8.encode('not json'))), isNull);
      expect(smartCursorDistance(cursorOf([0.5])), isNull);
      expect(smartCursorDistance(cursorOf('0.5')), isNull);
      expect(smartCursorDistance(cursorOf({'distance': '0.5'})), isNull);
      expect(smartCursorDistance(cursorOf({'distance': null})), isNull);
      expect(smartCursorDistance(cursorOf({'score': 0.5})), isNull);
      // A later server may put more into its cursor. What that means is not known here.
      expect(smartCursorDistance(cursorOf({'distance': 0.5, 'id': 'c0ffee'})), isNull);
      // The cursor of a metadata search.
      expect(
        smartCursorDistance(
          cursorOf({'field': 'fileCreatedAt', 'direction': 'desc', 'value': '2026-01-01T00:00:00.000Z', 'id': 'x'}),
        ),
        isNull,
      );
    });

    test('is not read when it cannot be a cosine distance', () {
      expect(smartCursorDistance(cursorOf({'distance': -0.01})), isNull);
      expect(smartCursorDistance(cursorOf({'distance': 2.01})), isNull);
      expect(smartCursorDistance(cursorOf({'distance': 1e300})), isNull);
    });

    test('is not read from something far too long to be a cursor', () {
      expect(smartCursorDistance(cursorOf({'distance': 0.5, 'padding': 'x' * 600})), isNull);
      expect(smartCursorDistance('A' * 600), isNull);
    });
  });
}
