// SL-003 – handing a text file to the user and reading one the user picks.
//
// Both go through iOS itself: the share sheet for a file the app made, the
// document picker for a file the user chooses. The app sends nothing anywhere
// on its own. Each side is a provider so screens can be tested without iOS.

import 'dart:async';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:logging/logging.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';

final _log = Logger('SkylabFiles');

const _channel = MethodChannel('skylab/files');

/// The largest text file the picker reads, in bytes.
const skylabPickTextFileMaxBytes = 1048576;

/// Error codes of the `pickTextFile` call.
const skylabPickTooLarge = 'too_large';
const skylabPickUnreadable = 'unreadable';

/// The picker is already open: the call that opened it will get the answer.
const skylabPickBusy = 'busy';

/// Lets the user pick a text file and returns its contents, or null when the
/// user cancelled.
///
/// The native side shows the document picker and reads the chosen file as
/// UTF-8. It answers with a [PlatformException] whose code is
/// [skylabPickTooLarge] when the file exceeds `maxBytes`,
/// [skylabPickUnreadable] when it cannot be read as text, or [skylabPickBusy]
/// when a picker is already open.
final skylabPickTextFileProvider = Provider<Future<String?> Function()>(
  (ref) =>
      () => _channel.invokeMethod<String>('pickTextFile', {'maxBytes': skylabPickTextFileMaxBytes}),
);

/// Offers [text] to the user as a file called [fileName], from [origin] (the
/// control that was tapped; iPad anchors the share sheet to it).
typedef SkylabShareTextFile = Future<void> Function({required String fileName, required String text, Rect? origin});

/// Opens the iOS share sheet for a text file. The user decides where it goes.
final skylabShareTextFileProvider = Provider<SkylabShareTextFile>((ref) => shareTextFile);

Future<void> _shareWithSystem(String path, Rect? origin) async {
  await Share.shareXFiles([XFile(path, mimeType: 'application/json')], sharePositionOrigin: origin);
}

/// Writes [text] to a temporary file called [fileName], hands it to [share]
/// and deletes it again, whatever the outcome.
Future<void> shareTextFile({
  required String fileName,
  required String text,
  Rect? origin,
  Future<Directory> Function() directory = getTemporaryDirectory,
  Future<void> Function(String path, Rect? origin) share = _shareWithSystem,
}) async {
  // A folder of its own, so a file left over from an earlier export is never shared by mistake.
  final folder = await (await directory()).createTemp('skylab-export-');
  final file = File(p.join(folder.path, p.basename(fileName)));
  try {
    await file.writeAsString(text, flush: true);
    await share(file.path, origin);
  } finally {
    try {
      await folder.delete(recursive: true);
    } catch (error, stack) {
      _log.warning('Could not delete a temporary export file', error, stack);
    }
  }
}

String _twoDigits(int value) => value.toString().padLeft(2, '0');

/// `SkyLab-smart-collections-<yyyy-MM-dd>.json`, with the device's calendar day.
String smartCollectionsExportFileName(DateTime now) =>
    'SkyLab-smart-collections-${now.year.toString().padLeft(4, '0')}-${_twoDigits(now.month)}-${_twoDigits(now.day)}.json';
