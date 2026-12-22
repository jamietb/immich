import 'dart:io';

/// The Immich server versions the end-to-end tests may run against: the baseline and the newer
/// versions named in `skylab/upstream/baseline.env` (`SKYLAB_SERVER_BASELINE`,
/// `SKYLAB_SERVER_ALSO_TESTED`). A server of any other version fails the tests at once: what
/// they pin is behaviour that was looked at for exactly these versions.
Set<String> testedServerVersions() {
  final file = [
    File('../skylab/upstream/baseline.env'),
    File('skylab/upstream/baseline.env'),
  ].firstWhere((file) => file.existsSync(), orElse: () => throw StateError('skylab/upstream/baseline.env not found'));

  final versions = <String>{};
  for (final line in file.readAsLinesSync()) {
    final match = RegExp(r'^(SKYLAB_SERVER_BASELINE|SKYLAB_SERVER_ALSO_TESTED)="?([^"]*)"?\s*$').firstMatch(line);
    if (match != null) {
      versions.addAll(match.group(2)!.split(RegExp(r'\s+')).where((version) => version.isNotEmpty));
    }
  }
  if (versions.isEmpty) {
    throw StateError('${file.path} names no server version');
  }
  return versions;
}
