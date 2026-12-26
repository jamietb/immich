// What the main isolate spent its time on, for the probes: the Dart VM's own sampling profiler,
// read from inside the test (debug builds on a simulator; the names are those of the source).

// ignore_for_file: depend_on_referenced_packages

import 'dart:developer' as developer;
import 'dart:isolate' as isolates;

import 'package:vm_service/vm_service.dart';
import 'package:vm_service/vm_service_io.dart';

class MainIsolateProfile {
  MainIsolateProfile._(this._service, this._isolateId, this._start);

  final VmService _service;
  final String _isolateId;
  final int _start;

  /// Null when the VM service is not there (a release build).
  static Future<MainIsolateProfile?> start() async {
    final info = await developer.Service.getInfo();
    final uri = info.serverWebSocketUri;
    final isolateId = developer.Service.getIsolateId(isolates.Isolate.current);
    if (uri == null || isolateId == null) {
      return null;
    }
    final service = await vmServiceConnectUri(uri.toString());
    final now = await service.getVMTimelineMicros();
    return MainIsolateProfile._(service, isolateId, now.timestamp!);
  }

  /// The functions the main isolate was in most, with everything they called ("in") and
  /// without ("self"), as a share of the samples taken since [start].
  Future<List<String>> top({int count = 45}) async {
    final now = (await _service.getVMTimelineMicros()).timestamp!;
    final samples = await _service.getCpuSamples(_isolateId, _start, now - _start);
    await _service.dispose();
    final total = samples.sampleCount ?? 0;
    if (total == 0) {
      return ['no samples'];
    }
    String name(ProfileFunction function) {
      final what = function.function;
      final owner = what is FuncRef ? what.owner : null;
      final ownerName = owner is ClassRef ? '${owner.name}.' : '';
      final label = what is FuncRef ? what.name : (what is NativeFunction ? what.name : '$what');
      final url = (function.resolvedUrl ?? '').split('/').last;
      return '$ownerName$label ($url)';
    }

    String share(int? ticks) => '${((ticks ?? 0) * 100 / total).toStringAsFixed(1)}%';
    final functions = [...?samples.functions];
    final inclusive = [...functions]..sort((a, b) => (b.inclusiveTicks ?? 0).compareTo(a.inclusiveTicks ?? 0));
    final exclusive = [...functions]..sort((a, b) => (b.exclusiveTicks ?? 0).compareTo(a.exclusiveTicks ?? 0));
    return [
      'samples=$total period=${samples.samplePeriod}us seconds=${((now - _start) / 1e6).toStringAsFixed(1)}',
      for (final function in inclusive.take(count)) 'in ${share(function.inclusiveTicks)} ${name(function)}',
      for (final function in exclusive.take(count ~/ 2)) 'self ${share(function.exclusiveTicks)} ${name(function)}',
    ];
  }
}
