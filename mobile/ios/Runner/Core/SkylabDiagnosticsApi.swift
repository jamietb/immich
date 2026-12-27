import Flutter
import UIKit

/// SkyLab Photos (SL-006): what only the system knows, for the diagnostics page and for the
/// app's own memory and network budgets.
///
/// Channel `skylab/diagnostics`:
///
/// - `device`: model identifier ("iPad8,12"), system version, memory installed, processors.
/// - `memory`: what the process uses (the footprint iOS judges it by), the most it has used,
///   how much more iOS would let it take, and the memory warnings received.
/// - `storage`: free and total space of the device.
/// - `images`: the thumbnail scheduler's counts and the size of the disk cache.
/// - `configureImages` with `{"enabled": Bool, "concurrency": Int?, "diskCacheMb": Int?}`.
/// - `launch`: milliseconds from the start of the process to this call.
///
/// Nothing here reads or returns a server address, an account or anything of a library.
final class SkylabDiagnosticsApi: NSObject {
  private static let channelName = "skylab/diagnostics"
  private static var shared: SkylabDiagnosticsApi?

  private var warnings = 0
  private var lastWarning: Date?
  private var channel: FlutterMethodChannel?

  static func register(messenger: FlutterBinaryMessenger) {
    let api = SkylabDiagnosticsApi()
    shared = api
    let channel = FlutterMethodChannel(name: channelName, binaryMessenger: messenger)
    api.channel = channel
    channel.setMethodCallHandler { call, result in api.handle(call, result: result) }
    NotificationCenter.default.addObserver(
      api,
      selector: #selector(memoryWarning),
      name: UIApplication.didReceiveMemoryWarningNotification,
      object: nil
    )
  }

  @objc private func memoryWarning() {
    warnings += 1
    lastWarning = Date()
    channel?.invokeMethod("memoryWarning", arguments: Self.memory(warnings: warnings, lastWarning: lastWarning))
  }

  private func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    switch call.method {
    case "device":
      result(Self.device())
    case "memory":
      result(Self.memory(warnings: warnings, lastWarning: lastWarning))
    case "storage":
      result(Self.storage())
    case "images":
      DispatchQueue.global(qos: .utility).async {
        var answer = SkylabImageScheduler.shared.snapshot()
        if let cache = URLSessionManager.shared.session.configuration.urlCache {
          answer["diskUsageMb"] = cache.currentDiskUsage / 1_048_576
          answer["diskCapacityMb"] = cache.diskCapacity / 1_048_576
        }
        DispatchQueue.main.async { result(answer) }
      }
    case "configureImages":
      let arguments = call.arguments as? [String: Any] ?? [:]
      SkylabImageScheduler.shared.configure(
        enabled: arguments["enabled"] as? Bool ?? true,
        concurrency: arguments["concurrency"] as? Int
      )
      if let megabytes = arguments["diskCacheMb"] as? Int, megabytes >= 64,
        let cache = URLSessionManager.shared.session.configuration.urlCache
      {
        cache.diskCapacity = megabytes * 1_048_576
      }
      result(nil)
    case "launch":
      result(Self.millisecondsSinceProcessStart())
    default:
      result(FlutterMethodNotImplemented)
    }
  }

  private static func device() -> [String: Any] {
    var system = utsname()
    uname(&system)
    let model = withUnsafePointer(to: &system.machine) {
      $0.withMemoryRebound(to: CChar.self, capacity: Int(_SYS_NAMELEN)) { String(cString: $0) }
    }
    let process = ProcessInfo.processInfo
    return [
      // On a simulator the model is that of the Mac; the simulated device is in the environment.
      "model": process.environment["SIMULATOR_MODEL_IDENTIFIER"].map { "\($0) (simulator)" } ?? model,
      "system": "\(UIDevice.current.systemName) \(UIDevice.current.systemVersion)",
      "memoryMb": Int(process.physicalMemory / 1_048_576),
      "processors": process.activeProcessorCount,
      "lowPower": process.isLowPowerModeEnabled,
      "thermal": process.thermalState.rawValue,
    ]
  }

  private static func memory(warnings: Int, lastWarning: Date?) -> [String: Any] {
    var answer: [String: Any] = ["warnings": warnings]
    if let lastWarning {
      answer["lastWarningSecondsAgo"] = Int(Date().timeIntervalSince(lastWarning))
    }
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &info) {
      $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    if status == KERN_SUCCESS {
      answer["footprintMb"] = Int(info.phys_footprint / 1_048_576)
      answer["peakMb"] = Int(info.ledger_phys_footprint_peak / 1_048_576)
    }
    // How much more the process may take before iOS ends it. 0 where the system does not say.
    answer["availableMb"] = Int(os_proc_available_memory() / 1_048_576)
    return answer
  }

  private static func storage() -> [String: Any] {
    let home = URL(fileURLWithPath: NSHomeDirectory())
    let values = try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeTotalCapacityKey])
    return [
      "freeMb": Int((values?.volumeAvailableCapacityForImportantUsage ?? 0) / 1_048_576),
      "totalMb": (values?.volumeTotalCapacity ?? 0) / 1_048_576,
    ]
  }

  private static func millisecondsSinceProcessStart() -> Int {
    var info = kinfo_proc()
    var size = MemoryLayout<kinfo_proc>.stride
    var name: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()]
    guard sysctl(&name, u_int(name.count), &info, &size, nil, 0) == 0 else {
      return -1
    }
    let started = info.kp_proc.p_starttime
    let startSeconds = Double(started.tv_sec) + Double(started.tv_usec) / 1_000_000
    return Int((Date().timeIntervalSince1970 - startSeconds) * 1000)
  }
}
