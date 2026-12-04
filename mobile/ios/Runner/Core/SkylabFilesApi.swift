import Flutter
import UIKit
import UniformTypeIdentifiers

/// SkyLab Photos (SL-003): lets the user pick one text file, for importing smart
/// collection definitions. The app has no file-picker plugin, so this is the
/// whole of it.
///
/// Channel `skylab/files`, method `pickTextFile` with `{"maxBytes": Int}`.
/// Answers the file's text, or nil when the user cancelled. Errors: `too_large`,
/// `unreadable`, `busy`, `unavailable`.
final class SkylabFilesApi: NSObject, UIDocumentPickerDelegate {
  private static let channelName = "skylab/files"
  // Keeps the handler alive for the life of the engine.
  private static var shared: SkylabFilesApi?

  private var pending: FlutterResult?
  private var maxBytes = 1_048_576

  static func register(messenger: FlutterBinaryMessenger) {
    let api = SkylabFilesApi()
    shared = api
    let channel = FlutterMethodChannel(name: channelName, binaryMessenger: messenger)
    channel.setMethodCallHandler { call, result in api.handle(call, result: result) }
  }

  private func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    guard call.method == "pickTextFile" else {
      return result(FlutterMethodNotImplemented)
    }
    guard pending == nil else {
      return result(FlutterError(code: "busy", message: "A file is already being chosen", details: nil))
    }
    if let arguments = call.arguments as? [String: Any], let limit = arguments["maxBytes"] as? Int, limit > 0 {
      maxBytes = limit
    }
    guard let presenter = Self.topViewController() else {
      return result(FlutterError(code: "unavailable", message: "No screen to show the file picker on", details: nil))
    }

    pending = result
    // A copy is handed over, so no security-scoped access to the original is needed.
    let picker = UIDocumentPickerViewController(forOpeningContentTypes: [.json, .plainText], asCopy: true)
    picker.delegate = self
    picker.allowsMultipleSelection = false
    presenter.present(picker, animated: true)
  }

  func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
    guard let url = urls.first else {
      return finish(nil)
    }
    defer { try? FileManager.default.removeItem(at: url) }
    do {
      let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
      guard size <= maxBytes else {
        return finish(FlutterError(code: "too_large", message: "The file is larger than \(maxBytes) bytes", details: nil))
      }
      let data = try Data(contentsOf: url)
      guard data.count <= maxBytes else {
        return finish(FlutterError(code: "too_large", message: "The file is larger than \(maxBytes) bytes", details: nil))
      }
      guard let text = String(data: data, encoding: .utf8) else {
        return finish(FlutterError(code: "unreadable", message: "The file is not UTF-8 text", details: nil))
      }
      finish(text)
    } catch {
      finish(FlutterError(code: "unreadable", message: error.localizedDescription, details: nil))
    }
  }

  func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
    finish(nil)
  }

  private func finish(_ value: Any?) {
    pending?(value)
    pending = nil
  }

  private static func topViewController() -> UIViewController? {
    var controller = UIApplication.shared.connectedScenes
      .compactMap { $0 as? UIWindowScene }
      .flatMap { $0.windows }
      .first { $0.isKeyWindow }?
      .rootViewController
    while let presented = controller?.presentedViewController {
      controller = presented
    }
    return controller
  }
}
