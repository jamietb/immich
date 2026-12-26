import Foundation

/// SkyLab Photos (SL-006): decides when a remote image is fetched.
///
/// Upstream starts a request the moment a tile is built. A jump to another year builds
/// several screens of tiles at once: on an iPad that is 100 to 250 requests in the same
/// instant, up to 64 of them on the wire together, in the order the tiles happened to be
/// built, next to the sync and every other API call. What the eye is on comes last as often
/// as first.
///
/// Here a thumbnail for the grid waits its turn:
///
/// - What is in the disk cache is answered from it, without a request, however many
///   requests are waiting.
/// - What has to be fetched goes out newest first (the newest tiles are the ones on screen
///   now), a few at a time. The number follows how fast the server answers.
/// - A request that is cancelled while it waits is never sent.
///
/// Everything else (the picture in the viewer, a preview, an original) starts at once, as
/// before: it must not wait behind a grid.
///
/// The scheduler also counts what it sees, for the diagnostics page: cache hits and misses,
/// how many requests are on the wire and how many wait.
final class SkylabImageScheduler: @unchecked Sendable {
  static let shared = SkylabImageScheduler()

  private struct Item {
    let id: Int64
    let request: URLRequest
    let cached: (Data, URLResponse) -> Void
    let fetch: (@escaping () -> Void) -> Void
  }

  private let lock = NSLock()
  private let workers = DispatchQueue(label: "skylab.images.cache", qos: .userInitiated, attributes: .concurrent)

  // Newest last in both lists.
  private var unprobed: [Item] = []
  private var unfetched: [Item] = []
  private var probing = 0
  private var fetching: [Int64: CFAbsoluteTime] = [:]

  private var limit = 8
  private var adaptive = true
  private var lowest = 4
  private var highest = 12
  private var enabled = true

  private var hits = 0
  private var misses = 0
  private var direct = 0
  private var withdrawn = 0
  private var peakFetching = 0
  private var peakWaiting = 0
  private var recentSeconds = 0.0
  private var recentCount = 0
  private var lastMillis = 0

  private static let probes = 4

  /// [cached] answers the request with what the cache holds. [fetch] sends it; it calls the
  /// closure it is given when the answer (or the failure) has arrived.
  func submit(
    id: Int64,
    request: URLRequest,
    thumbnail: Bool,
    cached: @escaping (Data, URLResponse) -> Void,
    fetch: @escaping (@escaping () -> Void) -> Void
  ) {
    lock.lock()
    guard enabled, thumbnail else {
      direct += 1
      lock.unlock()
      return fetch({})
    }
    unprobed.append(Item(id: id, request: request, cached: cached, fetch: fetch))
    peakWaiting = max(peakWaiting, unprobed.count + unfetched.count)
    let startWorker = probing < Self.probes
    if startWorker {
      probing += 1
    }
    lock.unlock()
    if startWorker {
      workers.async { self.probe() }
    }
  }

  /// True when the request was still waiting: nothing was started for it and nothing will be.
  func withdraw(id: Int64) -> Bool {
    lock.lock()
    defer { lock.unlock() }
    if let index = unprobed.lastIndex(where: { $0.id == id }) {
      unprobed.remove(at: index)
      withdrawn += 1
      return true
    }
    if let index = unfetched.lastIndex(where: { $0.id == id }) {
      unfetched.remove(at: index)
      withdrawn += 1
      return true
    }
    return false
  }

  /// `concurrency` nil: follow the server's answers between 4 and 12. A number: exactly that many.
  func configure(enabled: Bool, concurrency: Int?) {
    lock.lock()
    self.enabled = enabled
    if let concurrency, concurrency > 0 {
      adaptive = false
      limit = min(64, concurrency)
    } else {
      adaptive = true
      limit = min(max(limit, lowest), highest)
    }
    lock.unlock()
    pump()
  }

  func snapshot() -> [String: Any] {
    lock.lock()
    defer { lock.unlock() }
    return [
      "enabled": enabled,
      "limit": limit,
      "adaptive": adaptive,
      "hits": hits,
      "misses": misses,
      "direct": direct,
      "withdrawn": withdrawn,
      "inFlight": fetching.count,
      "waiting": unprobed.count + unfetched.count,
      "peakInFlight": peakFetching,
      "peakWaiting": peakWaiting,
      "lastFetchMs": lastMillis,
    ]
  }

  private func probe() {
    let cache = URLSessionManager.shared.session.configuration.urlCache
    while true {
      lock.lock()
      guard let item = unprobed.popLast() else {
        probing -= 1
        lock.unlock()
        return
      }
      lock.unlock()

      if let stored = cache?.cachedResponse(for: item.request) {
        lock.lock()
        hits += 1
        lock.unlock()
        item.cached(stored.data, stored.response)
        continue
      }

      lock.lock()
      misses += 1
      unfetched.append(item)
      lock.unlock()
      pump()
    }
  }

  private func pump() {
    while true {
      lock.lock()
      guard fetching.count < limit, let item = unfetched.popLast() else {
        lock.unlock()
        return
      }
      fetching[item.id] = CFAbsoluteTimeGetCurrent()
      peakFetching = max(peakFetching, fetching.count)
      lock.unlock()
      item.fetch { [weak self] in self?.finished(id: item.id) }
    }
  }

  private func finished(id: Int64) {
    lock.lock()
    if let started = fetching.removeValue(forKey: id) {
      let seconds = CFAbsoluteTimeGetCurrent() - started
      lastMillis = Int(seconds * 1000)
      recentSeconds += seconds
      recentCount += 1
      // A server that answers fast gets more at a time; one that is slow, fewer: more requests
      // at once make a slow server slower still.
      if adaptive, recentCount >= 16 {
        let average = recentSeconds / Double(recentCount)
        if average < 0.15 {
          limit = min(highest, limit + 1)
        } else if average > 0.6 {
          limit = max(lowest, limit - 1)
        }
        recentSeconds = 0
        recentCount = 0
      }
    }
    lock.unlock()
    pump()
  }
}
