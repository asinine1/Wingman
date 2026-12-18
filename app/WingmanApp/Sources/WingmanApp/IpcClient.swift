import Darwin
import Foundation

struct JsonBox: @unchecked Sendable {
    let dict: [String: Any]
}

/// Thread-safe POSIX Unix Domain Socket NDJSON client for `wingmand`.
final class UdsIpcClient: @unchecked Sendable {
    private let socketPath: String
    private let ioQueue = DispatchQueue(label: "com.wingman.ipc.io")
    private var fd: Int32 = -1
    private var readSource: DispatchSourceRead?
    private var buffer = Data()
    private var nextId = 0
    private var pending: [String: CheckedContinuation<[String: Any], Error>] = [:]
    private let lock = NSLock()

    var onNotification: (@Sendable (String, JsonBox) -> Void)?
    var onConnectionChanged: (@Sendable (Bool) -> Void)?

    init(socketPath: String = UdsIpcClient.defaultSocketPath()) {
        self.socketPath = socketPath
    }

    static func defaultSocketPath() -> String {
        if let home = ProcessInfo.processInfo.environment["WINGMAN_HOME"], !home.isEmpty {
            return URL(fileURLWithPath: home).appendingPathComponent("run/wingman.sock").path
        }
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        return appSupport.appendingPathComponent("Wingman/run/wingman.sock").path
    }

    func connect() throws {
        lock.lock()
        let alreadyOpen = fd >= 0
        lock.unlock()
        if alreadyOpen { return }

        let sock = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard sock >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = Array(socketPath.utf8CString)
        let maxLen = MemoryLayout.size(ofValue: addr.sun_path)
        guard pathBytes.count <= maxLen else {
            Darwin.close(sock)
            throw NSError(domain: "WingmanIPC", code: 1, userInfo: [NSLocalizedDescriptionKey: "Socket path too long"])
        }
        withUnsafeMutableBytes(of: &addr.sun_path) { rawPtr in
            rawPtr.copyBytes(from: pathBytes.map { UInt8(bitPattern: $0) })
        }

        let res = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                Darwin.connect(sock, sockPtr, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard res == 0 else {
            let err = errno
            Darwin.close(sock)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err))
        }

        let flags = fcntl(sock, F_GETFL, 0)
        _ = fcntl(sock, F_SETFL, flags | O_NONBLOCK)

        lock.lock()
        self.fd = sock
        lock.unlock()

        let source = DispatchSource.makeReadSource(fileDescriptor: sock, queue: ioQueue)
        source.setEventHandler { [weak self] in
            self?.handleReadable()
        }
        source.setCancelHandler { [weak self] in
            self?.cleanupSocket()
        }
        self.readSource = source
        source.resume()
        onConnectionChanged?(true)
    }

    func disconnect() {
        ioQueue.async { [weak self] in
            self?.readSource?.cancel()
            self?.readSource = nil
        }
    }

    func call(method: String, params: [String: Any] = [:]) async throws -> [String: Any] {
        try connect()
        let reqId: String = lock.withLock {
            nextId += 1
            return "swift-\(nextId)"
        }
        let payload: [String: Any] = ["jsonrpc": "2.0", "id": reqId, "method": method, "params": params]
        let data = try JSONSerialization.data(withJSONObject: payload)
        var mutableLine = data
        mutableLine.append(0x0A)
        let line = mutableLine

        return try await withCheckedThrowingContinuation { continuation in
            lock.lock()
            pending[reqId] = continuation
            let currentFd = fd
            lock.unlock()

            guard currentFd >= 0 else {
                lock.lock()
                let cont = pending.removeValue(forKey: reqId)
                lock.unlock()
                cont?.resume(throwing: NSError(domain: "WingmanIPC", code: 2, userInfo: [NSLocalizedDescriptionKey: "Not connected"]))
                return
            }

            ioQueue.async { [weak self] in
                let written = line.withUnsafeBytes { rawBuf -> Int in
                    guard let base = rawBuf.baseAddress else { return -1 }
                    return Darwin.write(currentFd, base, line.count)
                }
                if written < 0 {
                    self?.failPending(reqId: reqId, error: NSError(domain: NSPOSIXErrorDomain, code: Int(errno)))
                }
            }
        }
    }

    private func handleReadable() {
        let currentFd = lock.withLock { fd }
        guard currentFd >= 0 else { return }

        var chunk = [UInt8](repeating: 0, count: 8192)
        while true {
            let n = Darwin.read(currentFd, &chunk, chunk.count)
            if n > 0 {
                buffer.append(chunk, count: n)
            } else if n == 0 {
                readSource?.cancel()
                return
            } else {
                if errno == EAGAIN || errno == EWOULDBLOCK { break }
                readSource?.cancel()
                return
            }
        }

        while let nl = buffer.firstIndex(of: 0x0A) {
            let lineData = buffer.subdata(in: buffer.startIndex..<nl)
            buffer.removeSubrange(buffer.startIndex...nl)
            guard !lineData.isEmpty else { continue }
            processLine(lineData)
        }
    }

    private func processLine(_ data: Data) {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        if let reqId = obj["id"] as? String, !reqId.isEmpty {
            let cont = lock.withLock { pending.removeValue(forKey: reqId) }
            if let err = obj["error"] as? [String: Any] {
                let msg = (err["message"] as? String) ?? "RPC error"
                cont?.resume(throwing: NSError(domain: "WingmanIPC", code: 3, userInfo: [NSLocalizedDescriptionKey: msg]))
            } else {
                cont?.resume(returning: (obj["result"] as? [String: Any]) ?? [:])
            }
            return
        }

        if let method = obj["method"] as? String {
            let params = (obj["params"] as? [String: Any]) ?? [:]
            onNotification?(method, JsonBox(dict: params))
        }
    }

    private func failPending(reqId: String, error: Error) {
        let cont = lock.withLock { pending.removeValue(forKey: reqId) }
        cont?.resume(throwing: error)
    }

    private func cleanupSocket() {
        lock.lock()
        if fd >= 0 {
            Darwin.close(fd)
            fd = -1
        }
        let orphaned = pending
        pending.removeAll()
        lock.unlock()

        let err = NSError(domain: "WingmanIPC", code: 4, userInfo: [NSLocalizedDescriptionKey: "Disconnected from wingmand"])
        for (_, cont) in orphaned {
            cont.resume(throwing: err)
        }
        onConnectionChanged?(false)
    }
}

/// Optionally launches `uv run wingman daemon` if the local socket is not yet running.
final class DaemonLauncher: @unchecked Sendable {
    private var process: Process?

    func launchIfNeeded(repoPath: String?) {
        let sock = UdsIpcClient.defaultSocketPath()
        if FileManager.default.fileExists(atPath: sock) { return }
        guard let repo = repoPath, FileManager.default.fileExists(atPath: repo) else { return }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = ["uv", "run", "wingman", "daemon"]
        proc.currentDirectoryURL = URL(fileURLWithPath: repo)
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        try? proc.run()
        self.process = proc
    }

    func stopManagedDaemon() {
        process?.terminate()
        process = nil
    }
}
