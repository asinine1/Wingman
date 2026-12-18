import Carbon
import Foundation
import Observation

struct ShortcutSpec: Codable, Equatable, Sendable {
    var keyCode: UInt32
    var carbonModifiers: UInt32
    var displayLabel: String

    static let defaultCabin = ShortcutSpec(
        keyCode: UInt32(kVK_Space),
        carbonModifiers: UInt32(optionKey),
        displayLabel: "⌥Space"
    )

    static func from(eventModifiers flags: UInt, keyCode: UInt16, characters: String?) -> ShortcutSpec {
        var carbonMods: UInt32 = 0
        var parts: [String] = []
        // NSEvent.ModifierFlags raw bitmasks: control=1<<18, option=1<<19, shift=1<<17, command=1<<20
        if (flags & (1 << 18)) != 0 { carbonMods |= UInt32(controlKey); parts.append("⌃") }
        if (flags & (1 << 19)) != 0 { carbonMods |= UInt32(optionKey); parts.append("⌥") }
        if (flags & (1 << 17)) != 0 { carbonMods |= UInt32(shiftKey); parts.append("⇧") }
        if (flags & (1 << 20)) != 0 { carbonMods |= UInt32(cmdKey); parts.append("⌘") }

        let keyName = Self.keyName(for: keyCode, characters: characters)
        parts.append(keyName)
        return ShortcutSpec(keyCode: UInt32(keyCode), carbonModifiers: carbonMods, displayLabel: parts.joined())
    }

    private static func keyName(for keyCode: UInt16, characters: String?) -> String {
        switch Int(keyCode) {
        case kVK_Space: return "Space"
        case kVK_Return: return "↩"
        case kVK_Tab: return "⇥"
        case kVK_Escape: return "⎋"
        default:
            let ch = (characters ?? "").trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
            return ch.isEmpty ? "Key\(keyCode)" : ch
        }
    }
}

enum WingmanSurface: String, CaseIterable, Identifiable {
    case cabin = "Cabin"
    case hangar = "Hangar"
    case fleet = "Fleet"
    case flightDeck = "Flight Deck"
    case autopilot = "Autopilot"
    case blackBox = "Black Box"

    var id: String { rawValue }

    var symbol: String {
        switch self {
        case .cabin: return "waveform.circle.fill"
        case .hangar: return "wrench.and.screwdriver.fill"
        case .fleet: return "paperplane.fill"
        case .flightDeck: return "gauge.with.dots.needle.33percent"
        case .autopilot: return "clock.arrow.2.circlepath"
        case .blackBox: return "tray.full.fill"
        }
    }
}

struct ChatEntry: Identifiable, Sendable {
    let id = UUID()
    let role: String
    var text: String
    var thinking: String = ""
    var route: String = ""
    var toolNotes: [String] = []
}

struct PendingConfirmation: Identifiable, Sendable {
    let id: String
    let tool: String
    let preview: String
}

struct SkillItem: Identifiable, Sendable {
    var id: String { name }
    let name: String
    let description: String
    var enabled: Bool
    let activated: Bool
    let trustLevel: String
    let permissions: [String]
    let tools: [String]
    let sourceDir: String
}

struct McpServerItem: Identifiable, Sendable {
    var id: String { name }
    let name: String
    let transport: String
    let command: String
    let args: [String]
    let url: String
    let enabled: Bool
    let cachedTools: Int
}

struct FleetAdapterItem: Identifiable, Sendable {
    var id: String
    let available: Bool
    let supportsSteer: Bool
    let supportsCancel: Bool
}

struct AutopilotTaskItem: Identifiable, Sendable {
    var id: String { taskId }
    let taskId: String
    let agent: String
    let status: String
    let summary: String
    let instruction: String
}

struct BlackBoxTurnItem: Identifiable, Sendable {
    let id: Int
    let userText: String
    let assistantText: String
    let route: String
    let routeMs: Double
}

struct BlackBoxToolItem: Identifiable, Sendable {
    let id: Int
    let toolName: String
    let tier: String
    let ok: Bool
    let durationMs: Double
    let summary: String
}

@MainActor
@Observable
final class WingmanStore {
    var connected = false
    var residency = "DORMANT"
    var epoch = 0
    var contextTokens = 0
    var maxContextTokens = 32768
    var activeMemoryMb = 0.0
    var modelLoaded = false
    var routerLoaded = false
    var isStreaming = false
    var voiceActive = false
    var voicePartial = ""
    var activeAction = ""
    var statusError = ""
    var pillVisible = true
    var cabinShortcut: ShortcutSpec = WingmanStore.loadSavedShortcut()
    var onShortcutChanged: (@MainActor (ShortcutSpec) -> Void)?

    var selectedSurface: WingmanSurface = .cabin
    var inputText = ""
    var streamingReply = ""
    var streamingThinking = ""
    var timeline: [ChatEntry] = []
    var pendingConfirmation: PendingConfirmation?

    var skills: [SkillItem] = []
    var userSkillsDir = ""
    var builtinSkillsDir = ""
    var adapters: [FleetAdapterItem] = []
    var accounts: [String: [String]] = [:]
    var composioConnected = false
    var mcpServers: [McpServerItem] = []
    var tasks: [AutopilotTaskItem] = []
    var blackBoxTurns: [BlackBoxTurnItem] = []
    var blackBoxTools: [BlackBoxToolItem] = []
    var memoryItems: [String] = []
    var skillPermissions: [String: String] = [:]
    var modelPath = "LiquidAI/LFM3-1.7B"
    var routerModel = "convaiinnovations/laya"
    var idleUnloadSeconds = 600
    var selectedReportText = ""

    private let client: UdsIpcClient
    private let launcher = DaemonLauncher()

    init(client: UdsIpcClient = UdsIpcClient()) {
        self.client = client
        self.client.onConnectionChanged = { [weak self] isConnected in
            Task { @MainActor in
                self?.connected = isConnected
                if isConnected {
                    await self?.refreshAll()
                }
            }
        }
        self.client.onNotification = { [weak self] method, box in
            Task { @MainActor in
                self?.handlePushEvent(method: method, params: box.dict)
            }
        }
    }

    func connectOrLaunch(repoPath: String? = nil) {
        launcher.launchIfNeeded(repoPath: repoPath)
        Task {
            for _ in 0..<12 {
                do {
                    try client.connect()
                    statusError = ""
                    await refreshAll()
                    return
                } catch {
                    try? await Task.sleep(for: .milliseconds(350))
                }
            }
            statusError = "Waiting for wingmand at \(UdsIpcClient.defaultSocketPath())"
        }
    }

    func refreshAll() async {
        do {
            let snap = try await client.call(method: "session.status")
            applySnapshot(snap)
            await refreshHangar()
            await refreshFleet()
            await refreshAutopilot()
            await refreshFlightDeck()
            await refreshBlackBox()
        } catch {
            statusError = error.localizedDescription
        }
    }

    func sendInput() {
        let trimmed = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        inputText = ""
        timeline.append(ChatEntry(role: "user", text: trimmed))
        streamingReply = ""
        streamingThinking = ""
        isStreaming = true
        activeAction = "Thinking…"

        Task {
            do {
                let res = try await client.call(method: "cabin.send_text", params: ["text": trimmed])
                applySnapshot(res)
            } catch {
                isStreaming = false
                activeAction = ""
                statusError = error.localizedDescription
            }
        }
    }

    func stopImmediately() {
        isStreaming = false
        activeAction = "Stopped"
        Task {
            _ = try? await client.call(method: "cabin.stop")
            await refreshAll()
        }
    }

    func wakeSession() {
        Task {
            do {
                let res = try await client.call(method: "session.wake")
                applySnapshot(res)
            } catch {
                statusError = error.localizedDescription
            }
        }
    }

    func sleepSession() {
        Task {
            do {
                let res = try await client.call(method: "session.dormant")
                applySnapshot(res)
            } catch {
                statusError = error.localizedDescription
            }
        }
    }

    func resolveConfirmation(approved: Bool) {
        guard let conf = pendingConfirmation else { return }
        pendingConfirmation = nil
        Task {
            _ = try? await client.call(
                method: "action.confirm",
                params: ["confirmation_id": conf.id, "approved": approved]
            )
        }
    }

    func setCabinShortcut(_ spec: ShortcutSpec) {
        cabinShortcut = spec
        if let data = try? JSONEncoder().encode(spec) {
            UserDefaults.standard.set(data, forKey: "wingman.cabinShortcut")
        }
        onShortcutChanged?(spec)
    }

    static func loadSavedShortcut() -> ShortcutSpec {
        guard let data = UserDefaults.standard.data(forKey: "wingman.cabinShortcut"),
              let spec = try? JSONDecoder().decode(ShortcutSpec.self, from: data) else {
            return .defaultCabin
        }
        return spec
    }

    func toggleVoice() {
        let targetMethod = voiceActive ? "cabin.voice_stop" : "cabin.voice_start"
        Task {
            do {
                let res = try await client.call(method: targetMethod)
                applySnapshot(res)
                if !voiceActive { voicePartial = "" }
            } catch {
                statusError = error.localizedDescription
            }
        }
    }

    func toggleSkill(name: String, enabled: Bool) {
        Task {
            _ = try? await client.call(method: "hangar.toggle", params: ["name": name, "enabled": enabled])
            await refreshHangar()
        }
    }

    func installSkillFromPath(_ path: String) {
        Task {
            do {
                _ = try await client.call(method: "hangar.install", params: ["source_path": path])
                await refreshHangar()
            } catch {
                statusError = error.localizedDescription
            }
        }
    }

    func createSkill(name: String, description: String) {
        Task {
            do {
                _ = try await client.call(method: "hangar.install", params: ["name": name, "description": description])
                await refreshHangar()
            } catch {
                statusError = error.localizedDescription
            }
        }
    }

    func addMcpServer(name: String, transport: String, command: String, argsText: String, url: String) {
        let args = argsText.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        Task {
            do {
                let res = try await client.call(
                    method: "fleet.add_mcp",
                    params: [
                        "name": name,
                        "transport": transport,
                        "command": command,
                        "args": args,
                        "url": url,
                        "connect_now": true,
                    ]
                )
                if let w = res["warning"] as? String, !w.isEmpty {
                    statusError = "Saved \(name), connect warning: \(w)"
                } else {
                    statusError = ""
                }
                await refreshFleet()
                await refreshHangar()
            } catch {
                statusError = error.localizedDescription
            }
        }
    }

    func removeMcpServer(name: String) {
        Task {
            _ = try? await client.call(method: "fleet.remove_mcp", params: ["name": name])
            await refreshFleet()
            await refreshHangar()
        }
    }

    func connectMcpServer(name: String) {
        Task {
            do {
                _ = try await client.call(method: "fleet.connect_mcp", params: ["name": name])
                statusError = ""
                await refreshFleet()
                await refreshHangar()
            } catch {
                statusError = error.localizedDescription
            }
        }
    }

    func connectComposio(apiKey: String, provider: String, accountLabel: String) {
        Task {
            do {
                _ = try await client.call(
                    method: "fleet.connect_composio",
                    params: ["api_key": apiKey, "provider": provider, "account_label": accountLabel]
                )
                statusError = ""
                await refreshFleet()
            } catch {
                statusError = error.localizedDescription
            }
        }
    }

    func addAccount(provider: String, label: String) {
        Task {
            do {
                _ = try await client.call(method: "fleet.add_account", params: ["provider": provider, "label": label])
                await refreshFleet()
            } catch {
                statusError = error.localizedDescription
            }
        }
    }

    func removeAccount(provider: String, label: String) {
        Task {
            _ = try? await client.call(method: "fleet.remove_account", params: ["provider": provider, "label": label])
            await refreshFleet()
        }
    }

    func steerTask(taskId: String, instruction: String) {
        Task {
            _ = try? await client.call(method: "fleet.steer", params: ["task_id": taskId, "instruction": instruction])
            await refreshAutopilot()
        }
    }

    func cancelTask(taskId: String) {
        Task {
            _ = try? await client.call(method: "fleet.cancel", params: ["task_id": taskId])
            await refreshAutopilot()
        }
    }

    func loadReport(taskId: String) {
        Task {
            if let res = try? await client.call(method: "fleet.report", params: ["task_id": taskId]) {
                selectedReportText = (res["report"] as? String) ?? ""
            }
        }
    }

    func setSkillPermission(skill: String, decision: String) {
        Task {
            _ = try? await client.call(method: "flightdeck.set_permission", params: ["skill": skill, "decision": decision])
            await refreshFlightDeck()
        }
    }

    func compactContext() {
        Task {
            _ = try? await client.call(method: "flightdeck.compact")
            await refreshAll()
        }
    }

    func refreshHangar() async {
        guard let res = try? await client.call(method: "hangar.list"),
              let raw = res["skills"] as? [[String: Any]] else { return }
        userSkillsDir = (res["user_skills_dir"] as? String) ?? userSkillsDir
        builtinSkillsDir = (res["builtin_skills_dir"] as? String) ?? builtinSkillsDir
        skills = raw.map { item in
            SkillItem(
                name: (item["name"] as? String) ?? "",
                description: (item["description"] as? String) ?? "",
                enabled: (item["enabled"] as? Bool) ?? true,
                activated: (item["activated"] as? Bool) ?? false,
                trustLevel: (item["trust_level"] as? String) ?? "builtin",
                permissions: (item["permissions"] as? [String]) ?? [],
                tools: (item["tools"] as? [String]) ?? [],
                sourceDir: (item["source_dir"] as? String) ?? ""
            )
        }
    }

    func refreshFleet() async {
        guard let res = try? await client.call(method: "fleet.list") else { return }
        if let rawAdapters = res["adapters"] as? [[String: Any]] {
            adapters = rawAdapters.map {
                FleetAdapterItem(
                    id: ($0["id"] as? String) ?? "",
                    available: ($0["available"] as? Bool) ?? false,
                    supportsSteer: ($0["supports_steer"] as? Bool) ?? false,
                    supportsCancel: ($0["supports_cancel"] as? Bool) ?? false
                )
            }
        }
        accounts = (res["accounts"] as? [String: [String]]) ?? [:]
        composioConnected = (res["composio_connected"] as? Bool) ?? false
        if let rawMcp = res["mcp_servers"] as? [[String: Any]] {
            mcpServers = rawMcp.map {
                McpServerItem(
                    name: ($0["name"] as? String) ?? "",
                    transport: ($0["transport"] as? String) ?? "stdio",
                    command: ($0["command"] as? String) ?? "",
                    args: ($0["args"] as? [String]) ?? [],
                    url: ($0["url"] as? String) ?? "",
                    enabled: ($0["enabled"] as? Bool) ?? true,
                    cachedTools: ($0["cached_tools"] as? Int) ?? 0
                )
            }
        }
    }

    func refreshAutopilot() async {
        guard let res = try? await client.call(method: "autopilot.list"),
              let rawTasks = res["tasks"] as? [[String: Any]] else { return }
        tasks = rawTasks.map {
            AutopilotTaskItem(
                taskId: ($0["task_id"] as? String) ?? "",
                agent: ($0["agent"] as? String) ?? "",
                status: ($0["status"] as? String) ?? "",
                summary: ($0["summary"] as? String) ?? "",
                instruction: ($0["instruction"] as? String) ?? ""
            )
        }
    }

    func refreshFlightDeck() async {
        guard let res = try? await client.call(method: "flightdeck.get") else { return }
        modelPath = (res["model_path"] as? String) ?? modelPath
        routerModel = (res["router_model"] as? String) ?? routerModel
        idleUnloadSeconds = (res["idle_unload_seconds"] as? Int) ?? idleUnloadSeconds
        skillPermissions = (res["skill_permissions"] as? [String: String]) ?? [:]
    }

    func refreshBlackBox(query: String = "") async {
        guard let res = try? await client.call(method: "blackbox.query", params: ["query": query, "limit": 25]) else { return }
        if let rawTurns = res["turns"] as? [[String: Any]] {
            blackBoxTurns = rawTurns.map {
                BlackBoxTurnItem(
                    id: ($0["id"] as? Int) ?? 0,
                    userText: ($0["user_text"] as? String) ?? "",
                    assistantText: ($0["assistant_text"] as? String) ?? "",
                    route: ($0["route"] as? String) ?? "",
                    routeMs: ($0["route_ms"] as? Double) ?? 0.0
                )
            }
        }
        if let rawTools = res["tool_calls"] as? [[String: Any]] {
            blackBoxTools = rawTools.map {
                BlackBoxToolItem(
                    id: ($0["id"] as? Int) ?? 0,
                    toolName: ($0["tool_name"] as? String) ?? "",
                    tier: ($0["tier"] as? String) ?? "",
                    ok: (($0["ok"] as? Int) ?? 0) == 1,
                    durationMs: ($0["duration_ms"] as? Double) ?? 0.0,
                    summary: ($0["summary"] as? String) ?? ""
                )
            }
        }
        if let memRes = try? await client.call(method: "memory.list") {
            memoryItems = (memRes["items"] as? [String]) ?? []
        }
    }

    private func applySnapshot(_ snap: [String: Any]) {
        if let r = snap["residency"] as? String { residency = r }
        if let e = snap["epoch"] as? Int { epoch = e }
        if let ct = snap["context_tokens"] as? Int { contextTokens = ct }
        if let mt = snap["max_context_tokens"] as? Int { maxContextTokens = mt }
        if let mem = snap["active_memory_mb"] as? Double { activeMemoryMb = mem }
        if let ml = snap["model_loaded"] as? Bool { modelLoaded = ml }
        if let rl = snap["router_loaded"] as? Bool { routerLoaded = rl }
        if let va = snap["voice_active"] as? Bool { voiceActive = va }
        if let act = snap["active_action"] as? String, !act.isEmpty { activeAction = act }
    }

    private func handlePushEvent(method: String, params: [String: Any]) {
        switch method {
        case "state.snapshot":
            applySnapshot(params)
        case "cabin.voice_partial":
            voicePartial = (params["text"] as? String) ?? ""
        case "cabin.voice_chunk":
            let txt = (params["text"] as? String) ?? ""
            if !txt.isEmpty {
                timeline.append(ChatEntry(role: "user", text: txt, route: "VOICE"))
                activeAction = "Heard: \(txt)"
            }
        case "cabin.voice_phrase":
            let txt = (params["text"] as? String) ?? ""
            if !txt.isEmpty {
                timeline.append(ChatEntry(role: "assistant", text: txt, route: "VOICE"))
            }
        case "cabin.barge_in":
            activeAction = "Interrupted"
        case "cabin.voice_error":
            voiceActive = false
            statusError = (params["message"] as? String) ?? "Voice error"
        case "cabin.delta":
            if let s = params["spoken"] as? String { streamingReply += s }
            if let t = params["thinking"] as? String { streamingThinking += t }
        case "cabin.action":
            let tool = (params["tool"] as? String) ?? "tool"
            activeAction = "Ran \(tool)"
        case "cabin.confirmation_required":
            pendingConfirmation = PendingConfirmation(
                id: (params["confirmation_id"] as? String) ?? "",
                tool: (params["tool"] as? String) ?? "",
                preview: (params["preview"] as? String) ?? ""
            )
        case "cabin.turn_complete":
            isStreaming = false
            activeAction = ""
            let finalText = (params["spoken_text"] as? String) ?? streamingReply
            let route = (params["route"] as? String) ?? ""
            let tools = ((params["tool_events"] as? [[String: Any]]) ?? []).compactMap {
                $0["name"] as? String
            }
            if !finalText.isEmpty || !tools.isEmpty {
                timeline.append(
                    ChatEntry(
                        role: "assistant",
                        text: finalText.isEmpty ? "Done." : finalText,
                        thinking: streamingThinking,
                        route: route,
                        toolNotes: tools
                    )
                )
            }
            streamingReply = ""
            streamingThinking = ""
            Task { await refreshBlackBox() }
        case "autopilot.update":
            Task { await refreshAutopilot() }
        default:
            break
        }
    }
}
