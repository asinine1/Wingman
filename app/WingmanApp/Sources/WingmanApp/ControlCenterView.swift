import AppKit
import SwiftUI

struct ControlCenterView: View {
    @Bindable var store: WingmanStore

    var body: some View {
        NavigationSplitView {
            List(WingmanSurface.allCases, selection: $store.selectedSurface) { surface in
                Label(surface.rawValue, systemImage: surface.symbol)
                    .tag(surface)
            }
            .navigationTitle("Wingman")
            .safeAreaInset(edge: .bottom) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Circle()
                            .fill(store.connected ? (store.residency == "ACTIVE" ? .green : .orange) : .red)
                            .frame(width: 8, height: 8)
                        Text(store.connected ? store.residency : "DISCONNECTED")
                            .font(.caption.bold())
                    }
                    Text("\(store.contextTokens)/\(store.maxContextTokens) tok · \(Int(store.activeMemoryMb)) MB")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        } detail: {
            switch store.selectedSurface {
            case .cabin:
                CabinSurfaceView(store: store)
            case .hangar:
                HangarSurfaceView(store: store)
            case .fleet:
                FleetSurfaceView(store: store)
            case .flightDeck:
                FlightDeckSurfaceView(store: store)
            case .autopilot:
                AutopilotSurfaceView(store: store)
            case .blackBox:
                BlackBoxSurfaceView(store: store)
            }
        }
        .frame(minWidth: 820, minHeight: 540)
    }
}

private struct CabinSurfaceView: View {
    @Bindable var store: WingmanStore

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    ForEach(store.timeline) { entry in
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(entry.role == "user" ? "You" : "Wingman")
                                    .font(.caption.bold())
                                    .foregroundStyle(entry.role == "user" ? .blue : .green)
                                if !entry.route.isEmpty {
                                    Text(entry.route)
                                        .font(.caption2)
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(.quaternary, in: Capsule())
                                }
                                if !entry.toolNotes.isEmpty {
                                    Text(entry.toolNotes.joined(separator: ", "))
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            if !entry.thinking.isEmpty {
                                DisclosureGroup("Reasoning") {
                                    Text(entry.thinking)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            Text(entry.text)
                                .textSelection(.enabled)
                        }
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
                    }
                    if store.isStreaming && !store.streamingReply.isEmpty {
                        Text(store.streamingReply)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(.quaternary, in: RoundedRectangle(cornerRadius: 10))
                    }
                }
                .padding()
            }

            Divider()

            if store.voiceActive {
                HStack(spacing: 8) {
                    Circle().fill(.red).frame(width: 8, height: 8)
                    Text(store.voicePartial.isEmpty ? "Listening…" : store.voicePartial)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                }
                .padding(.horizontal)
                .padding(.top, 8)
            }

            HStack(spacing: 10) {
                Button {
                    store.toggleVoice()
                } label: {
                    Image(systemName: store.voiceActive ? "mic.fill" : "mic")
                        .foregroundStyle(store.voiceActive ? .red : .primary)
                }
                .help(store.voiceActive ? "Stop Voice Mode" : "Start Voice Mode")

                TextField("Talk or type to Wingman…", text: $store.inputText)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { store.sendInput() }
                if store.isStreaming {
                    Button("Stop") { store.stopImmediately() }
                        .tint(.red)
                }
                Button("Send") { store.sendInput() }
                    .buttonStyle(.borderedProminent)
            }
            .padding()
        }
        .navigationTitle("Cabin")
    }
}

private struct HangarSurfaceView: View {
    @Bindable var store: WingmanStore
    @State private var showAddSkill = false
    @State private var installMode = "create"
    @State private var skillName = ""
    @State private var skillDesc = ""
    @State private var skillPath = ""

    var body: some View {
        VStack(spacing: 0) {
            if !store.userSkillsDir.isEmpty {
                HStack(spacing: 10) {
                    Image(systemName: "folder.fill").foregroundStyle(.secondary)
                    Text("User Skills: \(store.userSkillsDir)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer()
                    Button("Open Folder") {
                        NSWorkspace.shared.open(URL(fileURLWithPath: store.userSkillsDir))
                    }
                    .controlSize(.small)
                }
                .padding(.horizontal)
                .padding(.vertical, 8)
                .background(.quaternary.opacity(0.4))
            }

            List {
                if !store.composioConnected {
                    Section {
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Connect External Services & Plugins")
                                    .font(.headline)
                                Text("Add Composio (Gmail, Calendar, GitHub, Slack) or MCP servers in Fleet.")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            Button("Open Fleet") {
                                store.selectedSurface = .fleet
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                        }
                        .padding(.vertical, 4)
                    }
                }

                Section("Installed Skills (\(store.skills.count))") {
                    if store.skills.isEmpty {
                        Text(store.connected ? "No skills loaded." : "Waiting for wingmand connection…")
                            .foregroundStyle(.secondary)
                    }
                    ForEach(store.skills) { skill in
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(skill.name).font(.headline)
                                Text(skill.trustLevel)
                                    .font(.caption2)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(.quaternary, in: Capsule())
                                if skill.activated {
                                    Text("Loaded")
                                        .font(.caption2)
                                        .foregroundStyle(.green)
                                }
                                Spacer()
                                Toggle(
                                    "",
                                    isOn: Binding(
                                        get: { skill.enabled },
                                        set: { store.toggleSkill(name: skill.name, enabled: $0) }
                                    )
                                )
                                .labelsHidden()
                            }
                            Text(skill.description).font(.subheadline).foregroundStyle(.secondary)
                            if !skill.tools.isEmpty {
                                Text("Tools: \(skill.tools.joined(separator: ", "))")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            if !skill.sourceDir.isEmpty {
                                HStack(spacing: 6) {
                                    Text(skill.sourceDir)
                                        .font(.caption2)
                                        .foregroundStyle(.tertiary)
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                    Button("Reveal") {
                                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: skill.sourceDir)])
                                    }
                                    .buttonStyle(.link)
                                    .font(.caption2)
                                }
                            }
                        }
                        .padding(.vertical, 4)
                    }
                }
            }
        }
        .navigationTitle("Hangar")
        .task { await store.refreshHangar() }
        .toolbar {
            Button("+ Add Skill") { showAddSkill = true }
            Button("Refresh") { Task { await store.refreshHangar() } }
        }
        .sheet(isPresented: $showAddSkill) {
            VStack(alignment: .leading, spacing: 14) {
                Text("Add Hangar Skill").font(.headline)
                Picker("Mode", selection: $installMode) {
                    Text("Create Template").tag("create")
                    Text("Install from Folder").tag("path")
                }
                .pickerStyle(.segmented)

                if installMode == "create" {
                    TextField("Skill name (e.g. spotify)", text: $skillName)
                        .textFieldStyle(.roundedBorder)
                    TextField("Short description", text: $skillDesc)
                        .textFieldStyle(.roundedBorder)
                } else {
                    TextField("Path to folder containing manifest.json", text: $skillPath)
                        .textFieldStyle(.roundedBorder)
                }

                HStack {
                    Spacer()
                    Button("Cancel") { showAddSkill = false }
                    Button("Save") {
                        if installMode == "create" {
                            store.createSkill(name: skillName, description: skillDesc)
                        } else {
                            store.installSkillFromPath(skillPath)
                        }
                        skillName = ""
                        skillDesc = ""
                        skillPath = ""
                        showAddSkill = false
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
            .padding(20)
            .frame(width: 420)
        }
    }
}

private struct FleetSurfaceView: View {
    @Bindable var store: WingmanStore
    @State private var showComposioSheet = false
    @State private var showAccountSheet = false
    @State private var showMcpSheet = false

    @State private var composioKey = ""
    @State private var composioProvider = "gmail"
    @State private var composioLabel = "personal"

    @State private var acctProvider = "gmail"
    @State private var acctLabel = "personal"

    @State private var mcpName = ""
    @State private var mcpTransport = "stdio"
    @State private var mcpCommand = ""
    @State private var mcpArgs = ""
    @State private var mcpUrl = ""

    var body: some View {
        List {
            if !store.statusError.isEmpty {
                Section {
                    Text(store.statusError)
                        .font(.caption)
                        .foregroundStyle(.red)
                }
            }

            Section("Composio (External Apps & OAuth)") {
                HStack {
                    Circle()
                        .fill(store.composioConnected ? .green : .orange)
                        .frame(width: 8, height: 8)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(store.composioConnected ? "Connected (Keychain)" : "Not Connected")
                            .font(.headline)
                        Text("Optional cloud integrations for Gmail, Calendar, Drive, Slack, GitHub, Notion.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button(store.composioConnected ? "Update Key" : "Connect Composio") {
                        showComposioSheet = true
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }
            }

            Section {
                if store.mcpServers.isEmpty {
                    Text("No MCP servers or plugins added yet.")
                        .foregroundStyle(.secondary)
                }
                ForEach(store.mcpServers) { srv in
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(srv.name).font(.headline)
                            Text(srv.transport == "stdio" ? "\(srv.command) \(srv.args.joined(separator: " "))" : srv.url)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                        Spacer()
                        Text("\(srv.cachedTools) tools")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Button("Connect") { store.connectMcpServer(name: srv.name) }
                            .controlSize(.small)
                        Button(role: .destructive) {
                            store.removeMcpServer(name: srv.name)
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.plain)
                    }
                }
            } header: {
                HStack {
                    Text("MCP Servers & Plugins")
                    Spacer()
                    Button("+ Add MCP") { showMcpSheet = true }
                        .buttonStyle(.link)
                }
            }

            Section {
                if store.accounts.isEmpty {
                    Text("No multi-account labels configured yet.")
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(Array(store.accounts.keys.sorted()), id: \.self) { provider in
                        VStack(alignment: .leading, spacing: 4) {
                            Text(provider).font(.headline)
                            HStack {
                                ForEach(store.accounts[provider] ?? [], id: \.self) { label in
                                    HStack(spacing: 4) {
                                        Text(label).font(.caption)
                                        Button {
                                            store.removeAccount(provider: provider, label: label)
                                        } label: {
                                            Image(systemName: "xmark.circle.fill").font(.caption2)
                                        }
                                        .buttonStyle(.plain)
                                    }
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 3)
                                    .background(.quaternary, in: Capsule())
                                }
                            }
                        }
                    }
                }
            } header: {
                HStack {
                    Text("Service Accounts")
                    Spacer()
                    Button("+ Add Account") { showAccountSheet = true }
                        .buttonStyle(.link)
                }
            }

            Section("External Agents") {
                ForEach(store.adapters) { adapter in
                    HStack {
                        Circle()
                            .fill(adapter.available ? .green : .secondary)
                            .frame(width: 8, height: 8)
                        Text(adapter.id).font(.headline)
                        Spacer()
                        Text(adapter.available ? "Ready" : "Not on PATH")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
        .navigationTitle("Fleet")
        .task { await store.refreshFleet() }
        .toolbar {
            Button("+ Add MCP") { showMcpSheet = true }
            Button("Refresh") { Task { await store.refreshFleet() } }
        }
        .sheet(isPresented: $showComposioSheet) {
            VStack(alignment: .leading, spacing: 12) {
                Text("Connect Composio").font(.headline)
                Text("Your API key is stored in macOS Keychain, never in Git or memory.md.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                SecureField("Composio API Key", text: $composioKey)
                    .textFieldStyle(.roundedBorder)
                HStack {
                    TextField("Provider (e.g. gmail)", text: $composioProvider)
                        .textFieldStyle(.roundedBorder)
                    TextField("Label (e.g. personal)", text: $composioLabel)
                        .textFieldStyle(.roundedBorder)
                }
                HStack {
                    Spacer()
                    Button("Cancel") { showComposioSheet = false }
                    Button("Save to Keychain") {
                        store.connectComposio(apiKey: composioKey, provider: composioProvider, accountLabel: composioLabel)
                        composioKey = ""
                        showComposioSheet = false
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
            .padding(20)
            .frame(width: 440)
        }
        .sheet(isPresented: $showAccountSheet) {
            VStack(alignment: .leading, spacing: 12) {
                Text("Add Labeled Account").font(.headline)
                TextField("Provider (e.g. gmail, github, slack)", text: $acctProvider)
                    .textFieldStyle(.roundedBorder)
                TextField("Label (e.g. personal, school, xtrabase)", text: $acctLabel)
                    .textFieldStyle(.roundedBorder)
                HStack {
                    Spacer()
                    Button("Cancel") { showAccountSheet = false }
                    Button("Add") {
                        store.addAccount(provider: acctProvider, label: acctLabel)
                        showAccountSheet = false
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
            .padding(20)
            .frame(width: 380)
        }
        .sheet(isPresented: $showMcpSheet) {
            VStack(alignment: .leading, spacing: 12) {
                Text("Add MCP Server / Plugin").font(.headline)
                TextField("Server name (e.g. github, browser, filesystem)", text: $mcpName)
                    .textFieldStyle(.roundedBorder)
                Picker("Transport", selection: $mcpTransport) {
                    Text("Local stdio").tag("stdio")
                    Text("Remote HTTP").tag("http")
                }
                .pickerStyle(.segmented)
                if mcpTransport == "stdio" {
                    TextField("Command (e.g. npx)", text: $mcpCommand)
                        .textFieldStyle(.roundedBorder)
                    TextField("Arguments (space-separated, e.g. -y @modelcontextprotocol/server-github)", text: $mcpArgs)
                        .textFieldStyle(.roundedBorder)
                } else {
                    TextField("HTTP URL (e.g. https://...)", text: $mcpUrl)
                        .textFieldStyle(.roundedBorder)
                }
                HStack {
                    Spacer()
                    Button("Cancel") { showMcpSheet = false }
                    Button("Save & Connect") {
                        store.addMcpServer(
                            name: mcpName,
                            transport: mcpTransport,
                            command: mcpCommand,
                            argsText: mcpArgs,
                            url: mcpUrl
                        )
                        mcpName = ""
                        mcpCommand = ""
                        mcpArgs = ""
                        mcpUrl = ""
                        showMcpSheet = false
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
            .padding(20)
            .frame(width: 460)
        }
    }
}

private struct FlightDeckSurfaceView: View {
    @Bindable var store: WingmanStore
    @State private var isRecordingShortcut = false
    @State private var keyMonitor: Any?

    var body: some View {
        Form {
            Section("Floating Cabin Overlay") {
                LabeledContent("Reopen / Focus Shortcut", value: isRecordingShortcut ? "Press new shortcut…" : store.cabinShortcut.displayLabel)
                HStack {
                    Button(isRecordingShortcut ? "Cancel Recording" : "Record Shortcut") {
                        if isRecordingShortcut {
                            stopRecording()
                        } else {
                            startRecording()
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    Button("Reset (⌥Space)") {
                        stopRecording()
                        store.setCabinShortcut(.defaultCabin)
                    }
                }
                Text("Press your shortcut anytime to reopen or focus the floating pill if dismissed.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Section("Session & Residency") {
                LabeledContent("State", value: store.residency)
                LabeledContent("Generation Epoch", value: "\(store.epoch)")
                LabeledContent("Active MLX Memory", value: "\(Int(store.activeMemoryMb)) MB")
                LabeledContent("Idle Unload", value: "\(store.idleUnloadSeconds)s")
                HStack {
                    Button("Wake Session") { store.wakeSession() }
                    Button("Enter Dormant") { store.sleepSession() }
                    Button("Compact Context") { store.compactContext() }
                }
            }
            Section("Models") {
                LabeledContent("Core Model", value: store.modelPath)
                LabeledContent("Mode Router", value: store.routerModel)
                ProgressView(
                    value: Double(store.contextTokens),
                    total: Double(max(1, store.maxContextTokens))
                ) {
                    Text("Context Budget: \(store.contextTokens) / \(store.maxContextTokens) tokens")
                }
            }
            Section("Durable Memory") {
                if store.memoryItems.isEmpty {
                    Text("No durable memories saved yet.").foregroundStyle(.secondary)
                } else {
                    ForEach(store.memoryItems, id: \.self) { item in
                        Text("• \(item)").font(.callout)
                    }
                }
            }
        }
        .formStyle(.grouped)
        .navigationTitle("Flight Deck")
        .onDisappear { stopRecording() }
    }

    private func startRecording() {
        isRecordingShortcut = true
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            // Ignore bare modifier keys; require at least one modifier or Esc to cancel.
            if event.keyCode == 53 && event.modifierFlags.intersection([.command, .option, .control, .shift]).isEmpty {
                stopRecording()
                return nil
            }
            let spec = ShortcutSpec.from(
                eventModifiers: event.modifierFlags.rawValue,
                keyCode: event.keyCode,
                characters: event.charactersIgnoringModifiers
            )
            store.setCabinShortcut(spec)
            stopRecording()
            return nil
        }
    }

    private func stopRecording() {
        if let monitor = keyMonitor {
            NSEvent.removeMonitor(monitor)
            keyMonitor = nil
        }
        isRecordingShortcut = false
    }
}

private struct AutopilotSurfaceView: View {
    @Bindable var store: WingmanStore
    @State private var steerPrompt = ""

    var body: some View {
        VStack(alignment: .leading) {
            List(store.tasks) { task in
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("\(task.taskId) · \(task.agent)").font(.headline)
                        Spacer()
                        Text(task.status)
                            .font(.caption)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 2)
                            .background(.quaternary, in: Capsule())
                    }
                    Text(task.instruction).font(.caption).foregroundStyle(.secondary)
                    Text(task.summary).font(.callout)
                    HStack {
                        Button("View Report") { store.loadReport(taskId: task.taskId) }
                        if task.status == "running" {
                            Button("Cancel") { store.cancelTask(taskId: task.taskId) }
                                .tint(.red)
                        }
                    }
                }
                .padding(.vertical, 4)
            }

            if !store.selectedReportText.isEmpty {
                Divider()
                ScrollView {
                    Text(store.selectedReportText)
                        .font(.system(.caption, design: .monospaced))
                        .padding()
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxHeight: 180)
            }
        }
        .navigationTitle("Autopilot")
        .toolbar {
            Button("Refresh") { Task { await store.refreshAutopilot() } }
        }
    }
}

private struct BlackBoxSurfaceView: View {
    @Bindable var store: WingmanStore
    @State private var query = ""

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                TextField("Search history.db…", text: $query)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { Task { await store.refreshBlackBox(query: query) } }
                Button("Search") { Task { await store.refreshBlackBox(query: query) } }
            }
            .padding()

            List {
                Section("Recent Tool Calls") {
                    ForEach(store.blackBoxTools) { call in
                        HStack {
                            Image(systemName: call.ok ? "checkmark.circle.fill" : "xmark.circle.fill")
                                .foregroundStyle(call.ok ? .green : .red)
                            VStack(alignment: .leading) {
                                Text("\(call.toolName) [\(call.tier)]")
                                    .font(.callout.bold())
                                Text(call.summary)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(2)
                            }
                            Spacer()
                            Text(String(format: "%.1f ms", call.durationMs))
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                Section("Recent Turns") {
                    ForEach(store.blackBoxTurns) { turn in
                        VStack(alignment: .leading, spacing: 4) {
                            Text("[\(turn.route) \(String(format: "%.1f", turn.routeMs))ms] \(turn.userText)")
                                .font(.callout.bold())
                            Text(turn.assistantText)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                        }
                    }
                }
            }
        }
        .navigationTitle("Black Box")
    }
}
