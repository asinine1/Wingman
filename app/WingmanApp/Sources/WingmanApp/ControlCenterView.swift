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

            HStack(spacing: 10) {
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

    var body: some View {
        List(store.skills) { skill in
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
            }
            .padding(.vertical, 4)
        }
        .navigationTitle("Hangar")
        .toolbar {
            Button("Refresh") { Task { await store.refreshHangar() } }
        }
    }
}

private struct FleetSurfaceView: View {
    @Bindable var store: WingmanStore

    var body: some View {
        List {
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
            Section("Configured Accounts") {
                if store.accounts.isEmpty {
                    Text("No multi-account providers configured in config.toml.")
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(Array(store.accounts.keys.sorted()), id: \.self) { provider in
                        HStack {
                            Text(provider).font(.headline)
                            Spacer()
                            Text((store.accounts[provider] ?? []).joined(separator: ", "))
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
        .navigationTitle("Fleet")
    }
}

private struct FlightDeckSurfaceView: View {
    @Bindable var store: WingmanStore

    var body: some View {
        Form {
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
