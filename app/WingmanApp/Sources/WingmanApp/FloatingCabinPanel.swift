import AppKit
import SwiftUI

/// Borderless NSPanel that can accept keyboard input when clicked or focused via hotkey.
private final class KeyableFloatingPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

/// Skydive-inspired floating Cabin companion pill (non-activating NSPanel across Spaces).
@MainActor
final class FloatingCabinWindowController {
    private var panel: KeyableFloatingPanel?

    func show(store: WingmanStore, onOpenControlCenter: @escaping () -> Void) {
        if let existing = panel {
            existing.orderFrontRegardless()
            return
        }

        let content = FloatingCabinPillView(
            store: store,
            onRequestFocus: { [weak self] in
                self?.panel?.makeKeyAndOrderFront(nil)
            },
            onOpenControlCenter: onOpenControlCenter
        )
        let hosting = NSHostingController(rootView: content)
        let p = KeyableFloatingPanel(
            contentRect: NSRect(x: 0, y: 0, width: 540, height: 68),
            styleMask: [.nonactivatingPanel, .borderless, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        p.level = .floating
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        p.isMovableByWindowBackground = true
        p.becomesKeyOnlyIfNeeded = true
        p.backgroundColor = .clear
        p.isOpaque = false
        p.hasShadow = true
        p.contentViewController = hosting

        if let screen = NSScreen.main {
            let frame = screen.visibleFrame
            let x = frame.midX - 270
            let y = frame.minY + 36
            p.setFrameOrigin(NSPoint(x: x, y: y))
        }
        p.orderFrontRegardless()
        self.panel = p
    }

    func toggle(store: WingmanStore, onOpenControlCenter: @escaping () -> Void) {
        if let p = panel, p.isVisible {
            p.orderOut(nil)
        } else {
            show(store: store, onOpenControlCenter: onOpenControlCenter)
        }
    }

    func focusInput(store: WingmanStore, onOpenControlCenter: @escaping () -> Void) {
        show(store: store, onOpenControlCenter: onOpenControlCenter)
        panel?.makeKeyAndOrderFront(nil)
    }
}

struct FloatingCabinPillView: View {
    @Bindable var store: WingmanStore
    let onRequestFocus: () -> Void
    let onOpenControlCenter: () -> Void
    @FocusState private var isInputFocused: Bool

    var body: some View {
        VStack(spacing: 8) {
            if let conf = store.pendingConfirmation {
                HStack(spacing: 10) {
                    Image(systemName: "exclamationmark.shield.fill")
                        .foregroundStyle(.yellow)
                    Text("Confirm \(conf.tool): \(conf.preview)")
                        .font(.caption)
                        .lineLimit(2)
                    Spacer()
                    Button("Decline") { store.resolveConfirmation(approved: false) }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    Button("Allow") { store.resolveConfirmation(approved: true) }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
            }

            HStack(spacing: 12) {
                Circle()
                    .fill(statusColor)
                    .frame(width: 11, height: 11)
                    .shadow(color: statusColor.opacity(0.6), radius: store.isStreaming ? 6 : 2)

                VStack(alignment: .leading, spacing: 2) {
                    TextField("Ask Wingman…", text: $store.inputText)
                        .textFieldStyle(.plain)
                        .font(.system(size: 14))
                        .focused($isInputFocused)
                        .onSubmit { store.sendInput() }
                        .onTapGesture {
                            onRequestFocus()
                            isInputFocused = true
                        }

                    if store.voiceActive {
                        Text(store.voicePartial.isEmpty ? "Listening… speak naturally" : "Hearing: \(store.voicePartial)")
                            .font(.caption2)
                            .foregroundStyle(.cyan)
                            .lineLimit(1)
                    } else if !store.activeAction.isEmpty || !store.streamingReply.isEmpty {
                        Text(!store.streamingReply.isEmpty ? store.streamingReply : store.activeAction)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }

                Button {
                    store.toggleVoice()
                } label: {
                    Image(systemName: store.voiceActive ? "mic.fill" : "mic")
                        .font(.title3)
                        .foregroundStyle(store.voiceActive ? .red : .secondary)
                }
                .buttonStyle(.plain)
                .help(store.voiceActive ? "Stop Voice Mode" : "Start Voice Mode")

                if store.isStreaming {
                    Button {
                        store.stopImmediately()
                    } label: {
                        Image(systemName: "stop.circle.fill")
                            .font(.title3)
                            .foregroundStyle(.red)
                    }
                    .buttonStyle(.plain)
                    .help("Stop immediately (P0)")
                }

                Button {
                    if store.residency == "DORMANT" { store.wakeSession() } else { store.sleepSession() }
                } label: {
                    Image(systemName: store.residency == "DORMANT" ? "bolt.slash.circle" : "bolt.circle.fill")
                        .foregroundStyle(store.residency == "DORMANT" ? Color.secondary : Color.green)
                }
                .buttonStyle(.plain)
                .help(store.residency == "DORMANT" ? "Wake Wingman" : "Sleep (Dormant)")

                Button {
                    onOpenControlCenter()
                } label: {
                    Image(systemName: "macwindow")
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help("Open Wingman Control Center")
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
            .background(.ultraThinMaterial, in: Capsule())
            .overlay(
                Capsule().strokeBorder(.white.opacity(0.15), lineWidth: 1)
            )
        }
        .padding(8)
    }

    private var statusColor: Color {
        if !store.connected { return .gray }
        if store.voiceActive { return .red }
        if store.isStreaming { return .cyan }
        switch store.residency {
        case "ACTIVE": return .green
        case "IDLE": return .orange
        default: return .secondary
        }
    }
}
