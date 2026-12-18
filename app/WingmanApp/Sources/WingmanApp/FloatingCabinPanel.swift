import AppKit
import Observation
import SwiftUI

enum PillDockEdge: String, CaseIterable, Sendable {
    case bottom
    case top
    case left
    case right

    var isVertical: Bool {
        self == .left || self == .right
    }
}

@MainActor
@Observable
final class PillLayoutState {
    var edge: PillDockEdge = PillLayoutState.loadSavedEdge()
    var showQuickInput = false

    func saveEdge(_ newEdge: PillDockEdge) {
        edge = newEdge
        UserDefaults.standard.set(newEdge.rawValue, forKey: "wingman.pillEdge")
    }

    static func loadSavedEdge() -> PillDockEdge {
        guard let raw = UserDefaults.standard.string(forKey: "wingman.pillEdge"),
              let parsed = PillDockEdge(rawValue: raw) else {
            return .bottom
        }
        return parsed
    }
}

/// Borderless NSPanel that accepts keyboard input when clicked or focused via hotkey.
private final class KeyableFloatingPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

/// Native 6-dot drag grip handle that moves the parent NSPanel smoothly and snaps on release.
private struct DragGripView: NSViewRepresentable {
    let isVertical: Bool
    let onDragEnded: @MainActor (NSWindow) -> Void

    func makeNSView(context: Context) -> DragGripNSView {
        let view = DragGripNSView()
        view.isVertical = isVertical
        view.onDragEnded = onDragEnded
        return view
    }

    func updateNSView(_ nsView: DragGripNSView, context: Context) {
        nsView.isVertical = isVertical
        nsView.onDragEnded = onDragEnded
        nsView.needsDisplay = true
    }
}

private final class DragGripNSView: NSView {
    var isVertical = false
    var onDragEnded: (@MainActor (NSWindow) -> Void)?
    private var startMouseLocation: NSPoint?
    private var startWindowOrigin: NSPoint?

    override var acceptsFirstResponder: Bool { false }

    override func resetCursorRects() {
        addCursorRect(bounds, cursor: .openHand)
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        NSColor.secondaryLabelColor.withAlphaComponent(0.75).setFill()

        let cols = isVertical ? 3 : 2
        let rows = isVertical ? 2 : 3
        let dotSize: CGFloat = 3.2
        let gap: CGFloat = 3.2
        let totalW = CGFloat(cols) * dotSize + CGFloat(cols - 1) * gap
        let totalH = CGFloat(rows) * dotSize + CGFloat(rows - 1) * gap
        let originX = (bounds.width - totalW) / 2.0
        let originY = (bounds.height - totalH) / 2.0

        for r in 0..<rows {
            for c in 0..<cols {
                let x = originX + CGFloat(c) * (dotSize + gap)
                let y = originY + CGFloat(r) * (dotSize + gap)
                let rect = NSRect(x: x, y: y, width: dotSize, height: dotSize)
                NSBezierPath(ovalIn: rect).fill()
            }
        }
    }

    override func mouseDown(with event: NSEvent) {
        guard let window else { return }
        startMouseLocation = NSEvent.mouseLocation
        startWindowOrigin = window.frame.origin
        NSCursor.closedHand.push()
    }

    override func mouseDragged(with event: NSEvent) {
        guard let window, let startMouse = startMouseLocation, let startOrigin = startWindowOrigin else { return }
        let current = NSEvent.mouseLocation
        let dx = current.x - startMouse.x
        let dy = current.y - startMouse.y
        window.setFrameOrigin(NSPoint(x: startOrigin.x + dx, y: startOrigin.y + dy))
    }

    override func mouseUp(with event: NSEvent) {
        NSCursor.pop()
        startMouseLocation = nil
        startWindowOrigin = nil
        if let window {
            let cb = onDragEnded
            Task { @MainActor in
                cb?(window)
            }
        }
    }
}

/// Skydive-inspired floating Cabin companion pill with 4-edge snapping & orientation.
@MainActor
final class FloatingCabinWindowController {
    private var panel: KeyableFloatingPanel?
    let layoutState = PillLayoutState()

    private let horizontalSize = NSSize(width: 580, height: 76)
    private let verticalSize = NSSize(width: 74, height: 356)
    private let edgeMargin: CGFloat = 22

    func show(store: WingmanStore, onOpenControlCenter: @escaping () -> Void) {
        store.pillVisible = true
        if let existing = panel {
            snap(window: existing, to: layoutState.edge, animate: false)
            existing.orderFrontRegardless()
            return
        }

        let content = FloatingCabinPillView(
            store: store,
            layout: layoutState,
            onRequestFocus: { [weak self] in
                self?.panel?.makeKeyAndOrderFront(nil)
            },
            onDragEnded: { [weak self] window in
                self?.snapToNearestEdge(window: window)
            },
            onDismiss: { [weak self] in
                self?.dismiss(store: store)
            },
            onOpenControlCenter: onOpenControlCenter
        )
        let hosting = NSHostingController(rootView: content)
        let initialSize = layoutState.edge.isVertical ? verticalSize : horizontalSize
        let p = KeyableFloatingPanel(
            contentRect: NSRect(origin: .zero, size: initialSize),
            styleMask: [.nonactivatingPanel, .borderless, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        p.level = .floating
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        p.isMovableByWindowBackground = false
        p.becomesKeyOnlyIfNeeded = true
        p.backgroundColor = .clear
        p.isOpaque = false
        p.hasShadow = true
        p.contentViewController = hosting

        self.panel = p
        snap(window: p, to: layoutState.edge, animate: false)
        p.orderFrontRegardless()
    }

    func dismiss(store: WingmanStore) {
        layoutState.showQuickInput = false
        panel?.orderOut(nil)
        store.pillVisible = false
    }

    func toggle(store: WingmanStore, onOpenControlCenter: @escaping () -> Void) {
        if let p = panel, p.isVisible {
            dismiss(store: store)
        } else {
            show(store: store, onOpenControlCenter: onOpenControlCenter)
        }
    }

    func focusInput(store: WingmanStore, onOpenControlCenter: @escaping () -> Void) {
        show(store: store, onOpenControlCenter: onOpenControlCenter)
        panel?.makeKeyAndOrderFront(nil)
        if layoutState.edge.isVertical {
            layoutState.showQuickInput = true
        }
    }

    private func snapToNearestEdge(window: NSWindow) {
        let screen = window.screen ?? NSScreen.main
        guard let visible = screen?.visibleFrame else { return }

        let center = NSPoint(x: window.frame.midX, y: window.frame.midY)
        let distBottom = abs(center.y - visible.minY)
        let distTop = abs(visible.maxY - center.y)
        let distLeft = abs(center.x - visible.minX)
        let distRight = abs(visible.maxX - center.x)

        let candidates: [(PillDockEdge, CGFloat)] = [
            (.bottom, distBottom),
            (.top, distTop),
            (.left, distLeft),
            (.right, distRight),
        ]
        let nearest = candidates.min(by: { $0.1 < $1.1 })?.0 ?? .bottom
        layoutState.saveEdge(nearest)
        if !nearest.isVertical {
            layoutState.showQuickInput = false
        }
        snap(window: window, to: nearest, animate: true)
    }

    private func snap(window: NSWindow, to edge: PillDockEdge, animate: Bool) {
        let screen = window.screen ?? NSScreen.main
        guard let visible = screen?.visibleFrame else { return }

        let targetSize = edge.isVertical ? verticalSize : horizontalSize
        let origin: NSPoint
        switch edge {
        case .bottom:
            origin = NSPoint(
                x: visible.midX - targetSize.width / 2.0,
                y: visible.minY + edgeMargin
            )
        case .top:
            origin = NSPoint(
                x: visible.midX - targetSize.width / 2.0,
                y: visible.maxY - targetSize.height - edgeMargin
            )
        case .left:
            origin = NSPoint(
                x: visible.minX + edgeMargin,
                y: visible.midY - targetSize.height / 2.0
            )
        case .right:
            origin = NSPoint(
                x: visible.maxX - targetSize.width - edgeMargin,
                y: visible.midY - targetSize.height / 2.0
            )
        }

        let targetFrame = NSRect(origin: origin, size: targetSize)
        if animate {
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.20
                ctx.timingFunction = CAMediaTimingFunction(name: .easeOut)
                window.animator().setFrame(targetFrame, display: true)
            }
        } else {
            window.setFrame(targetFrame, display: true)
        }
    }
}

struct FloatingCabinPillView: View {
    @Bindable var store: WingmanStore
    @Bindable var layout: PillLayoutState
    let onRequestFocus: () -> Void
    let onDragEnded: @MainActor (NSWindow) -> Void
    let onDismiss: () -> Void
    let onOpenControlCenter: () -> Void
    @FocusState private var isInputFocused: Bool

    var body: some View {
        Group {
            if layout.edge.isVertical {
                verticalPill
            } else {
                horizontalPill
            }
        }
        .padding(6)
    }

    private var horizontalPill: some View {
        VStack(spacing: 6) {
            if let conf = store.pendingConfirmation {
                confirmationBanner(conf)
            }

            HStack(spacing: 10) {
                DragGripView(isVertical: false, onDragEnded: onDragEnded)
                    .frame(width: 16, height: 24)
                    .help("Drag to bottom, top, left, or right edge")

                statusOrb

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

                    subtitleView
                }

                micButton
                if store.isStreaming { stopButton }
                sleepWakeButton
                controlCenterButton
                dismissButton
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(.ultraThinMaterial, in: Capsule())
            .overlay(
                Capsule().strokeBorder(.white.opacity(0.16), lineWidth: 1)
            )
        }
    }

    private var verticalPill: some View {
        VStack(spacing: 12) {
            DragGripView(isVertical: true, onDragEnded: onDragEnded)
                .frame(width: 24, height: 16)
                .help("Drag to snap to any screen edge")

            statusOrb

            Divider().frame(width: 26)

            micButton

            Button {
                onRequestFocus()
                layout.showQuickInput.toggle()
            } label: {
                Image(systemName: "keyboard")
                    .font(.system(size: 15))
                    .foregroundStyle(layout.showQuickInput ? .cyan : .primary)
            }
            .buttonStyle(.plain)
            .help("Type to Wingman")
            .popover(
                isPresented: $layout.showQuickInput,
                arrowEdge: layout.edge == .left ? .trailing : .leading
            ) {
                VStack(alignment: .leading, spacing: 10) {
                    if let conf = store.pendingConfirmation {
                        confirmationBanner(conf)
                    }
                    TextField("Ask Wingman…", text: $store.inputText)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 280)
                        .onSubmit {
                            store.sendInput()
                        }
                    subtitleView
                }
                .padding(12)
            }

            if store.isStreaming { stopButton }
            sleepWakeButton
            controlCenterButton

            Spacer(minLength: 0)

            dismissButton
        }
        .padding(.vertical, 14)
        .padding(.horizontal, 12)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(
            Capsule().strokeBorder(.white.opacity(0.16), lineWidth: 1)
        )
    }

    @ViewBuilder
    private func confirmationBanner(_ conf: PendingConfirmation) -> some View {
        HStack(spacing: 8) {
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
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }

    @ViewBuilder
    private var subtitleView: some View {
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

    private var statusOrb: some View {
        Circle()
            .fill(statusColor)
            .frame(width: 11, height: 11)
            .shadow(color: statusColor.opacity(0.6), radius: store.isStreaming || store.voiceActive ? 6 : 2)
    }

    private var micButton: some View {
        Button {
            store.toggleVoice()
        } label: {
            Image(systemName: store.voiceActive ? "mic.fill" : "mic")
                .font(.system(size: 16))
                .foregroundStyle(store.voiceActive ? .red : .secondary)
        }
        .buttonStyle(.plain)
        .help(store.voiceActive ? "Stop Voice Mode" : "Start Voice Mode")
    }

    private var stopButton: some View {
        Button {
            store.stopImmediately()
        } label: {
            Image(systemName: "stop.circle.fill")
                .font(.system(size: 16))
                .foregroundStyle(.red)
        }
        .buttonStyle(.plain)
        .help("Stop immediately (P0)")
    }

    private var sleepWakeButton: some View {
        Button {
            if store.residency == "DORMANT" { store.wakeSession() } else { store.sleepSession() }
        } label: {
            Image(systemName: store.residency == "DORMANT" ? "bolt.slash.circle" : "bolt.circle.fill")
                .font(.system(size: 15))
                .foregroundStyle(store.residency == "DORMANT" ? Color.secondary : Color.green)
        }
        .buttonStyle(.plain)
        .help(store.residency == "DORMANT" ? "Wake Wingman" : "Sleep (Dormant)")
    }

    private var controlCenterButton: some View {
        Button {
            onOpenControlCenter()
        } label: {
            Image(systemName: "macwindow")
                .font(.system(size: 14))
                .foregroundStyle(.secondary)
        }
        .buttonStyle(.plain)
        .help("Open Wingman Control Center")
    }

    private var dismissButton: some View {
        Button {
            onDismiss()
        } label: {
            Image(systemName: "xmark")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(.secondary)
                .frame(width: 20, height: 20)
                .background(.quaternary.opacity(0.6), in: Circle())
        }
        .buttonStyle(.plain)
        .help("Dismiss floating pill (Reopen with \(store.cabinShortcut.displayLabel))")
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
