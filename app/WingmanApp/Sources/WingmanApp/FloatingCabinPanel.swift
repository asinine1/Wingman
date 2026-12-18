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
    var isHovered = false
    var isExpanded = false
    var isInputFocused = false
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

/// Skydive-inspired floating Cabin companion pill:
/// - Defaults to compact resting size at bottom-center.
/// - Immediate hover focus highlight at 0ms; expands after macOS spring-loading dwell (~0.55s).
/// - Snaps to centered bottom, top, left, or right edge and orients vertically on left/right.
@MainActor
final class FloatingCabinWindowController {
    private var panel: KeyableFloatingPanel?
    let layoutState = PillLayoutState()

    private let compactHorizontalSize = NSSize(width: 176, height: 58)
    private let expandedHorizontalSize = NSSize(width: 580, height: 58)
    private let confirmationExtraHeight: CGFloat = 54
    private let compactVerticalSize = NSSize(width: 72, height: 148)
    private let expandedVerticalSize = NSSize(width: 72, height: 356)
    private let edgeMargin: CGFloat = 22

    func show(store: WingmanStore, onOpenControlCenter: @escaping () -> Void) {
        store.pillVisible = true
        if let existing = panel {
            snap(
                window: existing,
                to: layoutState.edge,
                expanded: effectiveExpanded(store: store),
                hasConfirmation: store.pendingConfirmation != nil,
                animate: false
            )
            existing.orderFrontRegardless()
            return
        }

        let content = FloatingCabinPillView(
            store: store,
            layout: layoutState,
            onRequestFocus: { [weak self] in
                guard let self else { return }
                self.setExpanded(true, store: store, focusPanel: true)
            },
            onLayoutExpansionChanged: { [weak self] expanded in
                guard let self, let p = self.panel else { return }
                self.snap(window: p, to: self.layoutState.edge, expanded: expanded, hasConfirmation: store.pendingConfirmation != nil, animate: true)
            },
            onDragEnded: { [weak self] window in
                self?.snapToNearestEdge(window: window, store: store)
            },
            onDismiss: { [weak self] in
                self?.dismiss(store: store)
            },
            onOpenControlCenter: onOpenControlCenter
        )
        let hosting = NSHostingController(rootView: content)
        hosting.sizingOptions = []
        let initialExpanded = effectiveExpanded(store: store)
        let initialSize = targetSize(
            for: layoutState.edge,
            expanded: initialExpanded,
            hasConfirmation: store.pendingConfirmation != nil
        )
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
        snap(
            window: p,
            to: layoutState.edge,
            expanded: initialExpanded,
            hasConfirmation: store.pendingConfirmation != nil,
            animate: false
        )
        p.orderFrontRegardless()
    }

    func dismiss(store: WingmanStore) {
        layoutState.showQuickInput = false
        layoutState.isHovered = false
        layoutState.isExpanded = false
        layoutState.isInputFocused = false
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
        setExpanded(true, store: store, focusPanel: true)
        if layoutState.edge.isVertical {
            layoutState.showQuickInput = true
        }
    }

    private func setExpanded(_ expanded: Bool, store: WingmanStore, focusPanel: Bool) {
        layoutState.isExpanded = expanded
        if let p = panel {
            snap(
                window: p,
                to: layoutState.edge,
                expanded: expanded || effectiveExpanded(store: store),
                hasConfirmation: store.pendingConfirmation != nil,
                animate: true
            )
            if focusPanel {
                p.makeKeyAndOrderFront(nil)
            }
        }
    }

    private func effectiveExpanded(store: WingmanStore) -> Bool {
        layoutState.isExpanded
            || layoutState.isInputFocused
            || layoutState.showQuickInput
            || store.isStreaming
            || store.voiceActive
            || store.pendingConfirmation != nil
            || !store.inputText.trimmingCharacters(in: .whitespaces).isEmpty
    }

    private func targetSize(for edge: PillDockEdge, expanded: Bool, hasConfirmation: Bool) -> NSSize {
        if edge.isVertical {
            return expanded ? expandedVerticalSize : compactVerticalSize
        }
        var sz = expanded ? expandedHorizontalSize : compactHorizontalSize
        if expanded && hasConfirmation {
            sz.height += confirmationExtraHeight
        }
        return sz
    }

    private func snapToNearestEdge(window: NSWindow, store: WingmanStore) {
        let screen = window.screen ?? NSScreen.main
        guard let visible = screen?.visibleFrame else { return }

        let center = NSPoint(x: window.frame.midX, y: window.frame.midY)
        let candidates: [(PillDockEdge, CGFloat)] = [
            (.bottom, abs(center.y - visible.minY)),
            (.top, abs(visible.maxY - center.y)),
            (.left, abs(center.x - visible.minX)),
            (.right, abs(visible.maxX - center.x)),
        ]
        let nearest = candidates.min(by: { $0.1 < $1.1 })?.0 ?? .bottom
        layoutState.saveEdge(nearest)
        if !nearest.isVertical {
            layoutState.showQuickInput = false
        }
        snap(
            window: window,
            to: nearest,
            expanded: effectiveExpanded(store: store),
            hasConfirmation: store.pendingConfirmation != nil,
            animate: true
        )
    }

    private func snap(window: NSWindow, to edge: PillDockEdge, expanded: Bool, hasConfirmation: Bool, animate: Bool) {
        let screen = window.screen ?? NSScreen.main
        guard let visible = screen?.visibleFrame else { return }

        let size = targetSize(for: edge, expanded: expanded, hasConfirmation: hasConfirmation)
        let origin: NSPoint
        switch edge {
        case .bottom:
            origin = NSPoint(x: visible.midX - size.width / 2.0, y: visible.minY + edgeMargin)
        case .top:
            origin = NSPoint(x: visible.midX - size.width / 2.0, y: visible.maxY - size.height - edgeMargin)
        case .left:
            origin = NSPoint(x: visible.minX + edgeMargin, y: visible.midY - size.height / 2.0)
        case .right:
            origin = NSPoint(x: visible.maxX - size.width - edgeMargin, y: visible.midY - size.height / 2.0)
        }

        let targetFrame = NSRect(origin: origin, size: size)
        if animate {
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = expanded ? 0.22 : 0.14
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
    let onLayoutExpansionChanged: @MainActor (Bool) -> Void
    let onDragEnded: @MainActor (NSWindow) -> Void
    let onDismiss: () -> Void
    let onOpenControlCenter: () -> Void

    @FocusState private var fieldFocused: Bool
    @State private var hoverDwellTask: Task<Void, Never>?
    @State private var collapseTask: Task<Void, Never>?

    // Aligned with macOS spring-loading hover delay (`com.apple.springing.delay` = 0.5s).
    private let hoverExpandDelayMs: UInt64 = 550
    private let hoverCollapseGraceMs: UInt64 = 60

    private var shouldShowExpanded: Bool {
        layout.isExpanded
            || layout.isInputFocused
            || layout.showQuickInput
            || store.isStreaming
            || store.voiceActive
            || store.pendingConfirmation != nil
            || !store.inputText.trimmingCharacters(in: .whitespaces).isEmpty
    }

    var body: some View {
        Group {
            if layout.edge.isVertical {
                shouldShowExpanded ? AnyView(verticalExpandedPill) : AnyView(verticalCompactPill)
            } else {
                shouldShowExpanded ? AnyView(horizontalExpandedPill) : AnyView(horizontalCompactPill)
            }
        }
        .scaleEffect(layout.isHovered && !shouldShowExpanded ? 1.03 : 1.0)
        .animation(.spring(response: shouldShowExpanded ? 0.26 : 0.16, dampingFraction: 0.86), value: shouldShowExpanded)
        .animation(.easeOut(duration: 0.16), value: layout.isHovered)
        .onHover { hovering in
            handleHoverChange(hovering)
        }
        .onChange(of: fieldFocused) { _, focused in
            layout.isInputFocused = focused
        }
        .onChange(of: shouldShowExpanded) { _, expanded in
            onLayoutExpansionChanged(expanded)
        }
        .onChange(of: store.pendingConfirmation != nil) { _, _ in
            onLayoutExpansionChanged(shouldShowExpanded)
        }
        .frame(
            maxWidth: .infinity,
            maxHeight: .infinity,
            alignment: layout.edge == .top ? .top : (layout.edge == .bottom ? .bottom : .center)
        )
        .padding(6)
    }

    private func handleHoverChange(_ hovering: Bool) {
        layout.isHovered = hovering
        if hovering {
            collapseTask?.cancel()
            collapseTask = nil
            guard !layout.isExpanded else { return }
            hoverDwellTask?.cancel()
            hoverDwellTask = Task { @MainActor in
                try? await Task.sleep(for: .milliseconds(hoverExpandDelayMs))
                guard !Task.isCancelled, layout.isHovered else { return }
                layout.isExpanded = true
            }
        } else {
            hoverDwellTask?.cancel()
            hoverDwellTask = nil
            collapseTask?.cancel()
            collapseTask = Task { @MainActor in
                try? await Task.sleep(for: .milliseconds(hoverCollapseGraceMs))
                guard !Task.isCancelled, !layout.isHovered else { return }
                layout.isExpanded = false
            }
        }
    }

    // --- Compact Resting States ---

    private var horizontalCompactPill: some View {
        HStack(spacing: 10) {
            DragGripView(isVertical: false, onDragEnded: onDragEnded)
                .frame(width: 14, height: 22)
                .help("Drag to bottom, top, left, or right edge")

            statusOrb

            Text("Wingman")
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(.primary.opacity(layout.isHovered ? 0.95 : 0.78))

            micButton
        }
        .padding(.horizontal, 14)
        .frame(height: 46)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(
            Capsule().strokeBorder(.white.opacity(layout.isHovered ? 0.34 : 0.14), lineWidth: 1)
        )
        .contentShape(Capsule())
        .onTapGesture {
            layout.isExpanded = true
            onRequestFocus()
            fieldFocused = true
        }
    }

    private var verticalCompactPill: some View {
        VStack(spacing: 12) {
            DragGripView(isVertical: true, onDragEnded: onDragEnded)
                .frame(width: 22, height: 14)
                .help("Drag to snap to any screen edge")

            statusOrb
            micButton
        }
        .padding(.vertical, 14)
        .padding(.horizontal, 10)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(
            Capsule().strokeBorder(.white.opacity(layout.isHovered ? 0.34 : 0.14), lineWidth: 1)
        )
        .contentShape(Capsule())
        .onTapGesture {
            layout.isExpanded = true
            onRequestFocus()
        }
    }

    // --- Expanded Active States ---

    private var horizontalExpandedPill: some View {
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
                        .focused($fieldFocused)
                        .onSubmit { store.sendInput() }
                        .onTapGesture {
                            onRequestFocus()
                            fieldFocused = true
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
            .frame(height: 46)
            .background(.ultraThinMaterial, in: Capsule())
            .overlay(
                Capsule().strokeBorder(.white.opacity(0.24), lineWidth: 1)
            )
        }
    }

    private var verticalExpandedPill: some View {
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
                        .onSubmit { store.sendInput() }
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
            Capsule().strokeBorder(.white.opacity(0.24), lineWidth: 1)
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
