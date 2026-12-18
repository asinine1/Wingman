import AppKit
import Carbon
import SwiftUI

@main
struct WingmanDesktopApp: App {
    @NSApplicationDelegateAdaptor(WingmanAppDelegate.self) private var appDelegate
    @State private var store = WingmanStore()

    var body: some Scene {
        Window("Wingman", id: "control-center") {
            ControlCenterView(store: store)
                .task {
                    appDelegate.configure(store: store)
                }
        }

        MenuBarExtra {
            Text("Wingman: \(store.connected ? store.residency : "Offline")")
            Divider()
            Button("Toggle Floating Cabin (\(store.cabinShortcut.displayLabel))") {
                appDelegate.toggleFloatingCabin()
            }
            Button("Open Control Center") {
                appDelegate.openControlCenter()
            }
            Divider()
            if store.residency == "DORMANT" {
                Button("Wake Session") { store.wakeSession() }
            } else {
                Button("Sleep (Dormant)") { store.sleepSession() }
            }
            Button(store.voiceActive ? "Stop Voice Mode" : "Start Voice Mode") {
                store.toggleVoice()
            }
            Button("Emergency Stop (P0)") { store.stopImmediately() }
            Divider()
            Button("Quit Wingman") { NSApplication.shared.terminate(nil) }
        } label: {
            Label(
                "Wingman",
                systemImage: store.residency == "ACTIVE" ? "waveform.circle.fill" : "waveform.circle"
            )
        }
    }
}

@MainActor
final class WingmanAppDelegate: NSObject, NSApplicationDelegate {
    private let floatingController = FloatingCabinWindowController()
    private var hotKeyRef: EventHotKeyRef?
    private var hotKeyHandlerInstalled = false
    private weak var store: WingmanStore?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
    }

    func configure(store: WingmanStore) {
        guard self.store == nil else { return }
        self.store = store
        store.onShortcutChanged = { [weak self] spec in
            self?.registerGlobalHotkey(spec: spec)
        }
        let repoHint = ProcessInfo.processInfo.environment["WINGMAN_REPO"]
        store.connectOrLaunch(repoPath: repoHint)
        floatingController.show(store: store) { [weak self] in
            self?.openControlCenter()
        }
        registerGlobalHotkey(spec: store.cabinShortcut)
    }

    func toggleFloatingCabin() {
        guard let store else { return }
        floatingController.toggle(store: store) { [weak self] in
            self?.openControlCenter()
        }
    }

    func focusFloatingCabin() {
        guard let store else { return }
        floatingController.focusInput(store: store) { [weak self] in
            self?.openControlCenter()
        }
    }

    func openControlCenter() {
        NSApp.activate(ignoringOtherApps: true)
        for window in NSApp.windows where !(window is NSPanel) {
            window.makeKeyAndOrderFront(nil)
            return
        }
    }

    private func registerGlobalHotkey(spec: ShortcutSpec) {
        if let existing = hotKeyRef {
            UnregisterEventHotKey(existing)
            hotKeyRef = nil
        }

        if !hotKeyHandlerInstalled {
            var eventSpec = EventTypeSpec(
                eventClass: OSType(kEventClassKeyboard),
                eventKind: UInt32(kEventHotKeyPressed)
            )
            let userData = Unmanaged.passUnretained(self).toOpaque()
            InstallEventHandler(
                GetApplicationEventTarget(),
                { _, _, userData in
                    guard let userData else { return noErr }
                    let delegate = Unmanaged<WingmanAppDelegate>.fromOpaque(userData).takeUnretainedValue()
                    Task { @MainActor in
                        delegate.focusFloatingCabin()
                    }
                    return noErr
                },
                1,
                &eventSpec,
                userData,
                nil
            )
            hotKeyHandlerInstalled = true
        }

        let hotKeyId = EventHotKeyID(signature: 0x574D4E31, id: 1) // 'WMN1'
        RegisterEventHotKey(
            spec.keyCode,
            spec.carbonModifiers,
            hotKeyId,
            GetApplicationEventTarget(),
            0,
            &hotKeyRef
        )
    }
}
