import AppKit
import SwiftUI

final class StudioAppDelegate: NSObject, NSApplicationDelegate {
    var onReopen: (() -> Void)?

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Live strictly in the top-right menu bar — never show a Dock icon
        NSApp.setActivationPolicy(.accessory)
        Task { @MainActor in
            StudioViewModel.shared.startLifecycle()
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        // Closing the Studio window hides it while keeping the Menu Bar app + 24/7 daemon alive
        return false
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if let onReopen {
            onReopen()
        } else {
            NSApp.activate(ignoringOtherApps: true)
            for win in NSApp.windows where win.identifier?.rawValue.hasPrefix("studio") == true || win.title.contains("Speech Improver") {
                if win.isMiniaturized {
                    win.deminiaturize(nil)
                }
                win.makeKeyAndOrderFront(nil)
            }
        }
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated {
            StudioViewModel.shared.shutdownCleanup()
        }
    }
}

@main
struct SpeechImproverApp: App {
    @NSApplicationDelegateAdaptor(StudioAppDelegate.self) private var appDelegate
    @ObservedObject private var vm = StudioViewModel.shared
    @Environment(\.openWindow) private var openWindow

    private func bringStudioToFront() {
        openWindow(id: "studio")
        NSApp.activate(ignoringOtherApps: true)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.08) {
            for win in NSApp.windows where win.identifier?.rawValue.hasPrefix("studio") == true || win.title.contains("Speech Improver") {
                if win.isMiniaturized {
                    win.deminiaturize(nil)
                }
                win.makeKeyAndOrderFront(nil)
            }
        }
    }

    private func wireReopenHandler() -> Bool {
        let opener = openWindow
        appDelegate.onReopen = {
            opener(id: "studio")
            NSApp.activate(ignoringOtherApps: true)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.08) {
                for win in NSApp.windows where win.identifier?.rawValue.hasPrefix("studio") == true || win.title.contains("Speech Improver") {
                    if win.isMiniaturized {
                        win.deminiaturize(nil)
                    }
                    win.makeKeyAndOrderFront(nil)
                }
            }
        }
        return true
    }

    private var menuBarSymbol: String {
        if vm.practicePhase == .recording || vm.practicePhase == .preparing {
            return "record.circle.fill"
        }
        if vm.practicePhase == .analyzing || vm.isCoachingDailyAI || vm.coachingAISessionId != nil {
            return "waveform.badge.magnifyingglass"
        }
        let state = vm.effectiveDaemonState
        if state == "permission_denied" || state == "no_mic" {
            return "exclamationmark.triangle"
        }
        if state == "paused_user" || state == "stopped" {
            return "waveform.slash"
        }
        return "waveform"
    }

    var body: some Scene {
        // Wire reopen handler eagerly during initial Scene graph construction (no .onAppear dependency)
        let _ = wireReopenHandler()

        // 1. Persistent Top-Right Menu Bar Studio (primary home — zero Dock icon)
        MenuBarExtra {
            MenuBarPopoverView(
                vm: vm,
                onOpenStudio: {
                    bringStudioToFront()
                },
                onStartDrillInStudio: {
                    bringStudioToFront()
                    Task { await vm.startPracticeDrill() }
                }
            )
            .onAppear {
                vm.setPopoverVisible(true)
            }
            .onDisappear {
                vm.setPopoverVisible(false)
            }
        } label: {
            Image(systemName: menuBarSymbol)
                .symbolRenderingMode(.hierarchical)
        }
        .menuBarExtraStyle(.window)

        // 2. Single-Instance Studio Window (opened on demand from Menu Bar; closing keeps app in Menu Bar)
        Window("Speech Improver · Studio", id: "studio") {
            StudioRootView(vm: vm)
                .frame(minWidth: 820, idealWidth: 980, minHeight: 640, idealHeight: 820)
                .onAppear {
                    vm.setStudioWindowVisible(true)
                }
                .onDisappear {
                    vm.setStudioWindowVisible(false)
                }
        }
        .windowStyle(.titleBar)
        .defaultSize(width: 980, height: 820)
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandMenu("Studio") {
                Button("Open Studio Window") {
                    bringStudioToFront()
                }
                .keyboardShortcut("o", modifiers: .command)

                Button("Refresh Dashboard") {
                    Task { await vm.refreshDashboard(showError: true) }
                }
                .keyboardShortcut("r", modifiers: .command)
                .disabled(vm.practicePhase != .idle || vm.isBusyAction)

                Button("Next Practice Prompt") {
                    vm.nextPrompt()
                }
                .keyboardShortcut("n", modifiers: .command)
                .disabled(vm.practicePhase != .idle)

                Button("Process Inbox Now") {
                    Task { await vm.processInboxNow() }
                }
                .keyboardShortcut("p", modifiers: [.command, .shift])
                .disabled(vm.practicePhase != .idle || vm.isBusyAction || vm.isAnyAIWorkActive)

                Divider()

                Button("Toggle Passive Recording") {
                    Task { await vm.toggleDaemonPause() }
                }
                .keyboardShortcut(".", modifiers: [.command, .shift])
                .disabled(vm.practicePhase != .idle || vm.isBusyAction)
            }
        }
    }
}
