import AppKit
import SwiftUI

struct MenuBarPopoverView: View {
    @ObservedObject var vm: StudioViewModel
    let onOpenStudio: () -> Void
    let onStartDrillInStudio: () -> Void

    private var ledColor: Color {
        if vm.practicePhase == .recording { return StudioTheme.signal }
        if vm.practicePhase == .preparing { return StudioTheme.amber }
        guard let state = vm.effectiveDaemonState else { return .secondary }
        switch state {
        case "listening": return StudioTheme.sage
        case "paused_music", "paused_speaker": return StudioTheme.info
        case "practice": return StudioTheme.signal
        case "permission_denied", "no_mic": return StudioTheme.amber
        default: return .secondary
        }
    }

    private var shortStatusLabel: String {
        if vm.practicePhase == .recording { return "DRILL LIVE" }
        if vm.practicePhase == .preparing { return "STARTING" }
        if vm.practicePhase == .analyzing { return "ANALYZING" }
        guard let state = vm.effectiveDaemonState else { return "CONNECTING" }
        switch state {
        case "listening": return "24/7 LISTENING"
        case "paused_user": return "PAUSED"
        case "paused_music", "paused_speaker": return "AUTO-PAUSED"
        case "practice": return "PRACTICE"
        case "stopped": return "DAEMON OFF"
        case "permission_denied": return "MIC DENIED"
        case "no_mic": return "NO MIC"
        default: return state.uppercased()
        }
    }

    private var footerStatusText: String {
        guard let d = vm.snapshot?.daemon else {
            return "Connecting to daemon…"
        }
        return d.running ? "Daemon runs 24/7 even if quit" : "Recorder daemon stopped"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // 1. Header + Live Daemon Pill
            HStack(spacing: 8) {
                HStack(spacing: 4) {
                    Text("Speech Improver")
                        .font(StudioTheme.serif(14.5, weight: .medium))
                }
                Spacer()
                Button {
                    Task { await vm.toggleDaemonPause() }
                } label: {
                    HStack(spacing: 5) {
                        Circle()
                            .fill(ledColor)
                            .frame(width: 6, height: 6)
                            .shadow(color: ledColor.opacity(0.7), radius: 2.5)
                        Text(shortStatusLabel)
                            .font(StudioTheme.mono(9.5, weight: .medium))
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3.5)
                    .background(Color.primary.opacity(0.05))
                    .clipShape(Capsule())
                    .overlay(Capsule().stroke(StudioTheme.hairline, lineWidth: 1))
                }
                .buttonStyle(.plain)
                .disabled(vm.practicePhase != .idle || vm.isBusyAction)
                .help("Click to pause or resume 24/7 Mac recording")
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 11)

            Rectangle().fill(StudioTheme.hairline).frame(height: 1)

            // 2. Compact 3-Cell Telemetry Strip
            let kpis = vm.snapshot?.kpis
            let inbox = vm.snapshot?.daemon.pendingInboxChunks ?? 0
            HStack(spacing: 0) {
                MiniTapeCell(
                    label: "PACE",
                    value: (kpis?.avgWpm ?? 0) > 0 ? "\(Int(round(kpis!.avgWpm)))" : "—",
                    unit: (kpis?.avgWpm ?? 0) > 0 ? "wpm" : ""
                )
                Rectangle().fill(StudioTheme.hairline).frame(width: 1)
                MiniTapeCell(
                    label: "FILLERS",
                    value: (kpis?.utteranceCount ?? 0) > 0 ? String(format: "%.1f", kpis!.fillersPerMin) : "—",
                    unit: (kpis?.utteranceCount ?? 0) > 0 ? "/m" : ""
                )
                Rectangle().fill(StudioTheme.hairline).frame(width: 1)
                MiniTapeCell(
                    label: "INBOX",
                    value: "\(inbox)",
                    unit: inbox == 1 ? "clip" : "clips",
                    highlight: inbox > 0 ? StudioTheme.sage : nil
                )
            }
            .fixedSize(horizontal: false, vertical: true)
            .background(StudioTheme.secondaryBg)

            Rectangle().fill(StudioTheme.hairline).frame(height: 1)

            // 3. Compact Latest Neon Brief Line (if available)
            if let rev = vm.snapshot?.dailyAIReview {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 5) {
                        Image(systemName: "sparkles")
                            .font(.system(size: 9))
                            .foregroundStyle(StudioTheme.info)
                        Text(rev.aiCoaching.scoreLabel.uppercased())
                            .font(StudioTheme.mono(9, weight: .semibold))
                            .foregroundStyle(StudioTheme.info)
                    }
                    Text(rev.aiCoaching.executiveSummary)
                        .font(StudioTheme.serif(12.5, weight: .regular))
                        .foregroundStyle(.primary.opacity(0.9))
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)

                Rectangle().fill(StudioTheme.hairline).frame(height: 1)
            }

            // 4. Primary Actions
            VStack(spacing: 8) {
                Button {
                    onOpenStudio()
                } label: {
                    HStack {
                        Image(systemName: "macwindow")
                            .font(.system(size: 11, weight: .semibold))
                        Text("Open Studio")
                            .font(.system(size: 12.5, weight: .semibold))
                        Spacer()
                        Text("⌘O")
                            .font(StudioTheme.mono(10))
                            .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(Color.primary.opacity(0.08))
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                    .overlay(RoundedRectangle(cornerRadius: 6).stroke(StudioTheme.hairline, lineWidth: 1))
                }
                .buttonStyle(.plain)
                .keyboardShortcut("o", modifiers: .command)

                HStack(spacing: 6) {
                    Button {
                        Task { await vm.processInboxNow() }
                    } label: {
                        HStack(spacing: 4) {
                            if vm.busyActionKind == .processInbox {
                                ProgressView().controlSize(.mini)
                            } else {
                                Image(systemName: "waveform.badge.magnifyingglass")
                                    .font(.system(size: 10))
                            }
                            Text(inbox > 0 ? "Process (\(inbox))" : "Process")
                                .font(StudioTheme.mono(10, weight: .medium))
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                        .background(inbox > 0 ? StudioTheme.sageSoft : StudioTheme.secondaryBg)
                        .foregroundStyle(inbox > 0 ? StudioTheme.sage : .primary)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(StudioTheme.hairline, lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                    .disabled(vm.isBusyAction || vm.practicePhase != .idle || vm.isAnyAIWorkActive)

                    Button {
                        Task { await vm.syncPhoneNow() }
                    } label: {
                        HStack(spacing: 4) {
                            if vm.busyActionKind == .syncPhone {
                                ProgressView().controlSize(.mini)
                            } else {
                                Image(systemName: "iphone.and.arrow.forward")
                                    .font(.system(size: 10))
                            }
                            Text("Sync")
                                .font(StudioTheme.mono(10, weight: .medium))
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                        .background(StudioTheme.secondaryBg)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(StudioTheme.hairline, lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                    .disabled(vm.isBusyAction || vm.practicePhase != .idle)

                    Button {
                        onStartDrillInStudio()
                    } label: {
                        HStack(spacing: 4) {
                            Circle().fill(StudioTheme.signal).frame(width: 6, height: 6)
                            Text("Drill")
                                .font(StudioTheme.mono(10, weight: .medium))
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                        .background(StudioTheme.secondaryBg)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(StudioTheme.hairline, lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                    .disabled(vm.practicePhase != .idle || vm.isBusyAction || vm.isAnyAIWorkActive)
                }

                if let toast = vm.toastMessage {
                    Text(toast)
                        .font(StudioTheme.mono(9.5))
                        .foregroundStyle(vm.toastIsError ? StudioTheme.signal : StudioTheme.sage)
                        .lineLimit(2)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding(12)

            Rectangle().fill(StudioTheme.hairline).frame(height: 1)

            // 5. Quiet Footer
            HStack {
                Text(footerStatusText)
                    .font(StudioTheme.mono(9))
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Quit Menu Bar") {
                    NSApp.terminate(nil)
                }
                .buttonStyle(.plain)
                .font(StudioTheme.mono(9.5))
                .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(StudioTheme.secondaryBg)
        }
        .frame(width: 316)
        .background(StudioTheme.cardBg)
    }
}

private struct MiniTapeCell: View {
    let label: String
    let value: String
    let unit: String
    var highlight: Color? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(StudioTheme.mono(8.5, weight: .medium))
                .tracking(0.6)
                .foregroundStyle(.secondary)
            HStack(alignment: .firstTextBaseline, spacing: 2) {
                Text(value)
                    .font(StudioTheme.mono(15, weight: .semibold))
                    .foregroundStyle(highlight ?? .primary)
                if !unit.isEmpty {
                    Text(unit)
                        .font(StudioTheme.mono(9.5))
                        .foregroundStyle(.secondary)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }
}
