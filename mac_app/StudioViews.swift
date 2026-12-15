import SwiftUI

struct StudioRootView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        ZStack(alignment: .bottom) {
            StudioTheme.windowBg.ignoresSafeArea()

            ScrollView {
                VStack(spacing: 0) {
                    TopStudioBar(vm: vm)
                    HairlineDivider()
                    StatTapeView(kpis: vm.snapshot?.kpis, pendingInbox: vm.snapshot?.daemon.pendingInboxChunks ?? 0)
                    HairlineDivider()

                    let hasPassiveData = !(vm.snapshot?.recentUtterances.isEmpty ?? true)
                        || vm.snapshot?.kpis.window == "today"
                        || vm.snapshot?.kpis.window == "7d"
                    if vm.snapshot?.dailyAIReview != nil || hasPassiveData || vm.isCoachingDailyAI {
                        DailyNeonBriefBand(
                            review: vm.snapshot?.dailyAIReview,
                            memory: vm.snapshot?.speakerMemory,
                            isExpanded: $vm.showDailyBriefDetails,
                            isAnalyzing: vm.isCoachingDailyAI,
                            aiCoachReady: vm.snapshot?.aiCoach?.ready ?? false,
                            isBusyOtherAI: vm.isAnyAIWorkActive || vm.isBusyAction || vm.practicePhase != .idle,
                            onRunDailyNeon: { vm.launchDailyAICoaching() }
                        )
                        HairlineDivider()
                    }

                    PracticeDeckView(vm: vm)
                    HairlineDivider()

                    if let session = vm.selectedSession, vm.practicePhase != .recording {
                        SessionReviewBand(
                            session: session,
                            allSessions: vm.snapshot?.practiceSessions ?? [],
                            selectedId: Binding(
                                get: { session.id },
                                set: { vm.selectedSessionId = $0 }
                            ),
                            viewMode: $vm.coachingViewMode,
                            isExpanded: $vm.showSessionReviewDetails,
                            isAnalyzingAI: vm.coachingAISessionId == session.id,
                            isAnyAICoachingActive: vm.isAnyAIWorkActive || vm.isBusyAction || vm.practicePhase != .idle,
                            aiCoachReady: vm.snapshot?.aiCoach?.ready ?? false,
                            onRunAICoach: { vm.launchPracticeAICoaching(for: session.id) },
                            onCopyGemini: { Task { await vm.copyGeminiPrompt(for: session) } }
                        )
                        HairlineDivider()
                    }

                    EditorialLedgerView(
                        saying: vm.snapshot?.saying,
                        notSaying: vm.snapshot?.notSaying ?? []
                    )
                    HairlineDivider()

                    TrendBandView(
                        days: vm.snapshot?.trend7d ?? [],
                        metric: $vm.selectedTrendMetric
                    )

                    if let utts = vm.snapshot?.recentUtterances, !utts.isEmpty {
                        HairlineDivider()
                        RecentUtterancesDrawer(
                            utterances: utts,
                            isExpanded: $vm.showRecentUtterances
                        )
                    }
                }
                .background(StudioTheme.cardBg)
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(StudioTheme.hairline, lineWidth: 1)
                )
                .padding(16)
            }

            if let toast = vm.toastMessage {
                ToastBanner(message: toast, isError: vm.toastIsError) {
                    vm.toastMessage = nil
                }
                .padding(.bottom, 18)
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }
        }
        .animation(.easeOut(duration: 0.2), value: vm.toastMessage)
        .sheet(isPresented: $vm.showCustomTopicSheet) {
            CustomDrillSheet(initialDrill: vm.activeDrill) { title, goal, mins, watch in
                vm.applyCustomDrill(title: title, goal: goal, targetMinutes: mins, watchlistText: watch)
            }
        }
    }
}

private struct HairlineDivider: View {
    var vertical: Bool = false
    var body: some View {
        if vertical {
            Rectangle().fill(StudioTheme.hairline).frame(width: 1)
        } else {
            Rectangle().fill(StudioTheme.hairline).frame(height: 1)
        }
    }
}

// MARK: - 1. Quiet Window Topbar + Hardware Pill

private struct TopStudioBar: View {
    @ObservedObject var vm: StudioViewModel

    private var ledColor: Color {
        if vm.practicePhase == .recording { return StudioTheme.signal }
        guard let state = vm.snapshot?.daemon.state else { return .secondary }
        switch state {
        case "listening": return StudioTheme.sage
        case "paused_music", "paused_speaker": return StudioTheme.info
        case "practice": return StudioTheme.signal
        case "permission_denied", "no_mic": return StudioTheme.amber
        default: return .secondary
        }
    }

    private var pillLabel: String {
        if vm.practicePhase == .recording { return "PRACTICE · BUILT-IN MIC LIVE" }
        if vm.practicePhase == .analyzing {
            let engine = vm.snapshot?.daemon.asrBackend == "whisper" ? "WHISPER" : "PARAKEET-TDT-V3"
            return "\(engine) · ANALYZING"
        }
        return vm.snapshot?.daemon.label ?? "CONNECTING..."
    }

    var body: some View {
        HStack(spacing: 12) {
            HStack(spacing: 5) {
                Text("Speech Improver")
                    .font(StudioTheme.serif(16, weight: .medium))
                Text("· Studio")
                    .font(StudioTheme.serif(16, weight: .regular))
                    .italic()
                    .foregroundStyle(.secondary)
            }

            Spacer(minLength: 8)

            if vm.isBusyAction {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text(vm.busyLabel)
                        .font(StudioTheme.mono(10.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }

            let inboxCount = vm.snapshot?.daemon.pendingInboxChunks ?? 0
            Button {
                Task { await vm.processInboxNow() }
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "waveform.badge.magnifyingglass")
                        .font(.system(size: 10.5))
                    Text(inboxCount > 0 ? "Process Inbox (\(inboxCount))" : "Process")
                        .font(StudioTheme.mono(10.5, weight: .medium))
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 5)
                .background(inboxCount > 0 ? StudioTheme.sageSoft : Color.clear)
                .foregroundStyle(inboxCount > 0 ? StudioTheme.sage : .primary)
                .clipShape(Capsule())
                .overlay(Capsule().stroke(inboxCount > 0 ? StudioTheme.sage.opacity(0.45) : StudioTheme.hairline, lineWidth: 1))
            }
            .buttonStyle(.plain)
            .disabled(vm.isBusyAction || vm.practicePhase != .idle || vm.isAnyAIWorkActive)
            .help("Deduplicate, verify your voiceprint, and transcribe pending inbox chunks now")

            Button {
                Task { await vm.syncPhoneNow() }
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "iphone.and.arrow.forward")
                        .font(.system(size: 10.5))
                    Text("Sync Phone")
                        .font(StudioTheme.mono(10.5))
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 5)
                .clipShape(Capsule())
                .overlay(Capsule().stroke(StudioTheme.hairline, lineWidth: 1))
            }
            .buttonStyle(.plain)
            .disabled(vm.isBusyAction || vm.practicePhase != .idle)
            .help("Pull new pocket chunks from your Nothing CMF Phone via ADB/DriveSync")

            Button {
                Task { await vm.toggleDaemonPause() }
            } label: {
                HStack(spacing: 7) {
                    Circle()
                        .fill(ledColor)
                        .frame(width: 6.5, height: 6.5)
                        .shadow(color: ledColor.opacity(0.75), radius: 3)
                    Text(pillLabel)
                        .font(StudioTheme.mono(10.5, weight: .medium))
                        .tracking(0.3)
                }
                .padding(.horizontal, 11)
                .padding(.vertical, 5)
                .background(Color.primary.opacity(0.03))
                .clipShape(Capsule())
                .overlay(Capsule().stroke(StudioTheme.hairline, lineWidth: 1))
            }
            .buttonStyle(.plain)
            .disabled(vm.practicePhase != .idle || vm.isBusyAction)
            .help("Click to pause or resume passive background Mac recording")
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
    }
}

// MARK: - 2. Horizontal Stat Tape

private struct StatTapeView: View {
    let kpis: KPIStats?
    let pendingInbox: Int

    private var windowTitle: String {
        switch kpis?.window {
        case "today": return "VERIFIED TODAY"
        case "7d": return "VERIFIED (7D)"
        case "practice": return "PRACTICE (7D)"
        default: return "VERIFIED TODAY"
        }
    }

    var body: some View {
        HStack(spacing: 0) {
            TapeCell(
                kicker: windowTitle,
                value: kpis.map { $0.verifiedMinutes > 0 ? String(format: "%.1f", $0.verifiedMinutes) : "0" } ?? "—",
                unit: kpis != nil ? "min" : "",
                note: verifiedSubnote,
                noteColor: pendingInbox > 0 && (kpis?.todayVerifiedMinutes ?? 0) == 0 ? StudioTheme.sage : StudioTheme.muted
            )
            HairlineDivider(vertical: true)

            TapeCell(
                kicker: "SPEAKING PACE",
                value: (kpis?.avgWpm ?? 0) > 0 ? String(format: "%.0f", kpis!.avgWpm) : "—",
                unit: (kpis?.avgWpm ?? 0) > 0 ? "wpm" : "",
                note: paceNote,
                noteColor: paceColor
            )
            HairlineDivider(vertical: true)

            TapeCell(
                kicker: "FILLERS",
                value: (kpis?.utteranceCount ?? 0) > 0 ? String(format: "%.1f", kpis!.fillersPerMin) : "—",
                unit: (kpis?.utteranceCount ?? 0) > 0 ? "/min" : "",
                note: fillerDeltaNote,
                noteColor: fillerDeltaColor
            )
            HairlineDivider(vertical: true)

            TapeCell(
                kicker: "HEDGES",
                value: (kpis?.utteranceCount ?? 0) > 0 ? String(format: "%.1f", kpis!.hedgesPerMin) : "—",
                unit: (kpis?.utteranceCount ?? 0) > 0 ? "/min" : "",
                note: hedgeNote,
                noteColor: StudioTheme.muted
            )
            HairlineDivider(vertical: true)

            TapeCell(
                kicker: "ENDINGS",
                value: kpis?.endingConvictionPct.map { String(format: "%.0f", $0) } ?? "—",
                unit: kpis?.endingConvictionPct != nil ? "%" : "",
                note: endingsNote,
                noteColor: (kpis?.trailingOffPct ?? 0) >= 20 ? StudioTheme.signal : StudioTheme.muted
            )
        }
        .fixedSize(horizontal: false, vertical: true)
        .background(StudioTheme.secondaryBg)
    }

    private var verifiedSubnote: String {
        guard let k = kpis else { return "Loading..." }
        if k.window == "empty" {
            return pendingInbox > 0 ? "\(pendingInbox) inbox clips ready" : "Listening in background"
        }
        if k.window == "practice" {
            return "\(k.utteranceCount) drill\(k.utteranceCount == 1 ? "" : "s") logged"
        }
        return String(format: "Mac %.0fm · Phone %.0fm", k.macMinutes, k.phoneMinutes)
    }

    private var paceNote: String {
        guard let wpm = kpis?.avgWpm, wpm > 0 else { return "Target 135–165" }
        if wpm >= 135 && wpm <= 165 { return "In target 135–165" }
        if wpm > 165 { return "Fast · slow at commas" }
        return "Measured · <135"
    }

    private var paceColor: Color {
        guard let wpm = kpis?.avgWpm, wpm > 0 else { return StudioTheme.muted }
        return (wpm >= 135 && wpm <= 165) ? StudioTheme.sage : StudioTheme.signal
    }

    private var fillerDeltaNote: String {
        guard let k = kpis, k.utteranceCount > 0 else { return "Goal < 2.5/min" }
        if let d = k.fillersDeltaPct {
            let sign = d > 0 ? "+" : ""
            return "\(sign)\(Int(round(d)))% vs last wk"
        }
        return k.fillersPerMin <= 2.5 ? "Clean baseline" : "Goal < 2.5/min"
    }

    private var fillerDeltaColor: Color {
        if let d = kpis?.fillersDeltaPct {
            return d <= 0 ? StudioTheme.sage : StudioTheme.signal
        }
        guard let k = kpis, k.utteranceCount > 0 else { return StudioTheme.muted }
        return k.fillersPerMin <= 2.5 ? StudioTheme.sage : StudioTheme.signal
    }

    private var hedgeNote: String {
        guard let top = kpis?.topHedges, !top.isEmpty else { return "kind of · maybe" }
        return top.joined(separator: " · ")
    }

    private var endingsNote: String {
        guard let k = kpis, k.endingConvictionPct != nil else { return "Vocal projection" }
        if k.trailingOffPct <= 0 { return "0% trailing off" }
        return "\(Int(round(k.trailingOffPct)))% trailing off"
    }
}

private struct TapeCell: View {
    let kicker: String
    let value: String
    let unit: String
    let note: String
    let noteColor: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(kicker)
                .font(StudioTheme.mono(9.5, weight: .medium))
                .tracking(0.8)
                .foregroundStyle(.secondary)
                .lineLimit(1)

            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text(value)
                    .font(StudioTheme.mono(20, weight: .medium))
                if !unit.isEmpty {
                    Text(unit)
                        .font(StudioTheme.mono(10.5))
                        .foregroundStyle(.secondary)
                }
            }

            Text(note)
                .font(StudioTheme.mono(10.5))
                .foregroundStyle(noteColor)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
    }
}

// MARK: - 3. Focused Practice Studio (63 / 37 Asymmetric Split)

private struct PracticeDeckView: View {
    @ObservedObject var vm: StudioViewModel

    private func formatClock(_ totalSec: Int) -> String {
        let m = totalSec / 60
        let s = totalSec % 60
        return String(format: "%02d:%02d", m, s)
    }

    private var targetClock: String {
        let mins = Int(round(vm.activeDrill.targetMinutes))
        return String(format: "%02d:00", mins)
    }

    private var clockSubNote: String {
        switch vm.practicePhase {
        case .idle: return "/ \(targetClock) · ready"
        case .preparing: return "/ \(targetClock) · pausing daemon..."
        case .recording: return "/ \(targetClock) · live capture"
        case .analyzing: return "/ \(targetClock) · analyzing verbatim..."
        }
    }

    var body: some View {
        HStack(alignment: .top, spacing: 0) {
            // Left Main Deck (~63%)
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    HStack(spacing: 6) {
                        let cleanCat = vm.activeDrill.category.replacingOccurrences(of: "_", with: " ").uppercased()
                        Text("DAILY FOCUSED DRILL · \(cleanCat) · \(Int(round(vm.activeDrill.targetMinutes))) MIN")
                            .font(StudioTheme.mono(10, weight: .medium))
                            .tracking(0.9)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        if vm.activeDrill.source == "ai" {
                            Text("NEON AI")
                                .font(StudioTheme.mono(9, weight: .semibold))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1.5)
                                .background(StudioTheme.info.opacity(0.16))
                                .foregroundStyle(StudioTheme.info)
                                .clipShape(RoundedRectangle(cornerRadius: 3))
                        }
                    }
                    Spacer()
                    HStack(spacing: 12) {
                        if vm.snapshot?.aiCoach?.ready == true {
                            Button {
                                Task { await vm.refreshAIDrills() }
                            } label: {
                                HStack(spacing: 4) {
                                    if vm.isRefreshingDrills {
                                        ProgressView().controlSize(.mini)
                                    }
                                    Text(vm.isRefreshingDrills ? "tailoring..." : "ai drills")
                                }
                            }
                            .buttonStyle(.plain)
                            .font(StudioTheme.mono(10.5))
                            .foregroundStyle(StudioTheme.info)
                            .underline()
                            .disabled(vm.practicePhase != .idle || vm.isRefreshingDrills || vm.isBusyAction || vm.coachingAISessionId != nil || vm.isCoachingDailyAI)
                            .help("Ask Gemini 4 Neon to generate fresh drills tailored to your recent speech and memory")
                        }

                        Button("custom topic") {
                            vm.showCustomTopicSheet = true
                        }
                        .buttonStyle(.plain)
                        .font(StudioTheme.mono(10.5))
                        .foregroundStyle(.secondary)
                        .underline()
                        .disabled(vm.practicePhase != .idle)

                        Button("next prompt") {
                            vm.nextPrompt()
                        }
                        .buttonStyle(.plain)
                        .font(StudioTheme.mono(10.5))
                        .foregroundStyle(.secondary)
                        .underline()
                        .disabled(vm.practicePhase != .idle)
                    }
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text(vm.activeDrill.title)
                        .font(StudioTheme.serif(22, weight: .medium))
                        .fixedSize(horizontal: false, vertical: true)
                        .lineSpacing(2)

                    Text(vm.activeDrill.goal)
                        .font(.system(size: 12.5))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                Spacer(minLength: 6)

                HairlineDivider()

                // Recorder strip: precision monospace clock + 20-segment VU meter + Start / ✓ Done buttons
                HStack(alignment: .bottom, spacing: 14) {
                    VStack(alignment: .leading, spacing: 7) {
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Text(formatClock(vm.elapsedSeconds))
                                .font(StudioTheme.mono(32, weight: .light))
                                .foregroundStyle(vm.practicePhase == .recording ? StudioTheme.signal : .primary)
                            Text(clockSubNote)
                                .font(StudioTheme.mono(11))
                                .foregroundStyle(.secondary)
                        }

                        AcousticVUMeter(level: vm.micLevel, active: vm.practicePhase == .recording)
                    }

                    Spacer(minLength: 8)

                    HStack(spacing: 8) {
                        if vm.practicePhase == .recording {
                            Button {
                                vm.cancelPracticeDrill()
                            } label: {
                                Text("Cancel")
                                    .font(.system(size: 12, weight: .medium))
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 8)
                                    .background(StudioTheme.secondaryBg)
                                    .clipShape(RoundedRectangle(cornerRadius: 7))
                                    .overlay(RoundedRectangle(cornerRadius: 7).stroke(StudioTheme.hairline, lineWidth: 1))
                            }
                            .buttonStyle(.plain)
                        } else {
                            Button {
                                Task { await vm.startPracticeDrill() }
                            } label: {
                                HStack(spacing: 7) {
                                    Circle()
                                        .fill(StudioTheme.signal)
                                        .frame(width: 7.5, height: 7.5)
                                    Text(vm.practicePhase == .preparing ? "Starting..." : "Start Drill")
                                        .font(.system(size: 12, weight: .semibold))
                                }
                                .padding(.horizontal, 13)
                                .padding(.vertical, 8)
                                .background(StudioTheme.secondaryBg)
                                .clipShape(RoundedRectangle(cornerRadius: 7))
                                .overlay(RoundedRectangle(cornerRadius: 7).stroke(StudioTheme.hairline, lineWidth: 1))
                            }
                            .buttonStyle(.plain)
                            .disabled(vm.practicePhase != .idle || vm.isBusyAction || vm.isAnyAIWorkActive)
                        }

                        Button {
                            Task { await vm.finishAndReviewDrill() }
                        } label: {
                            HStack(spacing: 6) {
                                if vm.practicePhase == .analyzing {
                                    ProgressView()
                                        .controlSize(.small)
                                        .colorInvert()
                                        .brightness(1)
                                    Text("Analyzing...")
                                        .font(.system(size: 12, weight: .semibold))
                                } else {
                                    Image(systemName: "checkmark")
                                        .font(.system(size: 11, weight: .bold))
                                    Text("Done & Review")
                                        .font(.system(size: 12, weight: .semibold))
                                }
                            }
                            .foregroundStyle(.white)
                            .padding(.horizontal, 15)
                            .padding(.vertical, 8)
                            .background(
                                (vm.practicePhase == .recording || vm.practicePhase == .analyzing)
                                    ? StudioTheme.sage
                                    : StudioTheme.sage.opacity(0.45)
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 7))
                        }
                        .buttonStyle(.plain)
                        .disabled(vm.practicePhase != .recording || vm.elapsedSeconds < 1)
                        .help("Stop drill, resume passive daemon, and run Parakeet-TDT-v3 verbatim coaching")
                    }
                }
                .padding(.top, 2)
            }
            .padding(.horizontal, 24)
            .padding(.vertical, 20)
            .frame(maxWidth: .infinity, alignment: .leading)

            HairlineDivider(vertical: true)

            // Right Guardrail Rail (~37%)
            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 6) {
                    Text("WATCHLIST FOR THIS SESSION")
                        .font(StudioTheme.mono(9.5, weight: .medium))
                        .tracking(0.8)
                        .foregroundStyle(.secondary)

                    WrappingPillRow(words: vm.activeDrill.watchlist)
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("SUBCONSCIOUS CUES")
                        .font(StudioTheme.mono(9.5, weight: .medium))
                        .tracking(0.8)
                        .foregroundStyle(.secondary)

                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(Array(vm.activeDrill.cues.enumerated()), id: \.offset) { idx, cue in
                            HStack(alignment: .firstTextBaseline, spacing: 8) {
                                Text(String(format: "%02d", idx + 1))
                                    .font(StudioTheme.mono(10))
                                    .foregroundStyle(.secondary)
                                Text(cue)
                                    .font(.system(size: 12))
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                }

                Spacer(minLength: 6)

                HairlineDivider()

                VStack(alignment: .leading, spacing: 2) {
                    Text("CAPTURE: Built-in Mac Mic (AirPods blocked)")
                    Text("PASSIVE DAEMON: Auto-pauses during drill")
                    Text("ENGINE: \(vm.snapshot?.daemon.asrBackend == "whisper" ? "Whisper-large-v3-turbo" : "Parakeet-TDT-v3") (verbatim)")
                    if let ai = vm.snapshot?.aiCoach, ai.ready {
                        Text("AI COACH: Gemini 4 Neon (\(ai.sessionsLearned) learned)")
                            .foregroundStyle(StudioTheme.info)
                    }
                }
                .font(StudioTheme.mono(9.5))
                .foregroundStyle(.secondary)
                .lineSpacing(2)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 20)
            .frame(width: 310, alignment: .leading)
            .background(StudioTheme.secondaryBg)
        }
        .fixedSize(horizontal: false, vertical: true)
    }
}

private struct AcousticVUMeter: View {
    let level: Float
    let active: Bool
    private let segments = 20

    var body: some View {
        let litCount = active ? Int(round(Double(level) * Double(segments))) : 0
        HStack(spacing: 3) {
            ForEach(0..<segments, id: \.self) { idx in
                let isLit = idx < litCount
                let isHot = isLit && idx >= 15
                RoundedRectangle(cornerRadius: 1)
                    .fill(
                        isHot
                            ? StudioTheme.signal
                            : (isLit ? Color.primary.opacity(0.85) : StudioTheme.hairline)
                    )
                    .frame(width: 6, height: isHot ? 9 : (isLit ? 7 : 4))
                    .animation(.linear(duration: 0.06), value: litCount)
            }
        }
        .frame(height: 10)
    }
}

private struct FlowLayout: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxW = proposal.width ?? .infinity
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowH: CGFloat = 0
        var usedW: CGFloat = 0

        for sub in subviews {
            let sz = sub.sizeThatFits(.unspecified)
            if x > 0 && x + sz.width > maxW {
                x = 0
                y += rowH + spacing
                rowH = 0
            }
            usedW = max(usedW, x + sz.width)
            rowH = max(rowH, sz.height)
            x += sz.width + spacing
        }
        return CGSize(width: min(maxW, usedW), height: y + rowH)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX
        var y = bounds.minY
        var rowH: CGFloat = 0
        for sub in subviews {
            let sz = sub.sizeThatFits(.unspecified)
            if x > bounds.minX && x + sz.width > bounds.maxX {
                x = bounds.minX
                y += rowH + spacing
                rowH = 0
            }
            sub.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(sz))
            rowH = max(rowH, sz.height)
            x += sz.width + spacing
        }
    }
}

private struct WrappingPillRow: View {
    let words: [String]
    var body: some View {
        FlowLayout(spacing: 6) {
            ForEach(Array(words.enumerated()), id: \.offset) { _, word in
                Text(word)
                    .font(StudioTheme.serif(13.5, weight: .regular))
                    .italic()
                    .foregroundStyle(StudioTheme.signal)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 2)
                    .background(StudioTheme.signalSoft)
                    .clipShape(RoundedRectangle(cornerRadius: 4))
            }
        }
    }
}

// MARK: - 4. Post-Session Editorial Proof Band

private struct SessionReviewBand: View {
    let session: PracticeSession
    let allSessions: [PracticeSession]
    @Binding var selectedId: Int
    @Binding var viewMode: CoachingViewMode
    @Binding var isExpanded: Bool
    let isAnalyzingAI: Bool
    let isAnyAICoachingActive: Bool
    let aiCoachReady: Bool
    let onRunAICoach: () -> Void
    let onCopyGemini: () -> Void

    private var showingAI: Bool {
        viewMode == .ai && session.aiCoaching != nil
    }

    private var effectiveMode: CoachingViewMode {
        showingAI ? .ai : .deterministic
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            HStack(alignment: .center, spacing: 10) {
                HStack(spacing: 6) {
                    Text("✓ DRILL FEEDBACK")
                        .font(StudioTheme.mono(10.5, weight: .semibold))
                        .tracking(0.8)
                        .foregroundStyle(StudioTheme.sage)

                    let badge = showingAI ? (session.aiCoaching?.scoreLabel ?? session.coaching.scoreLabel) : session.coaching.scoreLabel
                    Text(badge.uppercased())
                        .font(StudioTheme.mono(9.5, weight: .semibold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(showingAI ? StudioTheme.info.opacity(0.16) : StudioTheme.sageSoft)
                        .foregroundStyle(showingAI ? StudioTheme.info : StudioTheme.sage)
                        .clipShape(RoundedRectangle(cornerRadius: 4))

                    if isAnalyzingAI {
                        HStack(spacing: 5) {
                            ProgressView().controlSize(.mini)
                            Text("Neon analyzing...")
                                .font(StudioTheme.mono(9.5))
                                .foregroundStyle(StudioTheme.info)
                        }
                    }
                }

                Spacer()

                HStack(spacing: 12) {
                    StatInline(value: String(format: "%.0f", session.wpm), label: "wpm")
                    StatInline(value: String(format: "%.1f", session.fillersPerMin), label: "fillers/m")
                    StatInline(value: "\(session.deliberatePauseCount)", label: "pauses")
                }

                if allSessions.count > 1 {
                    Picker("", selection: $selectedId) {
                        ForEach(allSessions) { s in
                            Text("\(s.localDate) · \(s.topicTitle.prefix(20))")
                                .tag(s.id)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .frame(maxWidth: 165)
                }

                Button {
                    withAnimation(.easeInOut(duration: 0.16)) { isExpanded.toggle() }
                } label: {
                    HStack(spacing: 3) {
                        Text(isExpanded ? "Less" : "Details")
                            .font(StudioTheme.mono(10))
                        Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                            .font(.system(size: 8.5, weight: .semibold))
                    }
                    .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
            }

            // Highlighted Verbatim Quote Block
            HStack(spacing: 0) {
                Rectangle()
                    .fill(StudioTheme.hairline)
                    .frame(width: 2.5)
                VerbatimProofText(spans: session.annotations, fallbackText: session.text)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .background(StudioTheme.secondaryBg)
            .clipShape(RoundedRectangle(cornerRadius: 6))

            // Mode switcher + watchlist status
            HStack(spacing: 12) {
                HStack(spacing: 4) {
                    ForEach(CoachingViewMode.allCases) { mode in
                        let isAvailable = (mode == .deterministic) || (session.aiCoaching != nil)
                        let isSelected = (effectiveMode == mode)
                        Button(mode.rawValue) {
                            viewMode = mode
                        }
                        .buttonStyle(.plain)
                        .font(StudioTheme.mono(9.5, weight: isSelected ? .semibold : .regular))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(isSelected ? Color.primary.opacity(0.08) : Color.clear)
                        .foregroundStyle(
                            !isAvailable
                                ? Color.secondary.opacity(0.55)
                                : (mode == .ai ? StudioTheme.info : .primary)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 4))
                        .disabled(!isAvailable)
                    }
                }

                Spacer()

                if !session.watchlistHits.isEmpty {
                    let hitText = session.watchlistHits
                        .sorted { $0.value > $1.value }
                        .map { "“\($0.key)”×\($0.value)" }
                        .joined(separator: " ")
                    Text("SLIPS: \(hitText)")
                        .font(StudioTheme.mono(10, weight: .medium))
                        .foregroundStyle(StudioTheme.signal)
                } else if !session.watchlist.isEmpty {
                    Text("WATCHLIST: CLEAN")
                        .font(StudioTheme.mono(10, weight: .medium))
                        .foregroundStyle(StudioTheme.sage)
                }

                if aiCoachReady && session.aiCoaching == nil && !isAnalyzingAI {
                    Button(action: onRunAICoach) {
                        HStack(spacing: 4) {
                            Image(systemName: "sparkles").font(.system(size: 9.5))
                            Text("Coach w/ Neon").font(StudioTheme.mono(10, weight: .medium))
                        }
                        .foregroundStyle(StudioTheme.info)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(StudioTheme.info.opacity(0.12))
                        .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .disabled(isAnyAICoachingActive)
                }
            }

            if let ai = session.aiCoaching, viewMode == .ai {
                // Compact primary view: 1-line summary + top rewrite + top Keep/Fix
                Text(ai.executiveSummary)
                    .font(StudioTheme.serif(14.5, weight: .regular))
                    .lineLimit(isExpanded ? nil : 2)
                    .fixedSize(horizontal: false, vertical: true)

                if let firstRewrite = ai.rewrites.first {
                    RewriteCompareBlock(
                        before: firstRewrite.before,
                        after: firstRewrite.after,
                        why: isExpanded ? firstRewrite.why : nil,
                        accentColor: StudioTheme.info,
                        compact: !isExpanded
                    )
                }

                if !isExpanded {
                    HStack(alignment: .top, spacing: 18) {
                        if let win = ai.wins.first {
                            CompactCueLine(prefix: "KEEP", color: StudioTheme.sage, text: win)
                        }
                        if let fix = ai.fixes.first {
                            CompactCueLine(prefix: "FIX", color: StudioTheme.signal, text: fix)
                        }
                    }
                } else {
                    if let diag = ai.diagnosis {
                        HStack(alignment: .top, spacing: 12) {
                            DiagnosisPill(title: "STRUCTURE", text: diag.structure)
                            DiagnosisPill(title: "DELIVERY", text: diag.delivery)
                            DiagnosisPill(title: "PATTERN", text: diag.hiddenPattern)
                        }
                    }
                    if ai.rewrites.count > 1 {
                        ForEach(Array(ai.rewrites.dropFirst().enumerated()), id: \.offset) { _, rw in
                            RewriteCompareBlock(
                                before: rw.before,
                                after: rw.after,
                                why: rw.why,
                                accentColor: StudioTheme.info,
                                compact: false
                            )
                        }
                    }
                    HStack(alignment: .top, spacing: 20) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("KEEP").font(StudioTheme.mono(9.5, weight: .medium)).foregroundStyle(StudioTheme.sage)
                            ForEach(Array(ai.wins.enumerated()), id: \.offset) { _, w in
                                Text("• \(w)")
                                    .font(.system(size: 12))
                                    .foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)

                        VStack(alignment: .leading, spacing: 3) {
                            Text("FIX NEXT").font(StudioTheme.mono(9.5, weight: .medium)).foregroundStyle(StudioTheme.signal)
                            ForEach(Array(ai.fixes.enumerated()), id: \.offset) { _, f in
                                Text("• \(f)")
                                    .font(.system(size: 12))
                                    .foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)

                        Button(action: onCopyGemini) {
                            HStack(spacing: 4) {
                                Image(systemName: "doc.on.clipboard").font(.system(size: 10))
                                Text("Prompt").font(StudioTheme.mono(10))
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .background(StudioTheme.secondaryBg)
                            .clipShape(RoundedRectangle(cornerRadius: 5))
                            .overlay(RoundedRectangle(cornerRadius: 5).stroke(StudioTheme.hairline, lineWidth: 1))
                        }
                        .buttonStyle(.plain)
                    }
                }
            } else {
                let rewritesToShow = isExpanded ? session.coaching.rewrites : Array(session.coaching.rewrites.prefix(1))
                ForEach(Array(rewritesToShow.enumerated()), id: \.offset) { _, rw in
                    RewriteCompareBlock(
                        before: rw.before,
                        after: rw.after,
                        why: nil,
                        accentColor: StudioTheme.sage,
                        compact: !isExpanded
                    )
                }
                if !isExpanded {
                    HStack(alignment: .top, spacing: 18) {
                        if let win = session.coaching.wins.first {
                            CompactCueLine(prefix: "KEEP", color: StudioTheme.sage, text: win)
                        }
                        if let fix = session.coaching.fixes.first {
                            CompactCueLine(prefix: "FIX", color: StudioTheme.signal, text: fix)
                        }
                    }
                } else {
                    HStack(alignment: .top, spacing: 20) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("KEEP").font(StudioTheme.mono(9.5, weight: .medium)).foregroundStyle(StudioTheme.sage)
                            ForEach(Array(session.coaching.wins.enumerated()), id: \.offset) { _, w in
                                Text("• \(w)")
                                    .font(.system(size: 12))
                                    .foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)

                        VStack(alignment: .leading, spacing: 3) {
                            Text("FIX NEXT").font(StudioTheme.mono(9.5, weight: .medium)).foregroundStyle(StudioTheme.signal)
                            ForEach(Array(session.coaching.fixes.enumerated()), id: \.offset) { _, f in
                                Text("• \(f)")
                                    .font(.system(size: 12))
                                    .foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)

                        Button(action: onCopyGemini) {
                            HStack(spacing: 4) {
                                Image(systemName: "doc.on.clipboard").font(.system(size: 10))
                                Text("Prompt").font(StudioTheme.mono(10))
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .background(StudioTheme.secondaryBg)
                            .clipShape(RoundedRectangle(cornerRadius: 5))
                            .overlay(RoundedRectangle(cornerRadius: 5).stroke(StudioTheme.hairline, lineWidth: 1))
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 15)
    }
}

private struct RewriteCompareBlock: View {
    let before: String
    let after: String
    let why: String?
    let accentColor: Color
    let compact: Bool

    var body: some View {
        HStack(spacing: 0) {
            Rectangle()
                .fill(accentColor.opacity(0.65))
                .frame(width: 2)
            VStack(alignment: .leading, spacing: 4) {
                let cleanBefore = before.trimmingCharacters(in: .whitespacesAndNewlines)
                if !cleanBefore.isEmpty {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        Text("SAID")
                            .font(StudioTheme.mono(9, weight: .semibold))
                            .foregroundStyle(StudioTheme.signal.opacity(0.85))
                            .frame(width: 56, alignment: .leading)
                            .fixedSize()
                        Text("“\(cleanBefore)”")
                            .font(StudioTheme.serif(13, weight: .regular))
                            .italic()
                            .foregroundStyle(.secondary)
                            .lineLimit(compact ? 2 : nil)
                            .fixedSize(horizontal: false, vertical: true)
                            .textSelection(.enabled)
                    }
                }
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    Text("SHARPER")
                        .font(StudioTheme.mono(9, weight: .semibold))
                        .foregroundStyle(accentColor)
                        .frame(width: 56, alignment: .leading)
                        .fixedSize()
                    Text("“\(after)”")
                        .font(StudioTheme.serif(14, weight: .regular))
                        .foregroundStyle(.primary)
                        .lineLimit(compact ? 2 : nil)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }
                if let whyText = why?.trimmingCharacters(in: .whitespacesAndNewlines), !whyText.isEmpty {
                    Text(whyText)
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.leading, 66)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(StudioTheme.secondaryBg)
        .clipShape(RoundedRectangle(cornerRadius: 5))
    }
}

private struct CompactCueLine: View {
    let prefix: String
    let color: Color
    let text: String
    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Text(prefix)
                .font(StudioTheme.mono(9.5, weight: .semibold))
                .foregroundStyle(color)
                .fixedSize()
            Text(text)
                .font(.system(size: 12))
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct DiagnosisPill: View {
    let title: String
    let text: String
    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(StudioTheme.mono(9, weight: .semibold))
                .foregroundStyle(.secondary)
            Text(text)
                .font(.system(size: 11.5))
                .foregroundStyle(.primary.opacity(0.88))
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioTheme.secondaryBg)
        .clipShape(RoundedRectangle(cornerRadius: 5))
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(StudioTheme.hairline, lineWidth: 0.75))
    }
}

// MARK: - 2b. Compact Daily Gemini 4 Neon Brief (Scannable by Default, Expandable Details)

private struct DailyNeonBriefBand: View {
    let review: DailyAIReview?
    let memory: SpeakerMemory?
    @Binding var isExpanded: Bool
    let isAnalyzing: Bool
    let aiCoachReady: Bool
    let isBusyOtherAI: Bool
    let onRunDailyNeon: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack(alignment: .center, spacing: 8) {
                HStack(spacing: 6) {
                    Image(systemName: "sparkles")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(StudioTheme.info)
                    Text("NEON BRIEF")
                        .font(StudioTheme.mono(10, weight: .semibold))
                        .tracking(0.8)
                        .foregroundStyle(StudioTheme.info)

                    if let rev = review {
                        Text(rev.aiCoaching.scoreLabel.uppercased())
                            .font(StudioTheme.mono(9.5, weight: .semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(StudioTheme.info.opacity(0.15))
                            .foregroundStyle(StudioTheme.info)
                            .clipShape(RoundedRectangle(cornerRadius: 4))

                        if let mem = memory, mem.sessionsAnalyzed > 0 {
                            Text("· \(mem.sessionsAnalyzed) learned")
                                .font(StudioTheme.mono(9.5))
                                .foregroundStyle(.secondary)
                        }
                    }
                }

                Spacer()

                if isAnalyzing {
                    HStack(spacing: 5) {
                        ProgressView().controlSize(.mini)
                        Text("Neon reviewing...")
                            .font(StudioTheme.mono(10))
                            .foregroundStyle(StudioTheme.info)
                    }
                } else {
                    if review != nil {
                        Button {
                            withAnimation(.easeInOut(duration: 0.16)) { isExpanded.toggle() }
                        } label: {
                            HStack(spacing: 3) {
                                Text(isExpanded ? "Less" : "Details")
                                    .font(StudioTheme.mono(10))
                                Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                                    .font(.system(size: 8.5, weight: .semibold))
                            }
                            .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }

                    if aiCoachReady {
                        Button(action: onRunDailyNeon) {
                            HStack(spacing: 4) {
                                Image(systemName: review == nil ? "sparkles" : "arrow.clockwise")
                                    .font(.system(size: 9.5))
                                if review == nil {
                                    Text("Analyze Today")
                                        .font(StudioTheme.mono(10, weight: .medium))
                                }
                            }
                            .foregroundStyle(StudioTheme.info)
                            .padding(.horizontal, review == nil ? 9 : 7)
                            .padding(.vertical, 4)
                            .background(StudioTheme.info.opacity(0.11))
                            .clipShape(Capsule())
                            .overlay(Capsule().stroke(StudioTheme.info.opacity(0.32), lineWidth: 1))
                        }
                        .buttonStyle(.plain)
                        .disabled(isBusyOtherAI)
                        .help("Refresh Gemini 4 Neon brief from today's speech")
                    }
                }
            }

            if let rev = review {
                let ai = rev.aiCoaching

                // 1. Crisp headline takeaway
                Text(ai.executiveSummary)
                    .font(StudioTheme.serif(15, weight: .regular))
                    .lineSpacing(2)
                    .lineLimit(isExpanded ? nil : 2)
                    .fixedSize(horizontal: false, vertical: true)

                // 2. Top single Said -> Sharper rewrite pair (with exact verbatim context)
                if let firstRewrite = ai.rewrites.first {
                    RewriteCompareBlock(
                        before: firstRewrite.before,
                        after: firstRewrite.after,
                        why: isExpanded ? firstRewrite.why : nil,
                        accentColor: StudioTheme.info,
                        compact: !isExpanded
                    )
                }

                // 3. Single-row Keep / Fix summary when collapsed; full breakdown only on click
                if !isExpanded {
                    HStack(alignment: .top, spacing: 20) {
                        if let win = ai.wins.first {
                            CompactCueLine(prefix: "KEEP", color: StudioTheme.sage, text: win)
                        }
                        if let fix = ai.fixes.first {
                            CompactCueLine(prefix: "FIX", color: StudioTheme.signal, text: fix)
                        }
                    }
                } else {
                    if let diag = ai.diagnosis {
                        HStack(alignment: .top, spacing: 12) {
                            DiagnosisPill(title: "STRUCTURE", text: diag.structure)
                            DiagnosisPill(title: "DELIVERY", text: diag.delivery)
                            DiagnosisPill(title: "PATTERN", text: diag.hiddenPattern)
                        }
                        .padding(.top, 2)
                    }

                    if ai.rewrites.count > 1 {
                        ForEach(Array(ai.rewrites.dropFirst().enumerated()), id: \.offset) { _, rw in
                            RewriteCompareBlock(
                                before: rw.before,
                                after: rw.after,
                                why: rw.why,
                                accentColor: StudioTheme.info,
                                compact: false
                            )
                        }
                    }

                    HStack(alignment: .top, spacing: 20) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("KEEP").font(StudioTheme.mono(9.5, weight: .medium)).foregroundStyle(StudioTheme.sage)
                            ForEach(Array(ai.wins.enumerated()), id: \.offset) { _, w in
                                Text("• \(w)")
                                    .font(.system(size: 11.8))
                                    .foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)

                        VStack(alignment: .leading, spacing: 3) {
                            Text("FIX NEXT").font(StudioTheme.mono(9.5, weight: .medium)).foregroundStyle(StudioTheme.signal)
                            ForEach(Array(ai.fixes.enumerated()), id: \.offset) { _, f in
                                Text("• \(f)")
                                    .font(.system(size: 11.8))
                                    .foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }

                    if let mem = memory, (!mem.recurringPatterns.isEmpty || !mem.priorityHabits.isEmpty) {
                        HairlineDivider()
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Text("MEMORY:")
                                .font(StudioTheme.mono(9.5, weight: .semibold))
                                .foregroundStyle(.secondary)
                                .fixedSize()
                            let summaryItems = (mem.priorityHabits.prefix(1) + mem.recurringPatterns.prefix(2)).joined(separator: "  ·  ")
                            Text(summaryItems)
                                .font(StudioTheme.mono(10))
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
            } else {
                Text(
                    isAnalyzing
                        ? "Gemini 4 Neon is reviewing today’s verified speech..."
                        : (aiCoachReady
                            ? "Click “Analyze Today” for a crisp Gemini 4 Neon brief from your verified speech."
                            : "AI Coach is disabled in config — showing deterministic metrics below.")
                )
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 13)
    }
}

private struct StatInline: View {
    let value: String
    let label: String
    var body: some View {
        HStack(spacing: 3) {
            Text(value).font(StudioTheme.mono(11.5, weight: .semibold))
            Text(label).font(StudioTheme.mono(11)).foregroundStyle(.secondary)
        }
    }
}

private struct LegendSwatch: View {
    let color: Color
    let text: String
    var body: some View {
        HStack(spacing: 5) {
            Circle().fill(color).frame(width: 6, height: 6)
            Text(text).font(StudioTheme.mono(10)).foregroundStyle(.secondary)
        }
    }
}

private struct VerbatimProofText: View {
    let spans: [TranscriptSpan]
    let fallbackText: String

    private var attributed: AttributedString {
        if spans.isEmpty {
            return AttributedString("“\(fallbackText)”")
        }
        var out = AttributedString("“")
        for sp in spans {
            switch sp.kind {
            case "filler":
                var part = AttributedString(sp.text)
                part.foregroundColor = StudioTheme.signal
                part.underlineStyle = .single
                part.underlineColor = NSColor(StudioTheme.signal)
                out.append(part)
            case "hedge":
                var part = AttributedString(sp.text)
                part.foregroundColor = StudioTheme.amber
                part.font = StudioTheme.serif(15.5, weight: .regular).italic()
                part.underlineStyle = .patternDot
                out.append(part)
            case "stutter":
                var part = AttributedString(sp.text)
                part.foregroundColor = StudioTheme.signal
                part.font = StudioTheme.serif(15.5, weight: .semibold)
                out.append(part)
            case "pause":
                let isDelib = (sp.label == "deliberate")
                var pill = AttributedString(" [\(sp.text)] ")
                pill.font = StudioTheme.mono(10.5, weight: .medium)
                pill.foregroundColor = isDelib ? StudioTheme.sage : StudioTheme.muted
                pill.backgroundColor = isDelib ? StudioTheme.sageSoft : Color.primary.opacity(0.06)
                out.append(pill)
            default:
                out.append(AttributedString(sp.text))
            }
        }
        out.append(AttributedString("”"))
        return out
    }

    var body: some View {
        Text(attributed)
            .font(StudioTheme.serif(15.5, weight: .regular))
            .lineSpacing(6)
            .textSelection(.enabled)
    }
}

// MARK: - 5. Asymmetric Editorial Ledger (What You're Saying vs. What You're Not Saying)

private struct EditorialLedgerView: View {
    let saying: SayingLedger?
    let notSaying: [MissingHabitItem]

    var body: some View {
        HStack(alignment: .top, spacing: 0) {
            // Left Column: What You're Saying (~46%)
            VStack(alignment: .leading, spacing: 12) {
                HStack(alignment: .firstTextBaseline) {
                    Text("What You’re Saying")
                        .font(StudioTheme.serif(16.5, weight: .medium))
                    Spacer()
                    Text((saying?.windowLabel ?? "7-day crutches").uppercased())
                        .font(StudioTheme.mono(9.5))
                        .tracking(0.6)
                        .foregroundStyle(.secondary)
                }

                if let items = saying?.items, !items.isEmpty {
                    VStack(spacing: 11) {
                        ForEach(items) { item in
                            VStack(alignment: .leading, spacing: 5) {
                                HStack(alignment: .firstTextBaseline) {
                                    Text("“\(item.phrase)”")
                                        .font(StudioTheme.serif(15, weight: .regular))
                                        .italic()
                                    Spacer()
                                    Text("\(item.count)× · \(String(format: "%.1f", item.perMin))/min")
                                        .font(StudioTheme.mono(10.5))
                                        .foregroundStyle(.secondary)
                                }
                                GeometryReader { geo in
                                    ZStack(alignment: .leading) {
                                        Rectangle().fill(StudioTheme.hairline).frame(height: 2)
                                        Rectangle()
                                            .fill(item.kind == "hedge" ? StudioTheme.amber : StudioTheme.signal)
                                            .frame(width: max(4, geo.size.width * CGFloat(item.ratio)), height: 2)
                                    }
                                }
                                .frame(height: 2)
                            }
                        }
                    }
                } else {
                    Text("No verbal crutches logged yet. Process today’s inbox chunks or complete a 5-min drill above to populate your live crutch ledger.")
                        .font(.system(size: 12.5))
                        .foregroundStyle(.secondary)
                        .lineSpacing(3)
                        .padding(.vertical, 6)
                }
            }
            .padding(.horizontal, 24)
            .padding(.vertical, 18)
            .frame(maxWidth: .infinity, alignment: .leading)

            HairlineDivider(vertical: true)

            // Right Column: What You're Not Saying (~54%)
            VStack(alignment: .leading, spacing: 12) {
                HStack(alignment: .firstTextBaseline) {
                    Text("What You’re Not Saying")
                        .font(StudioTheme.serif(16.5, weight: .medium))
                    Spacer()
                    Text("MISSING HABITS")
                        .font(StudioTheme.mono(9.5))
                        .tracking(0.6)
                        .foregroundStyle(.secondary)
                }

                VStack(spacing: 0) {
                    ForEach(Array(notSaying.enumerated()), id: \.element.id) { idx, item in
                        HStack(alignment: .firstTextBaseline, spacing: 10) {
                            Text(item.index)
                                .font(StudioTheme.mono(10))
                                .foregroundStyle(
                                    item.status == "good"
                                        ? StudioTheme.sage
                                        : (item.status == "warn" ? StudioTheme.signal : .secondary)
                                )
                                .frame(width: 20, alignment: .leading)

                            (Text(item.title).fontWeight(.semibold).foregroundColor(.primary)
                                + Text(" — ").foregroundColor(.secondary)
                                + Text(item.detail).foregroundColor(.secondary))
                                .font(.system(size: 12.2))
                                .lineSpacing(2)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .padding(.vertical, 8)
                        .frame(maxWidth: .infinity, alignment: .leading)

                        if idx < notSaying.count - 1 {
                            HairlineDivider()
                        }
                    }
                }
            }
            .padding(.horizontal, 24)
            .padding(.vertical, 18)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .fixedSize(horizontal: false, vertical: true)
    }
}

// MARK: - 6. Quiet 7-Day Trend Strip

private struct TrendBandView: View {
    let days: [TrendDay]
    @Binding var metric: TrendMetric

    private func value(for d: TrendDay) -> Double {
        switch metric {
        case .fillers: return d.fillersPerMin
        case .hedges: return d.hedgesPerMin
        case .wpm: return d.wpm
        case .endings: return d.avgDropoff * 100.0
        }
    }

    private var strokeColor: Color {
        switch metric {
        case .fillers: return StudioTheme.signal
        case .hedges: return StudioTheme.amber
        case .wpm: return StudioTheme.info
        case .endings: return StudioTheme.sage
        }
    }

    private var summaryDelta: String {
        let valid = days.filter { $0.hasData }
        guard let first = valid.first, let last = valid.last else { return "Awaiting daily data" }
        let v1 = value(for: first)
        let v2 = value(for: last)
        if valid.count == 1 {
            return formatVal(v2)
        }
        return "\(formatVal(v1)) → \(formatVal(v2))"
    }

    private func formatVal(_ v: Double) -> String {
        switch metric {
        case .fillers, .hedges: return String(format: "%.1f/m", v)
        case .wpm: return String(format: "%.0f wpm", v)
        case .endings: return String(format: "%.0f%%", v)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("7-DAY TRAJECTORY · \(metric.rawValue.uppercased())")
                    .font(StudioTheme.mono(10, weight: .medium))
                    .tracking(0.8)
                    .foregroundStyle(.secondary)

                Spacer()

                HStack(spacing: 4) {
                    ForEach(TrendMetric.allCases) { m in
                        Button(m.rawValue) {
                            metric = m
                        }
                        .buttonStyle(.plain)
                        .font(StudioTheme.mono(9.5, weight: metric == m ? .semibold : .regular))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(metric == m ? Color.primary.opacity(0.08) : Color.clear)
                        .clipShape(RoundedRectangle(cornerRadius: 4))
                    }
                }

                Text(summaryDelta)
                    .font(StudioTheme.mono(10.5, weight: .medium))
                    .foregroundStyle(StudioTheme.sage)
                    .padding(.leading, 8)
            }

            TrendCanvasChart(days: days, valueFn: value(for:), color: strokeColor)
                .frame(height: 82)
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 14)
        .background(StudioTheme.secondaryBg)
    }
}

private struct TrendCanvasChart: View {
    let days: [TrendDay]
    let valueFn: (TrendDay) -> Double
    let color: Color

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            let padL: CGFloat = 34
            let padR: CGFloat = 18
            let padT: CGFloat = 10
            let padB: CGFloat = 20
            let plotW = max(10, w - padL - padR)
            let plotH = max(10, h - padT - padB)

            let activeVals = days.filter { $0.hasData }.map(valueFn)
            let rawMin = activeVals.min() ?? 0.0
            let rawMax = activeVals.max() ?? 6.0
            let minHeadroom = max(2.0, rawMax)
            let span = max(1.0, minHeadroom - rawMin)
            let yMin = max(0.0, rawMin - span * 0.15)
            let yMax = max(yMin + 2.0, rawMax + span * 0.18)
            let fmtAxis: (Double) -> String = { v in
                yMax < 5.0 ? String(format: "%.1f", v) : String(format: "%.0f", v)
            }

            ZStack {
                Canvas { ctx, _ in
                    // 3 quiet horizontal reference gridlines
                    for step in 0...2 {
                        let frac = CGFloat(step) / 2.0
                        let y = padT + plotH * frac
                        var line = Path()
                        line.move(to: CGPoint(x: padL, y: y))
                        line.addLine(to: CGPoint(x: w - padR, y: y))
                        ctx.stroke(
                            line,
                            with: .color(.primary.opacity(step == 2 ? 0.16 : 0.07)),
                            lineWidth: 1
                        )
                    }

                    guard days.count >= 2 else { return }
                    var pts: [(CGPoint, Bool)] = []
                    for (idx, d) in days.enumerated() {
                        let x = padL + plotW * CGFloat(idx) / CGFloat(days.count - 1)
                        let v = valueFn(d)
                        let norm = (v - yMin) / max(0.001, yMax - yMin)
                        let y = padT + plotH - CGFloat(max(0.0, min(1.0, norm))) * plotH
                        pts.append((CGPoint(x: x, y: y), d.hasData))
                    }

                    // Connect consecutive days that have real data
                    var path = Path()
                    var started = false
                    for (pt, hasData) in pts {
                        if hasData {
                            if !started {
                                path.move(to: pt)
                                started = true
                            } else {
                                path.addLine(to: pt)
                            }
                        } else {
                            started = false
                        }
                    }
                    ctx.stroke(path, with: .color(color), style: StrokeStyle(lineWidth: 1.8, lineCap: .round, lineJoin: .round))

                    // Data points
                    for (i, pair) in pts.enumerated() {
                        let (pt, hasData) = pair
                        if hasData {
                            let r: CGFloat = (i == pts.count - 1) ? 3.8 : 2.8
                            let dot = Path(ellipseIn: CGRect(x: pt.x - r, y: pt.y - r, width: r * 2, height: r * 2))
                            ctx.fill(dot, with: .color(color))
                        } else {
                            let r: CGFloat = 2.0
                            let yBase = padT + plotH
                            let dot = Path(ellipseIn: CGRect(x: pt.x - r, y: yBase - r, width: r * 2, height: r * 2))
                            ctx.fill(dot, with: .color(.primary.opacity(0.18)))
                        }
                    }
                }

                // Y-axis ticks
                VStack {
                    Text(fmtAxis(yMax))
                    Spacer()
                    Text(fmtAxis((yMin + yMax) / 2.0))
                    Spacer()
                    Text(fmtAxis(yMin))
                }
                .font(StudioTheme.mono(9))
                .foregroundStyle(.secondary)
                .frame(width: 28, height: plotH, alignment: .trailing)
                .position(x: 14, y: padT + plotH / 2.0)

                // Day labels along bottom
                if days.count >= 2 {
                    ForEach(Array(days.enumerated()), id: \.element.id) { idx, d in
                        let x = padL + plotW * CGFloat(idx) / CGFloat(days.count - 1)
                        Text(d.label)
                            .font(StudioTheme.mono(9, weight: idx == days.count - 1 ? .semibold : .regular))
                            .foregroundStyle(idx == days.count - 1 ? .primary : .secondary)
                            .position(x: x, y: h - 7)
                    }
                }
            }
        }
    }
}

// MARK: - 7. Collapsible Recent Verified Utterances Drawer

private struct RecentUtterancesDrawer: View {
    let utterances: [RecentUtterance]
    @Binding var isExpanded: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.easeInOut(duration: 0.18)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack {
                    Text("RECENT VERIFIED SPEECH (\(utterances.count))")
                        .font(StudioTheme.mono(10, weight: .medium))
                        .tracking(0.8)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .padding(.horizontal, 24)
                .padding(.vertical, 11)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isExpanded {
                HairlineDivider()
                VStack(spacing: 0) {
                    ForEach(Array(utterances.prefix(10).enumerated()), id: \.element.id) { idx, u in
                        HStack(alignment: .top, spacing: 12) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("\(u.localDate.suffix(5)) \(u.time)")
                                    .font(StudioTheme.mono(10))
                                    .foregroundStyle(.secondary)
                                Text(u.source.uppercased())
                                    .font(StudioTheme.mono(9, weight: .semibold))
                                    .foregroundStyle(u.source == "mac" ? StudioTheme.info : StudioTheme.sage)
                            }
                            .frame(width: 78, alignment: .leading)

                            Text("“\(u.text)”")
                                .font(StudioTheme.serif(13.5, weight: .regular))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)

                            VStack(alignment: .trailing, spacing: 2) {
                                Text("\(Int(round(u.wpm))) wpm")
                                    .font(StudioTheme.mono(10))
                                Text("\(u.fillerCount)f · \(u.hedgeCount)h")
                                    .font(StudioTheme.mono(9.5))
                                    .foregroundStyle(u.fillerCount > 0 ? StudioTheme.signal : .secondary)
                            }
                            .frame(width: 64, alignment: .trailing)
                        }
                        .padding(.horizontal, 24)
                        .padding(.vertical, 9)

                        if idx < min(utterances.count, 10) - 1 {
                            HairlineDivider()
                        }
                    }
                }
            }
        }
    }
}

// MARK: - Custom Drill Sheet & Toast

@MainActor
private final class CustomDrillDraft: ObservableObject {
    @Published var title: String
    @Published var goal: String
    @Published var minutes: Double
    @Published var watchlist: String

    init(from drill: PracticeDrill) {
        self.title = drill.title
        self.goal = drill.goal
        self.minutes = drill.targetMinutes
        self.watchlist = drill.watchlist.joined(separator: ", ")
    }
}

private struct CustomDrillSheet: View {
    @Environment(\.dismiss) private var dismiss
    @StateObject private var draft: CustomDrillDraft
    let onSave: (String, String, Double, String) -> Void

    init(initialDrill: PracticeDrill, onSave: @escaping (String, String, Double, String) -> Void) {
        _draft = StateObject(wrappedValue: CustomDrillDraft(from: initialDrill))
        self.onSave = onSave
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Custom Practice Drill")
                .font(StudioTheme.serif(19, weight: .medium))

            VStack(alignment: .leading, spacing: 5) {
                Text("TOPIC / PROMPT")
                    .font(StudioTheme.mono(9.5))
                    .foregroundStyle(.secondary)
                TextField("e.g. Walk through my thesis project architecture cleanly", text: $draft.title)
                    .textFieldStyle(.roundedBorder)
            }

            VStack(alignment: .leading, spacing: 5) {
                Text("STRUCTURE / GOAL")
                    .font(StudioTheme.mono(9.5))
                    .foregroundStyle(.secondary)
                TextField("e.g. Problem -> Design -> Tradeoff, strong endings", text: $draft.goal)
                    .textFieldStyle(.roundedBorder)
            }

            HStack(spacing: 16) {
                VStack(alignment: .leading, spacing: 5) {
                    Text("TARGET MINUTES: \(Int(round(draft.minutes))) MIN")
                        .font(StudioTheme.mono(9.5))
                        .foregroundStyle(.secondary)
                    Slider(value: $draft.minutes, in: 2...15, step: 1)
                }

                VStack(alignment: .leading, spacing: 5) {
                    Text("WATCHLIST (COMMA SEPARATED)")
                        .font(StudioTheme.mono(9.5))
                        .foregroundStyle(.secondary)
                    TextField("like, basically, kind of", text: $draft.watchlist)
                        .textFieldStyle(.roundedBorder)
                }
            }

            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Use Prompt") {
                    onSave(draft.title, draft.goal, draft.minutes, draft.watchlist)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(draft.title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .padding(.top, 6)
        }
        .padding(22)
        .frame(width: 480)
    }
}

private struct ToastBanner: View {
    let message: String
    let isError: Bool
    let onDismiss: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            Circle()
                .fill(isError ? StudioTheme.signal : StudioTheme.sage)
                .frame(width: 7, height: 7)
            Text(message)
                .font(StudioTheme.mono(11))
                .lineLimit(2)
            Button {
                onDismiss()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(.regularMaterial)
        .clipShape(Capsule())
        .overlay(Capsule().stroke(isError ? StudioTheme.signal.opacity(0.45) : StudioTheme.hairline, lineWidth: 1))
        .shadow(color: .black.opacity(0.18), radius: 10, y: 4)
    }
}
