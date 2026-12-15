import AppKit
import Combine
import Darwin
import Foundation

enum PracticePhase: Equatable {
    case idle
    case preparing
    case recording
    case analyzing
}

enum BusyActionKind: Equatable {
    case none
    case togglePause
    case startDaemon
    case processInbox
    case syncPhone
}

enum CoachingViewMode: String, CaseIterable, Identifiable {
    case ai = "Gemini 4 Neon"
    case deterministic = "Deterministic"
    var id: String { rawValue }
}

enum TrendMetric: String, CaseIterable, Identifiable {
    case fillers = "Fillers / Min"
    case hedges = "Hedges / Min"
    case wpm = "Pace (WPM)"
    case endings = "Ending Energy"

    var id: String { rawValue }
}

private struct ShellResult: Sendable {
    let exitCode: Int32
    let stdout: Data
    let stderr: Data
}

@MainActor
final class StudioViewModel: ObservableObject {
    static let shared = StudioViewModel()

    @Published var snapshot: StudioSnapshot?
    @Published var isLoadingInitial = true
    @Published var isBusyAction = false
    @Published var busyActionKind: BusyActionKind = .none
    @Published var busyLabel: String = ""
    @Published var toastMessage: String?
    @Published var toastIsError: Bool = false
    @Published var lightweightDaemonState: String?

    // Practice Studio state
    @Published var practicePhase: PracticePhase = .idle
    @Published var selectedDrillIndex: Int = 0
    @Published var customDrill: PracticeDrill?
    @Published var elapsedSeconds: Int = 0
    @Published var micLevel: Float = 0.0
    @Published var selectedSessionId: Int?
    @Published var showCustomTopicSheet: Bool = false
    @Published var coachingViewMode: CoachingViewMode = .ai
    @Published var coachingAISessionId: Int?
    @Published var isCoachingDailyAI: Bool = false
    @Published var isRefreshingDrills: Bool = false

    // Trend & drawer state
    @Published var selectedTrendMetric: TrendMetric = .fillers
    @Published var showRecentUtterances: Bool = false
    @Published var showDailyBriefDetails: Bool = false
    @Published var showSessionReviewDetails: Bool = false

    let projectRoot: URL
    private let cliPath: URL
    private let recorder: BuiltInPracticeRecorder
    private var pollTimer: Timer?
    private var lightweightTimer: Timer?
    private var clockTimer: Timer?
    private var toastDismissTask: Task<Void, Never>?
    private var aiCoachTask: Task<Void, Never>?
    private var dailyAITask: Task<Void, Never>?
    private var terminateObserver: NSObjectProtocol?
    private var snapshotMutationEpoch: Int = 0
    private var lifecycleStarted: Bool = false
    private var isRefreshing: Bool = false
    private var studioWindowVisible: Bool = false
    private var popoverVisible: Bool = false

    var isUIVisible: Bool {
        studioWindowVisible || popoverVisible
    }

    var effectiveDaemonState: String? {
        lightweightDaemonState ?? snapshot?.daemon.state
    }

    init() {
        let root = Self.resolveProjectRoot()
        self.projectRoot = root
        self.cliPath = root.appendingPathComponent("scripts/speech-improver")
        self.recorder = BuiltInPracticeRecorder(projectRoot: root)

        self.recorder.onLevelUpdate = { [weak self] level in
            Task { @MainActor [weak self] in
                guard let self = self, self.practicePhase == .recording else { return }
                // Smooth rise, gentle decay
                self.micLevel = level > self.micLevel ? level : (self.micLevel * 0.72 + level * 0.28)
            }
        }

        self.terminateObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.shutdownCleanup()
            }
        }
    }

    static func resolveProjectRoot() -> URL {
        if let env = ProcessInfo.processInfo.environment["SPEECH_IMPROVER_HOME"], !env.isEmpty {
            let url = URL(fileURLWithPath: env)
            if FileManager.default.fileExists(atPath: url.appendingPathComponent("scripts/speech-improver").path) {
                return url
            }
        }
        if let plistRoot = Bundle.main.object(forInfoDictionaryKey: "SpeechImproverProjectRoot") as? String,
           !plistRoot.isEmpty,
           plistRoot != "__PROJECT_ROOT__" {
            let url = URL(fileURLWithPath: plistRoot)
            if FileManager.default.fileExists(atPath: url.appendingPathComponent("scripts/speech-improver").path) {
                return url
            }
        }
        let defaultPath = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".t3/projects/speech-improver")
        return defaultPath
    }

    var isAnyAIWorkActive: Bool {
        isCoachingDailyAI || coachingAISessionId != nil || isRefreshingDrills
    }

    var activeDrill: PracticeDrill {
        if let custom = customDrill {
            return custom
        }
        if let drills = snapshot?.drills, !drills.isEmpty {
            let idx = selectedDrillIndex % drills.count
            return drills[idx]
        }
        return PracticeDrill(
            id: "fallback",
            category: "Technical Breakdown",
            focusKey: "fillers_per_min",
            title: "Explain a technical system you built recently — without saying “like” or “basically.”",
            goal: "Structure as Problem → Architecture → Tradeoff. Let silence hold the gap whenever you reach for a filler.",
            targetMinutes: 6,
            watchlist: ["like", "basically", "kind of"],
            cues: [
                "Hold a 0.5s quiet beat between ideas.",
                "Land the final 3 words at full volume.",
                "State the thesis before the caveats.",
            ],
            reason: "Core daily drill for crisp, filler-free technical explanations.",
            source: "deterministic"
        )
    }

    var selectedSession: PracticeSession? {
        guard let sessions = snapshot?.practiceSessions, !sessions.isEmpty else { return nil }
        if let id = selectedSessionId, let match = sessions.first(where: { $0.id == id }) {
            return match
        }
        return sessions.first
    }

    func startLifecycle() {
        guard !lifecycleStarted else { return }
        lifecycleStarted = true
        refreshLightweightDaemonState()
        Task { await refreshDashboard(showError: false) }
        updatePollingTimers()
    }

    func setPopoverVisible(_ visible: Bool) {
        popoverVisible = visible
        if !lifecycleStarted {
            startLifecycle()
        } else {
            updatePollingTimers()
            if visible && practicePhase == .idle && !isBusyAction {
                Task { await refreshDashboard(showError: false) }
            }
        }
    }

    func setStudioWindowVisible(_ visible: Bool) {
        studioWindowVisible = visible
        if !lifecycleStarted {
            startLifecycle()
        } else {
            updatePollingTimers()
            if visible && practicePhase == .idle && !isBusyAction {
                Task { await refreshDashboard(showError: false) }
            }
        }
    }

    private func updatePollingTimers() {
        if isUIVisible {
            lightweightTimer?.invalidate()
            lightweightTimer = nil
            if pollTimer == nil {
                pollTimer = Timer.scheduledTimer(withTimeInterval: 5.0, repeats: true) { [weak self] _ in
                    Task { @MainActor [weak self] in
                        guard let self = self, self.isUIVisible else { return }
                        if self.practicePhase == .idle && !self.isBusyAction && !self.isRefreshing {
                            await self.refreshDashboard(showError: false)
                        }
                    }
                }
            }
        } else {
            // Keep battery/CPU near zero when both Studio window and Menu Bar popover are closed:
            // never spawn Python in the background; read local state files in-process every 10s.
            pollTimer?.invalidate()
            pollTimer = nil
            if lightweightTimer == nil {
                lightweightTimer = Timer.scheduledTimer(withTimeInterval: 10.0, repeats: true) { [weak self] _ in
                    Task { @MainActor [weak self] in
                        guard let self = self, !self.isUIVisible else { return }
                        self.refreshLightweightDaemonState()
                    }
                }
            }
        }
    }

    func refreshLightweightDaemonState() {
        let fm = FileManager.default
        let stateDir = projectRoot.appendingPathComponent("data/state")
        let pausedExists = fm.fileExists(atPath: stateDir.appendingPathComponent("paused").path)
        let practicePauseExists = fm.fileExists(atPath: stateDir.appendingPathComponent("practice_pause").path)
        let statusFile = stateDir.appendingPathComponent("daemon_status.json")

        if fm.fileExists(atPath: statusFile.path) {
            guard let data = try? Data(contentsOf: statusFile),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let pidNum = obj["pid"] as? NSNumber,
                  let updatedNum = obj["updated_at_ms"] as? NSNumber,
                  let rawState = obj["state"] as? String,
                  !rawState.isEmpty else {
                lightweightDaemonState = "stopped"
                return
            }

            let pid = pidNum.int32Value
            let alive = pid > 0 && (kill(pid_t(pid), 0) == 0 || errno == EPERM)
            let nowMs = Date().timeIntervalSince1970 * 1000.0
            let ageSec = (nowMs - updatedNum.doubleValue) / 1000.0
            guard alive && ageSec <= 90.0 && ageSec >= -60.0 else {
                lightweightDaemonState = "stopped"
                return
            }

            if pausedExists && !practicePauseExists {
                lightweightDaemonState = "paused_user"
            } else if rawState == "paused_user" && !pausedExists {
                lightweightDaemonState = "listening"
            } else {
                lightweightDaemonState = rawState
            }
            return
        }

        // Fallback when running an older daemon binary that does not write daemon_status.json
        if let snap = snapshot?.daemon {
            if !snap.running {
                lightweightDaemonState = "stopped"
            } else if pausedExists && !practicePauseExists {
                lightweightDaemonState = "paused_user"
            } else if snap.state == "paused_user" && !pausedExists {
                lightweightDaemonState = "listening"
            } else {
                lightweightDaemonState = snap.state
            }
        }
    }

    func shutdownCleanup() {
        lifecycleStarted = false
        studioWindowVisible = false
        popoverVisible = false
        pollTimer?.invalidate()
        pollTimer = nil
        lightweightTimer?.invalidate()
        lightweightTimer = nil
        clockTimer?.invalidate()
        clockTimer = nil
        aiCoachTask?.cancel()
        aiCoachTask = nil
        dailyAITask?.cancel()
        dailyAITask = nil
        recorder.cancelIfActive()
    }

    // MARK: - Subprocess Helper (drains stdout/stderr without deadlock)

    private nonisolated static func runExecutableSync(
        executable: URL,
        projectRoot: URL,
        arguments: [String]
    ) throws -> ShellResult {
        let proc = Process()
        proc.executableURL = executable
        proc.arguments = arguments
        proc.currentDirectoryURL = projectRoot

        var env = ProcessInfo.processInfo.environment
        let extraPath = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
        env["PATH"] = extraPath + ":" + (env["PATH"] ?? "")
        proc.environment = env

        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        try proc.run()

        // Drain stdout & stderr concurrently before waiting so large JSON never deadlocks
        let group = DispatchGroup()
        var outData = Data()
        var errData = Data()

        group.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            outData = outPipe.fileHandleForReading.readDataToEndOfFile()
            group.leave()
        }
        group.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            group.leave()
        }

        group.wait()
        proc.waitUntilExit()
        return ShellResult(exitCode: proc.terminationStatus, stdout: outData, stderr: errData)
    }

    private nonisolated static func runCLI(
        cliPath: URL,
        projectRoot: URL,
        arguments: [String]
    ) async throws -> ShellResult {
        try await Task.detached(priority: .userInitiated) {
            try Self.runExecutableSync(
                executable: cliPath,
                projectRoot: projectRoot,
                arguments: ["--home", projectRoot.path] + arguments
            )
        }.value
    }

    private nonisolated static func runScript(
        scriptPath: URL,
        projectRoot: URL,
        arguments: [String]
    ) async throws -> ShellResult {
        try await Task.detached(priority: .userInitiated) {
            try Self.runExecutableSync(
                executable: scriptPath,
                projectRoot: projectRoot,
                arguments: arguments
            )
        }.value
    }

    private static func extractConciseError(from stderr: Data, fallback: String) -> String {
        let text = String(data: stderr, encoding: .utf8) ?? ""
        let lines = text
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        return lines.last ?? fallback
    }

    func showToast(_ message: String, isError: Bool = false) {
        toastDismissTask?.cancel()
        toastMessage = message
        toastIsError = isError
        toastDismissTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: isError ? 6_000_000_000 : 3_800_000_000)
            guard !Task.isCancelled else { return }
            self?.toastMessage = nil
        }
    }

    // MARK: - Studio Actions

    func refreshDashboard(showError: Bool = false) async {
        guard !isRefreshing else { return }
        isRefreshing = true
        defer { isRefreshing = false }

        let startEpoch = snapshotMutationEpoch
        do {
            let res = try await Self.runCLI(cliPath: cliPath, projectRoot: projectRoot, arguments: ["api", "dashboard"])
            // Discard stale poll results if a mutating action completed or a drill started while this poll was in flight
            guard startEpoch == snapshotMutationEpoch && practicePhase == .idle else { return }
            if res.exitCode == 0 {
                let decoded = try JSONDecoder().decode(StudioSnapshot.self, from: res.stdout)
                snapshot = decoded
                lightweightDaemonState = decoded.daemon.running ? decoded.daemon.state : "stopped"
                if selectedSessionId == nil, let first = decoded.practiceSessions.first {
                    selectedSessionId = first.id
                }
                isLoadingInitial = false
            } else if showError {
                let errText = Self.extractConciseError(from: res.stderr, fallback: "CLI error")
                showToast("Failed loading studio data: \(errText)", isError: true)
                isLoadingInitial = false
            }
        } catch {
            if showError {
                showToast("Could not run Speech Improver backend: \(error.localizedDescription)", isError: true)
            }
            isLoadingInitial = false
        }
    }

    func toggleDaemonPause() async {
        guard practicePhase == .idle && !isBusyAction else {
            showToast("Finish the active action before toggling passive recording.", isError: true)
            return
        }
        // If daemon is stopped, kick-start it via LaunchAgent script instead
        if let d = snapshot?.daemon, !d.running {
            await startDaemonAgent()
            return
        }
        isBusyAction = true
        busyActionKind = .togglePause
        busyLabel = "Updating recorder..."
        defer { isBusyAction = false; busyActionKind = .none; busyLabel = "" }
        snapshotMutationEpoch += 1
        do {
            let res = try await Self.runCLI(cliPath: cliPath, projectRoot: projectRoot, arguments: ["api", "toggle-pause"])
            if res.exitCode == 0 {
                let parsed = try JSONDecoder().decode(TogglePauseResponse.self, from: res.stdout)
                lightweightDaemonState = parsed.daemon.running ? parsed.daemon.state : "stopped"
                showToast(parsed.daemon.userPaused ? "Passive Mac recording paused (mic released)." : "Passive Mac recording resumed.")
                await refreshDashboard(showError: false)
            } else {
                showToast("Could not toggle daemon state.", isError: true)
            }
        } catch {
            showToast("Toggle failed: \(error.localizedDescription)", isError: true)
        }
    }

    func startDaemonAgent() async {
        guard !isBusyAction && practicePhase == .idle else { return }
        isBusyAction = true
        busyActionKind = .startDaemon
        busyLabel = "Starting passive daemon..."
        snapshotMutationEpoch += 1
        defer { isBusyAction = false; busyActionKind = .none; busyLabel = "" }

        let installer = projectRoot.appendingPathComponent("scripts/install-mac-agent.sh")
        do {
            // Only restart the recorder LaunchAgent — never disturb nightly batch or reopen Studio
            let res = try await Self.runScript(scriptPath: installer, projectRoot: projectRoot, arguments: ["install-recorder"])
            if res.exitCode == 0 {
                showToast("Background Mac recorder started.")
                try? await Task.sleep(nanoseconds: 500_000_000)
                await refreshDashboard(showError: false)
            } else {
                showToast(Self.extractConciseError(from: res.stderr, fallback: "Failed starting daemon"), isError: true)
            }
        } catch {
            showToast("Could not start daemon: \(error.localizedDescription)", isError: true)
        }
    }

    func processInboxNow() async {
        guard !isBusyAction && practicePhase == .idle && !isAnyAIWorkActive else { return }
        isBusyAction = true
        busyActionKind = .processInbox
        busyLabel = "Processing inbox with WeSpeaker + Parakeet..."
        snapshotMutationEpoch += 1
        defer { isBusyAction = false; busyActionKind = .none; busyLabel = "" }

        do {
            let res = try await Self.runCLI(cliPath: cliPath, projectRoot: projectRoot, arguments: ["api", "process-now"])
            if res.exitCode == 0 || !res.stdout.isEmpty {
                let parsed = try JSONDecoder().decode(ProcessNowResponse.self, from: res.stdout)
                snapshotMutationEpoch += 1
                snapshot = parsed.snapshot
                lightweightDaemonState = parsed.snapshot.daemon.running ? parsed.snapshot.daemon.state : "stopped"
                let s = parsed.summary
                if s.chunksFailed > 0 {
                    showToast(
                        "Processed \(s.chunksProcessed)/\(s.chunksDiscovered) chunks with \(s.chunksFailed) failed (failed audio kept in inbox).",
                        isError: true
                    )
                } else if s.chunksDiscovered == 0 {
                    showToast("Inbox is empty — nothing new to process.")
                } else {
                    showToast(
                        "Processed \(s.chunksProcessed)/\(s.chunksDiscovered) chunks → \(s.utterancesCreated) verified utterances (\(s.chunksRejectedOtherSpeaker) other-speaker filtered)."
                    )
                }
                // Automatically launch Gemini 4 Neon daily coaching in parallel if new verified utterances landed
                if s.utterancesCreated > 0 && parsed.snapshot.aiCoach?.ready == true {
                    launchDailyAICoaching()
                }
            } else {
                showToast(Self.extractConciseError(from: res.stderr, fallback: "Processing failed"), isError: true)
            }
        } catch {
            showToast("Process error: \(error.localizedDescription)", isError: true)
        }
    }

    func syncPhoneNow() async {
        guard !isBusyAction && practicePhase == .idle else { return }
        isBusyAction = true
        busyActionKind = .syncPhone
        busyLabel = "Syncing chunks from Nothing CMF Phone..."
        snapshotMutationEpoch += 1
        defer { isBusyAction = false; busyActionKind = .none; busyLabel = "" }

        do {
            let res = try await Self.runCLI(cliPath: cliPath, projectRoot: projectRoot, arguments: ["api", "sync-phone"])
            if let parsed = try? JSONDecoder().decode(SyncPhoneResponse.self, from: res.stdout) {
                snapshotMutationEpoch += 1
                snapshot = parsed.snapshot
                lightweightDaemonState = parsed.snapshot.daemon.running ? parsed.snapshot.daemon.state : "stopped"
                if parsed.pulled > 0 {
                    showToast("Pulled \(parsed.pulled) new phone chunks via \(parsed.method).")
                } else if let firstErr = parsed.errors.first {
                    showToast("Phone sync: \(firstErr)", isError: true)
                } else {
                    showToast("Phone synced (\(parsed.method)) — no new chunks waiting.")
                }
            } else {
                showToast(Self.extractConciseError(from: res.stderr, fallback: "Phone offline or not paired"), isError: true)
            }
        } catch {
            showToast("Phone sync error: \(error.localizedDescription)", isError: true)
        }
    }

    // MARK: - Practice Mode Lifecycle

    func nextPrompt() {
        guard practicePhase == .idle else { return }
        customDrill = nil
        let count = max(1, snapshot?.drills.count ?? 1)
        selectedDrillIndex = (selectedDrillIndex + 1) % count
    }

    func applyCustomDrill(title: String, goal: String, targetMinutes: Double, watchlistText: String) {
        guard practicePhase == .idle else { return }
        let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanTitle.isEmpty else { return }
        let cleanGoal = goal.trimmingCharacters(in: .whitespacesAndNewlines)
        var seen = Set<String>()
        var list: [String] = []
        for raw in watchlistText.split(separator: ",") {
            let item = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            let key = item.lowercased()
            if !item.isEmpty && !seen.contains(key) {
                seen.insert(key)
                list.append(item)
            }
        }
        customDrill = PracticeDrill(
            id: "custom_\(UUID().uuidString.prefix(6))",
            category: "Custom Drill",
            focusKey: "custom",
            title: cleanTitle,
            goal: cleanGoal.isEmpty ? "Speak clearly, pause cleanly between ideas, and finish every sentence at full volume." : cleanGoal,
            targetMinutes: max(1, min(20, targetMinutes)),
            watchlist: list.isEmpty ? ["like", "basically", "kind of"] : list,
            cues: [
                "Hold a 0.5s quiet beat between ideas.",
                "Land the final 3 words at full volume.",
                "State the thesis before the caveats.",
            ],
            reason: "Custom practice topic.",
            source: "custom"
        )
    }

    func refreshAIDrills() async {
        guard practicePhase == .idle && !isRefreshingDrills && !isBusyAction && coachingAISessionId == nil && !isCoachingDailyAI else { return }
        isRefreshingDrills = true
        snapshotMutationEpoch += 1
        defer { isRefreshingDrills = false }

        do {
            let res = try await Self.runCLI(
                cliPath: cliPath,
                projectRoot: projectRoot,
                arguments: ["api", "refresh-ai-drills"]
            )
            if res.exitCode == 0 {
                let parsed = try JSONDecoder().decode(RefreshDrillsResponse.self, from: res.stdout)
                snapshotMutationEpoch += 1
                snapshot = parsed.snapshot
                if practicePhase == .idle {
                    customDrill = nil
                    selectedDrillIndex = 0
                }
                showToast("Gemini 4 Neon tailored fresh speaking drills from your speech history.")
            } else {
                showToast(Self.extractConciseError(from: res.stderr, fallback: "AI drill refresh failed"), isError: true)
            }
        } catch {
            showToast("AI drill refresh error: \(error.localizedDescription)", isError: true)
        }
    }

    func launchPracticeAICoaching(for sessionId: Int) {
        guard !isAnyAIWorkActive && !isBusyAction && practicePhase == .idle else { return }
        aiCoachTask = Task { [weak self] in
            await self?.runAICoaching(for: sessionId)
        }
    }

    func launchDailyAICoaching() {
        guard !isAnyAIWorkActive && practicePhase == .idle else { return }
        dailyAITask = Task { [weak self] in
            await self?.runDailyAICoaching()
        }
    }

    func runAICoaching(for sessionId: Int) async {
        guard !isAnyAIWorkActive && !isBusyAction && practicePhase == .idle else { return }
        coachingAISessionId = sessionId
        let startEpoch = snapshotMutationEpoch
        defer { coachingAISessionId = nil }

        do {
            let res = try await Self.runCLI(
                cliPath: cliPath,
                projectRoot: projectRoot,
                arguments: ["api", "coach-practice", "--session-id", String(sessionId)]
            )
            guard !Task.isCancelled else { return }
            if res.exitCode == 0 {
                let parsed = try JSONDecoder().decode(CoachPracticeResponse.self, from: res.stdout)
                if startEpoch == snapshotMutationEpoch {
                    snapshotMutationEpoch += 1
                    snapshot = parsed.snapshot
                } else {
                    // Another mutation occurred while Neon ran — fetch latest merged snapshot
                    await refreshDashboard(showError: false)
                }
                if selectedSessionId == nil || selectedSessionId == sessionId {
                    selectedSessionId = parsed.session.id
                    coachingViewMode = .ai
                }
                let lat = parsed.session.aiCoaching?.latencySec ?? 0
                showToast(String(format: "Gemini 4 Neon coaching ready (%.1fs) · speaker memory updated.", lat))
            } else {
                showToast(Self.extractConciseError(from: res.stderr, fallback: "Gemini 4 Neon coaching unavailable"), isError: true)
            }
        } catch {
            if !Task.isCancelled {
                showToast("Gemini 4 Neon error: \(error.localizedDescription)", isError: true)
            }
        }
    }

    func runDailyAICoaching() async {
        guard !isAnyAIWorkActive && practicePhase == .idle else { return }
        isCoachingDailyAI = true
        let startEpoch = snapshotMutationEpoch
        defer { isCoachingDailyAI = false }

        do {
            let res = try await Self.runCLI(
                cliPath: cliPath,
                projectRoot: projectRoot,
                arguments: ["api", "coach-daily"]
            )
            guard !Task.isCancelled else { return }
            if res.exitCode == 0 {
                let parsed = try JSONDecoder().decode(CoachDailyResponse.self, from: res.stdout)
                if startEpoch == snapshotMutationEpoch {
                    snapshotMutationEpoch += 1
                    snapshot = parsed.snapshot
                } else {
                    await refreshDashboard(showError: false)
                }
                let lat = parsed.review.aiCoaching.latencySec ?? 0
                showToast(String(format: "Gemini 4 Neon daily brief ready (%.1fs) · speaker memory updated.", lat))
            } else {
                showToast(Self.extractConciseError(from: res.stderr, fallback: "Daily Gemini 4 Neon review unavailable"), isError: true)
            }
        } catch {
            if !Task.isCancelled {
                showToast("Daily Neon error: \(error.localizedDescription)", isError: true)
            }
        }
    }

    func startPracticeDrill() async {
        guard practicePhase == .idle && !isBusyAction && !isAnyAIWorkActive else { return }
        practicePhase = .preparing
        elapsedSeconds = 0
        micLevel = 0.0
        snapshotMutationEpoch += 1

        do {
            try await recorder.startRecording()
            practicePhase = .recording
            clockTimer?.invalidate()
            clockTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self = self, self.practicePhase == .recording else { return }
                    self.elapsedSeconds += 1
                }
            }
        } catch {
            practicePhase = .idle
            micLevel = 0.0
            showToast(error.localizedDescription, isError: true)
        }
    }

    func cancelPracticeDrill() {
        clockTimer?.invalidate()
        clockTimer = nil
        recorder.cancelIfActive()
        practicePhase = .idle
        elapsedSeconds = 0
        micLevel = 0.0
        showToast("Drill cancelled — passive Mac recording resumed.")
        Task { await refreshDashboard(showError: false) }
    }

    func finishAndReviewDrill() async {
        guard practicePhase == .recording else { return }
        clockTimer?.invalidate()
        clockTimer = nil

        let completed: BuiltInPracticeRecorder.CompletedRecording
        do {
            completed = try recorder.stopRecording()
        } catch {
            practicePhase = .idle
            micLevel = 0.0
            showToast(error.localizedDescription, isError: true)
            await refreshDashboard(showError: false)
            return
        }

        practicePhase = .analyzing
        micLevel = 0.0
        let drill = activeDrill

        let args = [
            "practice-analyze",
            completed.fileURL.path,
            "--topic", drill.title,
            "--goal", drill.goal,
            "--target-minutes", String(format: "%.1f", drill.targetMinutes),
            "--watchlist", drill.watchlist.joined(separator: ","),
            "--started-at-ms", String(completed.startedAtMs),
            "--ended-at-ms", String(completed.endedAtMs),
            "--json",
        ]

        do {
            let res = try await Self.runCLI(cliPath: cliPath, projectRoot: projectRoot, arguments: args)
            if res.exitCode == 0 {
                let session = try JSONDecoder().decode(PracticeSession.self, from: res.stdout)
                snapshotMutationEpoch += 1
                selectedSessionId = session.id
                practicePhase = .idle
                showToast("Drill analyzed (\(session.wordCount) words · \(String(format: "%.1f", session.fillersPerMin)) fillers/min).")
                await refreshDashboard(showError: false)
                // Launch Track 2 (Gemini 4 Neon AI Coach) asynchronously in parallel without blocking instant deterministic proof
                if snapshot?.aiCoach?.ready == true {
                    launchPracticeAICoaching(for: session.id)
                }
            } else {
                snapshotMutationEpoch += 1
                practicePhase = .idle
                let errMsg = Self.extractConciseError(from: res.stderr, fallback: "Analysis failed")
                let low = errMsg.lowercased()
                if low.contains("no speech") || low.contains("too short") || low.contains("no intelligible") {
                    try? FileManager.default.removeItem(at: completed.fileURL)
                    showToast(errMsg, isError: true)
                } else {
                    // Fail-safe: preserve recording on transient ASR/DB error so nothing is lost
                    showToast("\(errMsg) (recording preserved in data/state/)", isError: true)
                }
                await refreshDashboard(showError: false)
            }
        } catch {
            snapshotMutationEpoch += 1
            practicePhase = .idle
            showToast("Analysis error: \(error.localizedDescription) (recording preserved in data/state/)", isError: true)
            await refreshDashboard(showError: false)
        }
    }

    func copyGeminiPrompt(for session: PracticeSession) async {
        do {
            let res = try await Self.runCLI(
                cliPath: cliPath,
                projectRoot: projectRoot,
                arguments: ["practice-export", String(session.id)]
            )
            if res.exitCode == 0 {
                let parsed = try JSONDecoder().decode(PracticeExportResponse.self, from: res.stdout)
                let pb = NSPasteboard.general
                pb.clearContents()
                pb.setString(parsed.prompt, forType: .string)
                showToast("Copied Gemini coaching prompt to clipboard (also saved to data/datasets/).")
            } else {
                showToast("Failed exporting Gemini prompt.", isError: true)
            }
        } catch {
            showToast("Export error: \(error.localizedDescription)", isError: true)
        }
    }
}
