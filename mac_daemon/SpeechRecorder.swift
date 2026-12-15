// SpeechRecorder.swift — Native macOS Apple-Silicon Silero VAD recorder daemon.
//
// Design guarantees:
//   1. Strictly captures from the built-in MacBook microphone via AVCaptureSession +
//      AVCaptureDevice (verified against CoreAudio kAudioDeviceTransportTypeBuiltIn).
//      NEVER opens AirPods, Bluetooth headsets, AirPlay, virtual mics, or Continuity iPhone mics.
//   2. Runs CoreML Silero VAD v6 (256ms unified model) on Apple Neural Engine (~20 MB RAM, <1% CPU).
//   3. Event-driven Apple Music monitor (com.apple.Music.playerInfo) + Mac speaker playback guard:
//      pauses recording while music/media plays and resumes immediately when paused.
//   4. Writes ZERO bytes during silence; encodes speech chunks natively via AVAudioFile (true M4A)
//      atomically (.tmp-<name>.m4a -> rename) into data/inbox/<start_ms>_<end_ms>_mac_<id>.m4a.
//   5. Releases the mic immediately whenever data/state/paused exists.
//   6. Headless daemon (LSUIElement=true embedded Info.plist): zero Dock/menu-bar icon, zero window.

import AppKit
import AVFoundation
import CoreAudio
import CoreMedia
import CoreML
import Foundation

// MARK: - CLI Configuration

struct RecorderConfig {
    var inboxDir: URL
    var pauseFlagFile: URL
    var practicePauseFlagFile: URL
    var statusFile: URL
    var vadModelURL: URL
    var sourceTag: String = "mac"
    var threshold: Float = 0.50
    var silenceChunksToEnd: Int = 4      // 4 * 256ms = ~1.02s trailing silence
    var preBufferChunks: Int = 2         // 2 * 256ms = 512ms pre-speech ring buffer
    var minSpeechSamples: Int = 9600     // 0.6s @ 16kHz
    var maxSpeechSamples: Int = 720_000  // 45.0s @ 16kHz
    var skipWhenSpeakerPlaying: Bool = true
    var maxSeconds: Double? = nil
    var listDevicesOnly: Bool = false
}

func parseArgs() -> RecorderConfig {
    let home = FileManager.default.homeDirectoryForCurrentUser
    let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    var rootDir = cwd
    var vadModel = home
        .appendingPathComponent("Library/Application Support/FluidAudio/Models/silero-vad-coreml/silero-vad-unified-256ms-v6.0.0.mlmodelc")
    var sourceTag = "mac"
    var threshold: Float = 0.50
    var skipSpeaker = true
    var maxSeconds: Double? = nil
    var listOnly = false

    let args = CommandLine.arguments
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--home":
            if i + 1 < args.count { rootDir = URL(fileURLWithPath: args[i + 1]); i += 1 }
        case "--vad-model":
            if i + 1 < args.count { vadModel = URL(fileURLWithPath: args[i + 1]); i += 1 }
        case "--source":
            if i + 1 < args.count { sourceTag = args[i + 1]; i += 1 }
        case "--threshold":
            if i + 1 < args.count, let v = Float(args[i + 1]) { threshold = v; i += 1 }
        case "--max-seconds":
            if i + 1 < args.count, let v = Double(args[i + 1]) { maxSeconds = v; i += 1 }
        case "--allow-during-speaker-audio":
            skipSpeaker = false
        case "--list-devices":
            listOnly = true
        default:
            break
        }
        i += 1
    }

    return RecorderConfig(
        inboxDir: rootDir.appendingPathComponent("data/inbox"),
        pauseFlagFile: rootDir.appendingPathComponent("data/state/paused"),
        practicePauseFlagFile: rootDir.appendingPathComponent("data/state/practice_pause"),
        statusFile: rootDir.appendingPathComponent("data/state/daemon_status.json"),
        vadModelURL: vadModel,
        sourceTag: sourceTag,
        threshold: threshold,
        skipWhenSpeakerPlaying: skipSpeaker,
        maxSeconds: maxSeconds,
        listDevicesOnly: listOnly
    )
}

func logMsg(_ msg: String) {
    let fmt = ISO8601DateFormatter()
    let line = "[\(fmt.string(from: Date()))] \(msg)\n"
    try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
}

// MARK: - CoreAudio Built-In Mac Mic & Speaker Discovery (NEVER AirPods / Bluetooth)

private let blockedTransports: Set<UInt32> = [
    kAudioDeviceTransportTypeBluetooth,
    kAudioDeviceTransportTypeBluetoothLE,
    kAudioDeviceTransportTypeAirPlay,
    kAudioDeviceTransportTypeVirtual,
    kAudioDeviceTransportTypeAggregate,
]

private let blockedMicKeywords = [
    "airpods", "bluetooth", "headset", "earbuds", "buds", "beats",
    "sony", "bose", "iphone", "continuity", "blackhole", "loopback",
]

func getDeviceStringProperty(_ deviceID: AudioDeviceID, selector: AudioObjectPropertySelector) -> String {
    var addr = AudioObjectPropertyAddress(
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    var cfStr: Unmanaged<CFString>?
    var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    let status = AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &cfStr)
    if status == noErr, let s = cfStr?.takeRetainedValue() {
        return s as String
    }
    return ""
}

func getDeviceTransportType(_ deviceID: AudioDeviceID) -> UInt32 {
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioDevicePropertyTransportType,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    var transport: UInt32 = 0
    var size = UInt32(MemoryLayout<UInt32>.size)
    AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &transport)
    return transport
}

func getDeviceChannels(_ deviceID: AudioDeviceID, scope: AudioObjectPropertyScope) -> Int {
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioDevicePropertyStreamConfiguration,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain
    )
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(deviceID, &addr, 0, nil, &size) == noErr, size > 0 else {
        return 0
    }
    let allocSize = max(Int(size), MemoryLayout<AudioBufferList>.size)
    let rawPtr = UnsafeMutableRawPointer.allocate(byteCount: allocSize, alignment: MemoryLayout<AudioBufferList>.alignment)
    defer { rawPtr.deallocate() }
    var actualSize = size
    guard AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &actualSize, rawPtr) == noErr, actualSize > 0 else {
        return 0
    }
    let bufferList = UnsafeMutableAudioBufferListPointer(rawPtr.assumingMemoryBound(to: AudioBufferList.self))
    return bufferList.reduce(0) { $0 + Int($1.mNumberChannels) }
}

func isDeviceRunningSomewhere(_ deviceID: AudioDeviceID) -> Bool {
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioDevicePropertyDeviceIsRunningSomewhere,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    var running: UInt32 = 0
    var size = UInt32(MemoryLayout<UInt32>.size)
    let status = AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &running)
    return status == noErr && running != 0
}

func enumerateAllAudioDeviceIDs() -> [AudioDeviceID] {
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDevices,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr,
          size > 0 else {
        return []
    }
    let capacity = Int(size) / MemoryLayout<AudioDeviceID>.size
    var ids = [AudioDeviceID](repeating: 0, count: capacity)
    var actualSize = size
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &actualSize, &ids) == noErr else {
        return []
    }
    let actualCount = min(capacity, Int(actualSize) / MemoryLayout<AudioDeviceID>.size)
    return Array(ids.prefix(actualCount))
}

func findBuiltInMacSpeakerID() -> AudioDeviceID? {
    for id in enumerateAllAudioDeviceIDs() {
        if getDeviceChannels(id, scope: kAudioObjectPropertyScopeOutput) <= 0 { continue }
        let transport = getDeviceTransportType(id)
        let name = getDeviceStringProperty(id, selector: kAudioObjectPropertyName).lowercased()
        if transport == kAudioDeviceTransportTypeBuiltIn && !name.contains("headphone") {
            return id
        }
    }
    return nil
}

/// Map CoreAudio device UID -> transportType so AVCaptureDevice selection is 100% transport-verified.
func coreAudioInputTransportByUID() -> [String: UInt32] {
    var map: [String: UInt32] = [:]
    for id in enumerateAllAudioDeviceIDs() {
        if getDeviceChannels(id, scope: kAudioObjectPropertyScopeInput) <= 0 { continue }
        let uid = getDeviceStringProperty(id, selector: kAudioDevicePropertyDeviceUID)
        if !uid.isEmpty {
            map[uid] = getDeviceTransportType(id)
        }
    }
    return map
}

func findBuiltInCaptureMicrophone() -> AVCaptureDevice? {
    let discovery = AVCaptureDevice.DiscoverySession(
        deviceTypes: [.microphone],
        mediaType: .audio,
        position: .unspecified
    )
    let transports = coreAudioInputTransportByUID()
    let devices = discovery.devices

    // Pass 1a: Verified kAudioDeviceTransportTypeBuiltIn internal mic (not External 3.5mm)
    for dev in devices {
        let lower = dev.localizedName.lowercased()
        if blockedMicKeywords.contains(where: { lower.contains($0) }) { continue }
        if transports[dev.uniqueID] == kAudioDeviceTransportTypeBuiltIn && !lower.contains("external") {
            return dev
        }
    }

    // Pass 1b: Any verified kAudioDeviceTransportTypeBuiltIn non-blocked mic
    for dev in devices {
        let lower = dev.localizedName.lowercased()
        if blockedMicKeywords.contains(where: { lower.contains($0) }) { continue }
        if transports[dev.uniqueID] == kAudioDeviceTransportTypeBuiltIn {
            return dev
        }
    }

    // Pass 2: Explicitly named built-in Mac mic while strictly rejecting Bluetooth/AirPlay/Virtual transports
    for dev in devices {
        let lower = dev.localizedName.lowercased()
        let tr = transports[dev.uniqueID] ?? 0
        if blockedMicKeywords.contains(where: { lower.contains($0) }) || blockedTransports.contains(tr) {
            continue
        }
        if lower.contains("macbook") || lower.contains("built-in") || lower.contains("internal microphone") {
            return dev
        }
    }
    return nil
}

// MARK: - CoreML Silero VAD v6 Wrapper (Apple Neural Engine)

final class CoreMLSileroVAD {
    static let chunkSamples = 4096    // 256ms @ 16kHz
    static let contextSamples = 64
    static let inputSamples = 4160    // 64 context + 4096 new
    static let stateSize = 128

    private let model: MLModel
    private var context = [Float](repeating: 0, count: contextSamples)
    private var hiddenState: MLMultiArray
    private var cellState: MLMultiArray
    private let inputArray: MLMultiArray

    init(modelURL: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all // Prefer Apple Neural Engine
        self.model = try MLModel(contentsOf: modelURL, configuration: cfg)
        self.hiddenState = try Self.makeZeroState()
        self.cellState = try Self.makeZeroState()
        self.inputArray = try MLMultiArray(shape: [1, NSNumber(value: Self.inputSamples)], dataType: .float32)
    }

    private static func makeZeroState() throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: [1, NSNumber(value: Self.stateSize)], dataType: .float32)
        let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: Self.stateSize)
        ptr.initialize(repeating: 0, count: Self.stateSize)
        return arr
    }

    func reset() {
        for i in 0..<Self.contextSamples { context[i] = 0 }
        if let h = try? Self.makeZeroState(), let c = try? Self.makeZeroState() {
            hiddenState = h
            cellState = c
        }
    }

    func predictProbability(chunk4096: [Float]) throws -> Float {
        precondition(chunk4096.count == Self.chunkSamples)
        return try autoreleasepool {
            let inPtr = inputArray.dataPointer.bindMemory(to: Float.self, capacity: Self.inputSamples)
            for i in 0..<Self.contextSamples {
                inPtr[i] = context[i]
            }
            chunk4096.withUnsafeBufferPointer { buf in
                if let base = buf.baseAddress {
                    inPtr.advanced(by: Self.contextSamples).update(from: base, count: Self.chunkSamples)
                }
            }
            let tailStart = Self.chunkSamples - Self.contextSamples
            for i in 0..<Self.contextSamples {
                context[i] = chunk4096[tailStart + i]
            }

            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "audio_input": MLFeatureValue(multiArray: inputArray),
                "hidden_state": MLFeatureValue(multiArray: hiddenState),
                "cell_state": MLFeatureValue(multiArray: cellState),
            ])
            let out = try model.prediction(from: provider)
            if let newH = out.featureValue(for: "new_hidden_state")?.multiArrayValue {
                hiddenState = newH
            }
            if let newC = out.featureValue(for: "new_cell_state")?.multiArrayValue {
                cellState = newC
            }
            guard let vadArr = out.featureValue(for: "vad_output")?.multiArrayValue, vadArr.count > 0 else {
                return 0.0
            }
            let prob = vadArr[0].floatValue
            return prob.isFinite ? prob : 0.0
        }
    }
}

// MARK: - Atomic AAC/M4A Chunk Writer (Native AVAudioFile, zero ffmpeg)

func writeChunkAtomically(
    samples: [Float],
    startMs: Int64,
    inboxDir: URL,
    sourceTag: String
) {
    guard !samples.isEmpty else { return }
    let fm = FileManager.default
    try? fm.createDirectory(at: inboxDir, withIntermediateDirectories: true)

    let durationMs = Int64(Double(samples.count) * 1000.0 / 16000.0)
    let endMs = startMs + max(1, durationMs)
    let cid = UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(8).lowercased()
    let cleanSource = sourceTag.lowercased().filter { $0.isLetter || $0.isNumber || $0 == "-" }
    let finalName = "\(startMs)_\(endMs)_\(cleanSource.isEmpty ? "mac" : cleanSource)_\(cid).m4a"
    let finalURL = inboxDir.appendingPathComponent(finalName)
    let tmpURL = inboxDir.appendingPathComponent(".tmp-\(finalName)")

    let pcmFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    guard let pcmBuf = AVAudioPCMBuffer(pcmFormat: pcmFormat, frameCapacity: AVAudioFrameCount(samples.count)) else {
        return
    }
    pcmBuf.frameLength = AVAudioFrameCount(samples.count)
    if let dst = pcmBuf.floatChannelData?[0] {
        for i in 0..<samples.count {
            let v = samples[i]
            dst[i] = v.isFinite ? max(-1.0, min(1.0, v)) : 0.0
        }
    }

    let settings: [String: Any] = [
        AVFormatIDKey: kAudioFormatMPEG4AAC,
        AVSampleRateKey: 16000.0,
        AVNumberOfChannelsKey: 1,
        AVEncoderBitRateKey: 24000,
    ]

    do {
        try autoreleasepool {
            let file = try AVAudioFile(
                forWriting: tmpURL,
                settings: settings,
                commonFormat: .pcmFormatFloat32,
                interleaved: false
            )
            try file.write(from: pcmBuf)
            if #available(macOS 15.0, *) {
                file.close()
            }
        }
        if rename(tmpURL.path, finalURL.path) != 0 {
            try fm.moveItem(at: tmpURL, to: finalURL)
        }
        let sec = Double(samples.count) / 16000.0
        logMsg(String(format: "Saved %@ (%.1fs)", finalName, sec))
    } catch {
        try? fm.removeItem(at: tmpURL)
        logMsg("Failed writing chunk \(finalName): \(error)")
    }
}

// MARK: - Apple Music Event-Driven Playback Monitor (Zero Polling Overhead)

final class AppleMusicMonitor {
    private let lock = NSLock()
    private var playing: Bool = false
    private var hasReceivedNotification: Bool = false
    private var observer: NSObjectProtocol?

    init() {
        observer = DistributedNotificationCenter.default().addObserver(
            forName: NSNotification.Name("com.apple.Music.playerInfo"),
            object: nil,
            queue: nil
        ) { [weak self] note in
            guard let self = self else { return }
            let state = (note.userInfo?["Player State"] as? String)?.lowercased() ?? ""
            let isPlayingNow = (state == "playing")
            self.lock.lock()
            let changed = (self.playing != isPlayingNow)
            self.playing = isPlayingNow
            self.hasReceivedNotification = true
            self.lock.unlock()
            if changed {
                logMsg("Apple Music state changed -> \(state.isEmpty ? "unknown" : state)")
            }
        }
        DispatchQueue.global(qos: .utility).async { [weak self] in
            guard let self = self else { return }
            let initial = Self.queryInitialState(timeoutSeconds: 2.0)
            self.lock.lock()
            if !self.hasReceivedNotification {
                self.playing = initial
            }
            self.lock.unlock()
            if initial {
                logMsg("Initial Apple Music state -> playing")
            }
        }
    }

    deinit {
        if let obs = observer {
            DistributedNotificationCenter.default().removeObserver(obs)
        }
    }

    var isPlaying: Bool {
        lock.lock()
        let cur = playing
        lock.unlock()
        if !cur {
            return false
        }
        if NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.Music").isEmpty {
            lock.lock()
            playing = false
            lock.unlock()
            return false
        }
        return true
    }

    private static func queryInitialState(timeoutSeconds: Double) -> Bool {
        if NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.Music").isEmpty {
            return false
        }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        proc.arguments = [
            "-e", "if application \"Music\" is running then",
            "-e", "tell application \"Music\" to return (player state as string)",
            "-e", "else",
            "-e", "return \"not_running\"",
            "-e", "end if",
        ]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = FileHandle.nullDevice

        do {
            try proc.run()
        } catch {
            return false
        }

        let doneSem = DispatchSemaphore(value: 0)
        var captured = Data()
        DispatchQueue.global(qos: .utility).async {
            captured = pipe.fileHandleForReading.readDataToEndOfFile()
            doneSem.signal()
        }

        let waitResult = doneSem.wait(timeout: .now() + timeoutSeconds)
        if waitResult == .timedOut {
            if proc.isRunning { proc.terminate() }
            return false
        }
        proc.waitUntilExit()
        let out = String(data: captured, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return out == "playing"
    }
}

// MARK: - Native AVCaptureSession Daemon Controller (Zero Deprecation Warnings)

final class NativeMacRecorder: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate {
    private let config: RecorderConfig
    private let vad: CoreMLSileroVAD
    private let appleMusic: AppleMusicMonitor?
    private let processingQueue = DispatchQueue(label: "com.devang.speechimprover.vad", qos: .utility)
    private let writerQueue = DispatchQueue(label: "com.devang.speechimprover.writer", qos: .utility)

    private let stateLock = NSLock()
    private var captureSession: AVCaptureSession?
    private var isSessionActive = false
    private var stopRequested = false
    private var cachedSpeakerID: AudioDeviceID?
    private var lastSpeakerLookup: Date = .distantPast
    private var micAuthLogged = false

    // VAD state (accessed exclusively on processingQueue)
    private static let rmsGateThresholdSq: Float = 0.0020 * 0.0020 // ~-54 dBFS conservative dead-silence floor
    private static let peakGateThreshold: Float = 0.007 // ~-43 dBFS
    private static let vadHangoverChunks: Int = 4 // ~1.0s keep-warm after sound drops below gate
    private var pendingSamples: [Float] = []
    private var pendingReadIndex: Int = 0
    private var preRing: [[Float]] = []
    private var activeSpeech: [Float] = []
    private var inSpeech = false
    private var silenceRun = 0
    private var hangoverChunks = 0
    private var vadGated = false
    private var chunkStartMs: Int64 = 0
    private var idleChunks = 0
    private var lastFrameWallMs: Int64 = 0

    init(config: RecorderConfig) throws {
        self.config = config
        self.vad = try CoreMLSileroVAD(modelURL: config.vadModelURL)
        self.appleMusic = config.skipWhenSpeakerPlaying ? AppleMusicMonitor() : nil
        super.init()
    }

    func requestStop() {
        stateLock.lock()
        stopRequested = true
        stateLock.unlock()
    }

    private func isStopRequested() -> Bool {
        stateLock.lock()
        let v = stopRequested
        stateLock.unlock()
        return v
    }

    private var lastStatusState: String = ""
    private var lastStatusWrite: Date = .distantPast
    private var currentMicName: String = "MacBook Air Microphone"

    private func isUserPaused() -> Bool {
        FileManager.default.fileExists(atPath: config.pauseFlagFile.path)
    }

    private func isPracticePaused() -> Bool {
        let fm = FileManager.default
        guard fm.fileExists(atPath: config.practicePauseFlagFile.path) else { return false }
        guard let data = try? Data(contentsOf: config.practicePauseFlagFile),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let pid = obj["pid"] as? Int32, pid > 0 else {
            // practice_pause is written atomically; unreadable/corrupt or invalid PID is stale
            try? fm.removeItem(at: config.practicePauseFlagFile)
            return false
        }
        if kill(pid, 0) == 0 || errno == EPERM {
            return true
        }
        // Owner app exited without cleanup — remove stale lock safely
        try? fm.removeItem(at: config.practicePauseFlagFile)
        if let managed = obj["managed_paused_flag"] as? Bool, managed {
            try? fm.removeItem(at: config.pauseFlagFile)
        }
        return false
    }

    private func writeStatus(_ state: String, force: Bool = false) {
        let now = Date()
        if !force && state == lastStatusState && now.timeIntervalSince(lastStatusWrite) < 15.0 {
            return
        }
        lastStatusState = state
        lastStatusWrite = now
        let fm = FileManager.default
        let dir = config.statusFile.deletingLastPathComponent()
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let payload: [String: Any] = [
            "pid": Int(getpid()),
            "state": state,
            "mic_name": currentMicName,
            "updated_at_ms": Int64(now.timeIntervalSince1970 * 1000.0),
        ]
        guard let jsonData = try? JSONSerialization.data(withJSONObject: payload, options: []) else { return }
        let tmp = dir.appendingPathComponent(".tmp-daemon_status.json")
        do {
            try jsonData.write(to: tmp, options: .atomic)
            if rename(tmp.path, config.statusFile.path) != 0 {
                try? fm.removeItem(at: config.statusFile)
                try fm.moveItem(at: tmp, to: config.statusFile)
            }
        } catch {
            try? fm.removeItem(at: tmp)
        }
    }

    private func isBuiltInSpeakerPlayingCached() -> Bool {
        let now = Date()
        if cachedSpeakerID == nil || now.timeIntervalSince(lastSpeakerLookup) >= 10.0 {
            cachedSpeakerID = findBuiltInMacSpeakerID()
            lastSpeakerLookup = now
        }
        guard let spk = cachedSpeakerID else { return false }
        return isDeviceRunningSomewhere(spk)
    }

    private func ensureMicPermission() -> Bool {
        let auth = AVCaptureDevice.authorizationStatus(for: .audio)
        switch auth {
        case .authorized:
            return true
        case .notDetermined:
            if !micAuthLogged {
                logMsg("Requesting macOS Microphone permission for built-in Mac mic...")
                micAuthLogged = true
            }
            let sem = DispatchSemaphore(value: 0)
            var granted = false
            AVCaptureDevice.requestAccess(for: .audio) { ok in
                granted = ok
                sem.signal()
            }
            _ = sem.wait(timeout: .now() + 30.0)
            if !granted {
                logMsg("Microphone permission was not granted yet; grant access in System Settings -> Privacy & Security -> Microphone.")
            }
            return granted
        case .denied, .restricted:
            if !micAuthLogged {
                logMsg("ERROR: macOS Microphone permission is \(auth == .denied ? "DENIED" : "RESTRICTED"). Grant access in System Settings -> Privacy & Security -> Microphone.")
                micAuthLogged = true
            }
            return false
        @unknown default:
            return false
        }
    }

    private func startCapture() -> Bool {
        guard ensureMicPermission() else {
            writeStatus("permission_denied", force: true)
            return false
        }
        guard let builtIn = findBuiltInCaptureMicrophone() else {
            writeStatus("no_mic", force: true)
            logMsg("ERROR: Built-in MacBook microphone not found (refusing to use AirPods/Bluetooth).")
            return false
        }

        let session = AVCaptureSession()
        session.beginConfiguration()

        do {
            let input = try AVCaptureDeviceInput(device: builtIn)
            guard session.canAddInput(input) else {
                logMsg("ERROR: AVCaptureSession rejected input for '\(builtIn.localizedName)'.")
                session.commitConfiguration()
                return false
            }
            session.addInput(input)
        } catch {
            logMsg("ERROR: Failed creating AVCaptureDeviceInput for '\(builtIn.localizedName)': \(error)")
            session.commitConfiguration()
            return false
        }

        let output = AVCaptureAudioDataOutput()
        output.audioSettings = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: 16000.0,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: false,
        ]
        output.setSampleBufferDelegate(self, queue: processingQueue)

        guard session.canAddOutput(output) else {
            logMsg("ERROR: AVCaptureSession rejected AVCaptureAudioDataOutput.")
            session.commitConfiguration()
            return false
        }
        session.addOutput(output)
        session.commitConfiguration()
        session.startRunning()

        guard session.isRunning else {
            logMsg("ERROR: AVCaptureSession failed to enter running state.")
            return false
        }

        stateLock.lock()
        captureSession = session
        isSessionActive = true
        currentMicName = builtIn.localizedName
        stateLock.unlock()
        writeStatus("listening", force: true)
        logMsg("Listening on built-in mic '\(builtIn.localizedName)' (uid=\(builtIn.uniqueID), AirPods excluded)")
        return true
    }

    private func stopCapture(flush: Bool) {
        stateLock.lock()
        let session = captureSession
        captureSession = nil
        isSessionActive = false
        stateLock.unlock()

        session?.stopRunning()
        processingQueue.sync {
            if flush {
                flushActiveSpeechLocked()
            }
            resetVadStateLocked()
        }
    }

    // Delivered directly on processingQueue as 16kHz mono Float32 PCM
    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { return }
        var totalLength = 0
        var dataPtr: UnsafeMutablePointer<Int8>?
        let status = CMBlockBufferGetDataPointer(
            blockBuffer,
            atOffset: 0,
            lengthAtOffsetOut: nil,
            totalLengthOut: &totalLength,
            dataPointerOut: &dataPtr
        )
        guard status == kCMBlockBufferNoErr, totalLength >= MemoryLayout<Float>.size, let raw = dataPtr else {
            return
        }
        let sampleCount = totalLength / MemoryLayout<Float>.size
        let floatPtr = UnsafeRawPointer(raw).assumingMemoryBound(to: Float.self)
        let samples = Array(UnsafeBufferPointer(start: floatPtr, count: sampleCount))
        let nowMs = Int64(Date().timeIntervalSince1970 * 1000.0)
        ingestSamplesLocked(samples, arrivalWallMs: nowMs)
    }

    private func resetVadStateLocked() {
        pendingSamples.removeAll(keepingCapacity: true)
        pendingReadIndex = 0
        preRing.removeAll(keepingCapacity: true)
        activeSpeech.removeAll(keepingCapacity: true)
        inSpeech = false
        silenceRun = 0
        hangoverChunks = 0
        vadGated = false
        idleChunks = 0
        lastFrameWallMs = 0
        vad.reset()
    }

    private func flushActiveSpeechLocked() {
        if inSpeech && activeSpeech.count >= config.minSpeechSamples {
            let pcm = activeSpeech
            let startMs = chunkStartMs
            let inbox = config.inboxDir
            let src = config.sourceTag
            writerQueue.async {
                writeChunkAtomically(samples: pcm, startMs: startMs, inboxDir: inbox, sourceTag: src)
            }
        }
        activeSpeech.removeAll(keepingCapacity: true)
        inSpeech = false
        silenceRun = 0
    }

    private func chunkExceedsEnergyGate(_ chunk: [Float]) -> Bool {
        guard !chunk.isEmpty else { return false }
        var sumSq: Float = 0.0
        var peak: Float = 0.0
        var finiteCount: Int = 0
        for s in chunk where s.isFinite {
            let a = abs(s)
            if a > peak { peak = a }
            sumSq += s * s
            finiteCount += 1
        }
        guard finiteCount > 0 else { return false }
        if peak >= Self.peakGateThreshold { return true }
        return (sumSq / Float(finiteCount)) >= Self.rmsGateThresholdSq
    }

    private func ingestSamplesLocked(_ samples: [Float], arrivalWallMs: Int64) {
        if lastFrameWallMs > 0 && abs(arrivalWallMs - lastFrameWallMs) > 2000 {
            logMsg("Clock gap detected (\(arrivalWallMs - lastFrameWallMs)ms); flushing & resetting VAD")
            flushActiveSpeechLocked()
            resetVadStateLocked()
        }
        lastFrameWallMs = arrivalWallMs
        pendingSamples.append(contentsOf: samples)

        let chunkLen = CoreMLSileroVAD.chunkSamples
        while pendingSamples.count - pendingReadIndex >= chunkLen {
            let chunk = Array(pendingSamples[pendingReadIndex..<(pendingReadIndex + chunkLen)])
            pendingReadIndex += chunkLen
            if pendingReadIndex >= 32768 {
                pendingSamples.removeFirst(pendingReadIndex)
                pendingReadIndex = 0
            }

            let prob: Float
            let shouldRunVAD: Bool
            if inSpeech {
                shouldRunVAD = true
                hangoverChunks = Self.vadHangoverChunks
            } else if chunkExceedsEnergyGate(chunk) {
                shouldRunVAD = true
                hangoverChunks = Self.vadHangoverChunks
            } else if hangoverChunks > 0 {
                hangoverChunks -= 1
                shouldRunVAD = true
            } else {
                shouldRunVAD = false
            }

            if shouldRunVAD {
                do {
                    var warmProb: Float = 0.0
                    if vadGated {
                        vadGated = false
                        // Seed 64-sample context & LSTM cleanly from the preceding gated chunk
                        if let prevChunk = preRing.last {
                            warmProb = try vad.predictProbability(chunk4096: prevChunk)
                        }
                    }
                    let curProb = try vad.predictProbability(chunk4096: chunk)
                    prob = max(warmProb, curProb)
                } catch {
                    logMsg("CoreML VAD prediction error: \(error)")
                    vad.reset()
                    vadGated = false
                    continue
                }
            } else {
                if !vadGated {
                    // Reset LSTM & 64-sample context once on entering dead silence (no idle realloc churn)
                    vad.reset()
                    vadGated = true
                    idleChunks = 0
                }
                prob = 0.0
            }

            let isSpeechNow = prob >= config.threshold
            if !inSpeech {
                if isSpeechNow {
                    inSpeech = true
                    silenceRun = 0
                    idleChunks = 0
                    let preMs = Int64((preRing.count + 1) * 256)
                    let pendingTailSamples = pendingSamples.count - pendingReadIndex
                    let pendingTailMs = Int64(Double(pendingTailSamples) * 1000.0 / 16000.0)
                    chunkStartMs = arrivalWallMs - preMs - pendingTailMs
                    for pre in preRing {
                        activeSpeech.append(contentsOf: pre)
                    }
                    activeSpeech.append(contentsOf: chunk)
                    preRing.removeAll(keepingCapacity: true)
                } else {
                    preRing.append(chunk)
                    if preRing.count > config.preBufferChunks {
                        preRing.removeFirst()
                    }
                    if shouldRunVAD {
                        idleChunks += 1
                        if idleChunks >= 80 {
                            vad.reset()
                            idleChunks = 0
                        }
                    }
                }
            } else {
                activeSpeech.append(contentsOf: chunk)
                if isSpeechNow {
                    silenceRun = 0
                } else {
                    silenceRun += 1
                }
                if silenceRun >= config.silenceChunksToEnd || activeSpeech.count >= config.maxSpeechSamples {
                    flushActiveSpeechLocked()
                }
            }
        }
    }

    private func pumpRunLoop(_ seconds: TimeInterval) {
        RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(seconds))
    }

    func run() {
        let startTime = Date()
        var pausedForMedia = false
        var speakerActiveSince: Date? = nil
        var mediaQuietSince: Date? = nil
        let speakerOnsetDebounceSec: TimeInterval = 0.8
        let mediaResumeDebounceSec: TimeInterval = 0.6

        while !isStopRequested() {
            if let maxSec = config.maxSeconds, Date().timeIntervalSince(startTime) >= maxSec {
                break
            }

            stateLock.lock()
            let runningNow = isSessionActive
            let actuallyRunning = captureSession?.isRunning ?? false
            stateLock.unlock()

            let practicePaused = isPracticePaused()
            let userPaused = !practicePaused && isUserPaused()
            if practicePaused || userPaused {
                if runningNow {
                    logMsg(practicePaused ? "Practice session active; releasing built-in Mac mic." : "Paused flag detected; releasing built-in Mac mic.")
                    stopCapture(flush: true)
                }
                writeStatus(practicePaused ? "practice" : "paused_user")
                pumpRunLoop(0.25)
                continue
            }

            let musicPlaying = config.skipWhenSpeakerPlaying && (appleMusic?.isPlaying ?? false)
            let rawSpeakerPlaying = config.skipWhenSpeakerPlaying && isBuiltInSpeakerPlayingCached()

            var speakerSustained = false
            if rawSpeakerPlaying {
                if speakerActiveSince == nil { speakerActiveSince = Date() }
                speakerSustained = Date().timeIntervalSince(speakerActiveSince!) >= speakerOnsetDebounceSec
            } else {
                speakerActiveSince = nil
            }

            if musicPlaying || speakerSustained {
                mediaQuietSince = nil
                if runningNow {
                    let why = musicPlaying ? "Apple Music playing" : "Mac speaker audio playing"
                    logMsg("\(why); pausing mic capture until audio stops.")
                    stopCapture(flush: true)
                }
                writeStatus(musicPlaying ? "paused_music" : "paused_speaker")
                pausedForMedia = true
                pumpRunLoop(0.25)
                continue
            } else if pausedForMedia {
                let now = Date()
                if mediaQuietSince == nil {
                    mediaQuietSince = now
                    pumpRunLoop(0.15)
                    continue
                }
                if now.timeIntervalSince(mediaQuietSince!) < mediaResumeDebounceSec {
                    pumpRunLoop(0.15)
                    continue
                }
                pausedForMedia = false
                mediaQuietSince = nil
                logMsg("Music/speaker paused; resuming built-in Mac mic capture immediately.")
            }

            if runningNow && !actuallyRunning {
                logMsg("AVCaptureSession stopped unexpectedly; restarting on built-in Mac mic.")
                stopCapture(flush: true)
                pumpRunLoop(0.50)
                continue
            }

            if !runningNow {
                if !startCapture() {
                    pumpRunLoop(3.0)
                    continue
                }
            } else {
                writeStatus("listening")
            }
            pumpRunLoop(0.20)
        }

        stopCapture(flush: true)
        writerQueue.sync {} // Drain all pending .m4a writes cleanly before exit
        logMsg("Native Mac recorder exited cleanly.")
    }
}

// MARK: - Entry Point

let cfg = parseArgs()

if cfg.listDevicesOnly {
    let transports = coreAudioInputTransportByUID()
    let discovery = AVCaptureDevice.DiscoverySession(
        deviceTypes: [.microphone],
        mediaType: .audio,
        position: .unspecified
    )
    let selected = findBuiltInCaptureMicrophone()
    for dev in discovery.devices {
        let tr = transports[dev.uniqueID] ?? 0
        let marker = (dev.uniqueID == selected?.uniqueID) ? " [SELECTED BUILT-IN]" : ""
        print("IN  uid=\(dev.uniqueID) transport=0x\(String(tr, radix: 16)) name=\"\(dev.localizedName)\"\(marker)")
    }
    if let spk = findBuiltInMacSpeakerID() {
        let spkName = getDeviceStringProperty(spk, selector: kAudioObjectPropertyName)
        let playing = isDeviceRunningSomewhere(spk)
        print("OUT id=\(spk) name=\"\(spkName)\" playing=\(playing) [MONITORED FOR MUSIC SKIP]")
    }
    exit(0)
}

guard FileManager.default.fileExists(atPath: cfg.vadModelURL.path) else {
    logMsg("ERROR: CoreML Silero VAD model not found at \(cfg.vadModelURL.path)")
    exit(1)
}

do {
    let recorder = try NativeMacRecorder(config: cfg)
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let sigIntSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
    sigIntSrc.setEventHandler { recorder.requestStop() }
    sigIntSrc.resume()
    let sigTermSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
    sigTermSrc.setEventHandler { recorder.requestStop() }
    sigTermSrc.resume()

    withExtendedLifetime((sigIntSrc, sigTermSrc)) {
        recorder.run()
    }
} catch {
    logMsg("FATAL: \(error)")
    exit(1)
}
