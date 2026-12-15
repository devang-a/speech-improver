import AVFoundation
import CoreAudio
import CoreMedia
import Foundation

/// Strictly captures 16 kHz mono audio from the built-in MacBook microphone
/// (NEVER AirPods, Bluetooth headsets, AirPlay, virtual mics, or Continuity iPhone mics)
/// for Focused Practice Mode, while cleanly coordinating a temporary pause of the passive daemon.
final class BuiltInPracticeRecorder: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate, @unchecked Sendable {
    enum RecorderError: LocalizedError {
        case permissionDenied
        case builtInMicNotFound
        case sessionConfigFailed(String)
        case outputFileFailed(String)
        case noAudioCaptured

        var errorDescription: String? {
            switch self {
            case .permissionDenied:
                return "Microphone permission is required. Enable Speech Improver in System Settings → Privacy & Security → Microphone."
            case .builtInMicNotFound:
                return "Built-in Mac microphone not found (AirPods/Bluetooth microphones are intentionally blocked)."
            case .sessionConfigFailed(let msg):
                return "Could not start microphone capture: \(msg)"
            case .outputFileFailed(let msg):
                return "Could not create practice audio file: \(msg)"
            case .noAudioCaptured:
                return "No audio samples were captured during the drill."
            }
        }
    }

    struct CompletedRecording: Sendable {
        let fileURL: URL
        let startedAtMs: Int64
        let endedAtMs: Int64
        let durationSec: Double
    }

    private let stateDir: URL
    private let audioQueue = DispatchQueue(label: "com.devang.speechimprover.practice.audio", qos: .userInitiated)
    private let lock = NSLock()

    private var captureSession: AVCaptureSession?
    private var audioFile: AVAudioFile?
    private var tmpFileURL: URL?
    private var finalFileURL: URL?
    private var startedAtMs: Int64 = 0
    private var samplesWritten: Int64 = 0
    private var managedPausedFlag: Bool = false
    private var hasPracticePauseLock: Bool = false
    private var isRecordingActive: Bool = false
    private var lastLevelEmitTime: TimeInterval = 0

    var onLevelUpdate: (@Sendable (Float) -> Void)?

    private static let blockedTransports: Set<UInt32> = [
        kAudioDeviceTransportTypeBluetooth,
        kAudioDeviceTransportTypeBluetoothLE,
        kAudioDeviceTransportTypeAirPlay,
        kAudioDeviceTransportTypeVirtual,
        kAudioDeviceTransportTypeAggregate,
    ]

    private static let blockedMicKeywords = [
        "airpods", "bluetooth", "headset", "earbuds", "buds", "beats",
        "sony", "bose", "iphone", "continuity", "blackhole", "loopback",
    ]

    init(projectRoot: URL) {
        self.stateDir = projectRoot.appendingPathComponent("data/state", isDirectory: true)
        super.init()
    }

    deinit {
        cancelIfActive()
    }

    // MARK: - CoreAudio Built-In Mac Mic Discovery (mirrors SpeechRecorder.swift)

    private static func getDeviceStringProperty(_ deviceID: AudioDeviceID, selector: AudioObjectPropertySelector) -> String {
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

    private static func getDeviceTransportType(_ deviceID: AudioDeviceID) -> UInt32 {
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

    private static func getDeviceInputChannels(_ deviceID: AudioDeviceID) -> Int {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamConfiguration,
            mScope: kAudioObjectPropertyScopeInput,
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

    private static func coreAudioInputTransportByUID() -> [String: UInt32] {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr,
              size > 0 else {
            return [:]
        }
        let capacity = Int(size) / MemoryLayout<AudioDeviceID>.size
        var ids = [AudioDeviceID](repeating: 0, count: capacity)
        var actualSize = size
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &actualSize, &ids) == noErr else {
            return [:]
        }
        let count = min(capacity, Int(actualSize) / MemoryLayout<AudioDeviceID>.size)
        var map: [String: UInt32] = [:]
        for id in ids.prefix(count) {
            if getDeviceInputChannels(id) <= 0 { continue }
            let uid = getDeviceStringProperty(id, selector: kAudioDevicePropertyDeviceUID)
            if !uid.isEmpty {
                map[uid] = getDeviceTransportType(id)
            }
        }
        return map
    }

    static func findBuiltInCaptureMicrophone() -> AVCaptureDevice? {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.microphone],
            mediaType: .audio,
            position: .unspecified
        )
        let transports = coreAudioInputTransportByUID()
        let devices = discovery.devices

        for dev in devices {
            let lower = dev.localizedName.lowercased()
            if blockedMicKeywords.contains(where: { lower.contains($0) }) { continue }
            if transports[dev.uniqueID] == kAudioDeviceTransportTypeBuiltIn && !lower.contains("external") {
                return dev
            }
        }
        for dev in devices {
            let lower = dev.localizedName.lowercased()
            if blockedMicKeywords.contains(where: { lower.contains($0) }) { continue }
            if transports[dev.uniqueID] == kAudioDeviceTransportTypeBuiltIn {
                return dev
            }
        }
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

    // MARK: - Passive Daemon Handoff

    private var pauseFlagURL: URL { stateDir.appendingPathComponent("paused") }
    private var practicePauseURL: URL { stateDir.appendingPathComponent("practice_pause") }
    private var daemonStatusURL: URL { stateDir.appendingPathComponent("daemon_status.json") }

    private func daemonSupportsPracticeFlag() -> Bool {
        guard let data = try? Data(contentsOf: daemonStatusURL),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let updatedMs = obj["updated_at_ms"] as? Int64 else {
            return false
        }
        let ageSec = (Date().timeIntervalSince1970 * 1000.0 - Double(updatedMs)) / 1000.0
        return ageSec <= 90.0
    }

    private func acquirePassiveDaemonPause() {
        let fm = FileManager.default
        try? fm.createDirectory(at: stateDir, withIntermediateDirectories: true)

        let alreadyPausedByUser = fm.fileExists(atPath: pauseFlagURL.path)
        let needsLegacyPauseFlag = !alreadyPausedByUser && !daemonSupportsPracticeFlag()

        let meta: [String: Any] = [
            "pid": Int(getpid()),
            "started_at_ms": Int64(Date().timeIntervalSince1970 * 1000.0),
            "managed_paused_flag": needsLegacyPauseFlag,
        ]
        if let jsonData = try? JSONSerialization.data(withJSONObject: meta, options: []) {
            try? jsonData.write(to: practicePauseURL, options: .atomic)
        }
        if needsLegacyPauseFlag {
            let ts = "\(Int(Date().timeIntervalSince1970))\n"
            try? ts.data(using: .utf8)?.write(to: pauseFlagURL, options: .atomic)
        }
        lock.withLock {
            managedPausedFlag = needsLegacyPauseFlag
            hasPracticePauseLock = true
        }
    }

    func releasePassiveDaemonPause() {
        let (owned, managed) = lock.withLock { () -> (Bool, Bool) in
            let wasOwned = hasPracticePauseLock
            let wasManaged = managedPausedFlag
            hasPracticePauseLock = false
            managedPausedFlag = false
            return (wasOwned, wasManaged)
        }
        guard owned else { return }

        let fm = FileManager.default
        let myPid = Int(getpid())
        var fileManaged = managed
        var ownedByCurrentPid = true
        if let data = try? Data(contentsOf: practicePauseURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let filePid = obj["pid"] as? Int, filePid != myPid {
                ownedByCurrentPid = false
            }
            if let flag = obj["managed_paused_flag"] as? Bool {
                fileManaged = fileManaged || flag
            }
        }
        guard ownedByCurrentPid else { return }
        try? fm.removeItem(at: practicePauseURL)
        if fileManaged {
            try? fm.removeItem(at: pauseFlagURL)
        }
    }

    // MARK: - Recording Lifecycle

    static func requestMicPermission() async -> Bool {
        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        switch status {
        case .authorized:
            return true
        case .notDetermined:
            return await withCheckedContinuation { cont in
                AVCaptureDevice.requestAccess(for: .audio) { ok in
                    cont.resume(returning: ok)
                }
            }
        default:
            return false
        }
    }

    func startRecording() async throws {
        guard await Self.requestMicPermission() else {
            throw RecorderError.permissionDenied
        }
        guard let builtInMic = Self.findBuiltInCaptureMicrophone() else {
            throw RecorderError.builtInMicNotFound
        }

        // Pause passive daemon cleanly and wait briefly for it to release mic
        acquirePassiveDaemonPause()
        do {
            try await Task.sleep(nanoseconds: 380_000_000)
            try Task.checkCancellation()
        } catch {
            releasePassiveDaemonPause()
            throw error
        }

        // Configure AVCaptureSession BEFORE opening output AVAudioFile
        let session = AVCaptureSession()
        session.beginConfiguration()
        do {
            let input = try AVCaptureDeviceInput(device: builtInMic)
            guard session.canAddInput(input) else {
                session.commitConfiguration()
                releasePassiveDaemonPause()
                throw RecorderError.sessionConfigFailed("Session rejected built-in mic input.")
            }
            session.addInput(input)
        } catch {
            session.commitConfiguration()
            releasePassiveDaemonPause()
            throw RecorderError.sessionConfigFailed(error.localizedDescription)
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
        output.setSampleBufferDelegate(self, queue: audioQueue)
        guard session.canAddOutput(output) else {
            session.commitConfiguration()
            releasePassiveDaemonPause()
            throw RecorderError.sessionConfigFailed("Session rejected audio output.")
        }
        session.addOutput(output)
        session.commitConfiguration()

        if Task.isCancelled {
            releasePassiveDaemonPause()
            throw CancellationError()
        }

        let fm = FileManager.default
        try? fm.createDirectory(at: stateDir, withIntermediateDirectories: true)
        let nowMs = Int64(Date().timeIntervalSince1970 * 1000.0)
        let uid = UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(8).lowercased()
        let finalURL = stateDir.appendingPathComponent("practice_\(nowMs)_\(uid).m4a")
        let tmpURL = stateDir.appendingPathComponent(".tmp-practice_\(nowMs)_\(uid).m4a")

        let outSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: 16000.0,
            AVNumberOfChannelsKey: 1,
            AVEncoderBitRateKey: 32000,
        ]

        let avFile: AVAudioFile
        do {
            avFile = try AVAudioFile(
                forWriting: tmpURL,
                settings: outSettings,
                commonFormat: .pcmFormatFloat32,
                interleaved: false
            )
        } catch {
            releasePassiveDaemonPause()
            throw RecorderError.outputFileFailed(error.localizedDescription)
        }

        audioQueue.sync {
            self.audioFile = avFile
            self.tmpFileURL = tmpURL
            self.finalFileURL = finalURL
            self.samplesWritten = 0
            self.startedAtMs = nowMs
            self.lastLevelEmitTime = 0
        }

        session.startRunning()
        guard session.isRunning else {
            audioQueue.sync {
                if #available(macOS 15.0, *) {
                    self.audioFile?.close()
                }
                self.audioFile = nil
                self.tmpFileURL = nil
                self.finalFileURL = nil
            }
            try? fm.removeItem(at: tmpURL)
            releasePassiveDaemonPause()
            throw RecorderError.sessionConfigFailed("AVCaptureSession failed to start.")
        }

        lock.withLock {
            self.captureSession = session
            self.isRecordingActive = true
        }
    }

    func stopRecording() throws -> CompletedRecording {
        lock.lock()
        let session = captureSession
        captureSession = nil
        isRecordingActive = false
        lock.unlock()

        session?.stopRunning()
        defer { releasePassiveDaemonPause() }

        let endMs = Int64(Date().timeIntervalSince1970 * 1000.0)
        var outTmp: URL?
        var outFinal: URL?
        var outStart: Int64 = 0
        var outSamples: Int64 = 0

        audioQueue.sync {
            if #available(macOS 15.0, *) {
                self.audioFile?.close()
            }
            self.audioFile = nil
            outTmp = self.tmpFileURL
            outFinal = self.finalFileURL
            outStart = self.startedAtMs
            outSamples = self.samplesWritten
            self.tmpFileURL = nil
            self.finalFileURL = nil
        }

        onLevelUpdate?(0.0)

        guard let tmp = outTmp, let final = outFinal, outSamples >= 6400 else {
            if let tmp = outTmp {
                try? FileManager.default.removeItem(at: tmp)
            }
            throw RecorderError.noAudioCaptured
        }

        if rename(tmp.path, final.path) != 0 {
            try FileManager.default.moveItem(at: tmp, to: final)
        }
        return CompletedRecording(
            fileURL: final,
            startedAtMs: outStart,
            endedAtMs: endMs,
            durationSec: Double(outSamples) / 16000.0
        )
    }

    func cancelIfActive() {
        lock.lock()
        let wasActive = isRecordingActive
        let session = captureSession
        captureSession = nil
        isRecordingActive = false
        lock.unlock()

        session?.stopRunning()
        audioQueue.sync {
            if #available(macOS 15.0, *) {
                self.audioFile?.close()
            }
            self.audioFile = nil
            if let tmp = self.tmpFileURL {
                try? FileManager.default.removeItem(at: tmp)
            }
            self.tmpFileURL = nil
            self.finalFileURL = nil
            self.samplesWritten = 0
        }
        if wasActive {
            onLevelUpdate?(0.0)
        }
        releasePassiveDaemonPause()
    }

    // MARK: - AVCaptureAudioDataOutputSampleBufferDelegate (audioQueue)

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let file = audioFile,
              let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else {
            return
        }
        var totalLength = 0
        var dataPtr: UnsafeMutablePointer<Int8>?
        let status = CMBlockBufferGetDataPointer(
            blockBuffer,
            atOffset: 0,
            lengthAtOffsetOut: nil,
            totalLengthOut: &totalLength,
            dataPointerOut: &dataPtr
        )
        guard status == kCMBlockBufferNoErr,
              totalLength >= MemoryLayout<Float>.size,
              let raw = dataPtr else {
            return
        }

        let count = totalLength / MemoryLayout<Float>.size
        let floatPtr = UnsafeRawPointer(raw).assumingMemoryBound(to: Float.self)

        guard let pcmFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false),
              let buf = AVAudioPCMBuffer(pcmFormat: pcmFormat, frameCapacity: AVAudioFrameCount(count)) else {
            return
        }
        buf.frameLength = AVAudioFrameCount(count)

        var sumSq: Double = 0.0
        if let dst = buf.floatChannelData?[0] {
            for i in 0..<count {
                let rawVal = floatPtr[i]
                let clamped: Float = rawVal.isFinite ? max(-1.0, min(1.0, rawVal)) : 0.0
                dst[i] = clamped
                sumSq += Double(clamped * clamped)
            }
        }

        do {
            try file.write(from: buf)
            samplesWritten += Int64(count)
        } catch {
            // Keep capture non-fatal on transient write hiccup
        }

        let now = Date().timeIntervalSince1970
        if now - lastLevelEmitTime >= 0.05 {
            lastLevelEmitTime = now
            let rms = sqrt(sumSq / Double(max(1, count)))
            // Convert RMS (-54 dB .. -6 dB) to smooth 0.0 .. 1.0 VU meter range
            let db = 20.0 * log10(max(rms, 1e-6))
            let norm = Float(max(0.0, min(1.0, (db + 54.0) / 48.0)))
            onLevelUpdate?(norm)
        }
    }
}
