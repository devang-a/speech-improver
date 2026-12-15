<img src="assets/icon.svg" width="64" height="64" alt="Speech Improver icon">

# Speech Improver

**Local-first, privacy-preserving personal speech capture, cross-device deduplication, voiceprint verification, verbatim ASR, and communication coaching** across **macOS (Apple Silicon)** and **Android 16**.

Built in **Swift / SwiftUI (CoreML ANE)**, **Kotlin (Android 16 + ONNX Runtime)**, and **Python (Apple MLX + WeSpeaker + SQLite + MCP)**.

---

## Why This Exists

Most speech apps either send continuous raw audio to the cloud or run post-processing that **strips filler words** (`um`, `uh`, `like`, `you know`), erasing the exact habits you are trying to fix.

Speech Improver runs **100% locally** on Apple Silicon and Android, captures only when speech is detected, verifies that the voice is **yours** (filtering out everyone else), transcribes **verbatim** with zero filler stripping, deletes raw audio immediately after committing metrics to SQLite, and gives you both passive daily telemetry and focused 5–10 minute speaking drills.

---

## Architecture

```mermaid
flowchart TD
    A["macOS Swift Daemon<br/>CoreML Silero VAD v6 (ANE) + RMS Pre-Gate"] -->|UTC-timestamped .m4a| C["Local Inbox (data/inbox/)"]
    B["Android 16 Pocket App<br/>Kotlin Foreground Service + Silero VAD ONNX"] -->|Local Wi-Fi/USB ADB Sync| C
    C --> D["1. Cross-Device UTC Dedup<br/>Interval masking + Mac/SNR preference"]
    D --> E["2. WeSpeaker CAM++ LM Gate<br/>Fail-closed speaker verification (keeps ONLY your voice)"]
    E --> F["3. Parakeet-TDT-v3 MLX Verbatim ASR<br/>Preserves um/uh/like/hedges + Prosody & Pace Metrics"]
    F --> G["4. Atomic SQLite Commit & Daily Audio Reel<br/>Auto-deletes raw inbox chunks (retention_hours = 0)"]
    G --> H["Native macOS SwiftUI Menu Bar Studio App<br/>Live telemetry, 7-day trends & Focused Practice Drills"]
    G --> I["Dual-Track Coaching & MCP Server<br/>Instant deterministic proof + parallel AI coaching"]
```

---

## Key Engineering Highlights

- **Apple Neural Engine CoreML VAD + RMS Pre-Gate (`mac_daemon/`):**
  Native ARM64 Swift daemon (`AVCaptureSession` + CoreML Silero VAD v6) strictly bound to the built-in Mac mic (never hijacks AirPods/Bluetooth). A dead-silence RMS pre-gate keeps passive capture at **~2.6% CPU / ~25 MB RAM**.
- **Android 16 Pocket Recorder (`android/`):**
  Kotlin `FOREGROUND_SERVICE_MICROPHONE` with on-device Silero VAD (ONNX Runtime), RMS pre-gate (~3.5% CPU in quiet rooms), hardware `MediaCodec` + `MediaMuxer` 16 kHz mono AAC encoding, and atomic `MediaStore` (`IS_PENDING` 1 → 0) writes.
- **Deterministic Cross-Device Overlap Deduplication (`speech_improver/dedup.py`):**
  All audio chunks use UTC epoch millisecond timestamps. When both Mac and phone record the same utterance, interval masking prefers the cleaner recording (Mac + SNR bonus) while preserving non-overlapping segments — preventing double-counting across devices and batches.
- **Fail-Closed Speaker Verification (`speech_improver/speaker.py`):**
  Uses `WeSpeaker CAM++ LM` (ONNX) with multi-source voiceprint enrollment (Mac + phone references) and sliding-window verification. Refuses to process audio without an enrolled voiceprint so other people's conversations are never transcribed.
- **Verbatim ASR — Zero Filler Stripping (`speech_improver/transcriber.py`):**
  Runs **Parakeet-TDT-v3** on Apple Silicon MLX (default, ~3× faster than Whisper, with `mlx-whisper` fallback) with `strip_fillers` hard-locked to `False`. Tracks WPM, fillers/min (including contextual `like`), multi-word hedges, stutters, pause durations, sentence length, and ending vocal energy drop-off.
- **Native SwiftUI Menu Bar Studio & Focused Practice Mode (`mac_app/`):**
  Lives cleanly in the macOS Menu Bar (`LSUIElement = true`, zero Dock clutter) with a Swiss editorial UI: 5-cell telemetry strip, "What You're Saying / What You're Not Saying" ledger, 7-day trend charts, and **Focused Practice Drills** (auto-pauses passive daemon, live 20-segment VU meter, inline highlighted verbatim proof, and paired `SAID → SHARPER` rewrites).
- **Ephemeral Audio & Zero-Cloud Privacy:**
  Raw audio chunks are only deleted *after* the SQLite write transaction and daily verified reel commit cleanly (fail-safe against crashes), with `retention_hours = 0` by default.
- **MCP Server (`speech_improver/mcp_server.py`):**
  Stdio JSON-RPC 2.0 MCP server exposing live snapshots, recent verbatim utterances, practice sessions, longitudinal speaker memory, and coaching/drill write-back tools.

---

## Repository Map

| Path | Description |
| :--- | :--- |
| `mac_daemon/` | Native Swift `AVCaptureSession` + CoreML Silero VAD v6 background recorder daemon |
| `mac_app/` | Native SwiftUI macOS Menu Bar Studio app & Focused Practice Mode (`Speech Improver.app`) |
| `android/` | Kotlin Android 16 pocket Silero VAD recorder app (`MediaCodec` AAC + `MediaStore`) |
| `speech_improver/` | Core Python package: UTC dedup, WeSpeaker verification, MLX Parakeet/Whisper ASR, prosody/habit metrics, SQLite storage, practice analyzer, AI coach, CLI, and MCP server |
| `scripts/` | Build & install scripts for the Mac daemon, SwiftUI `.app` bundle, macOS LaunchAgents, and Android APK |
| `tests/` | 56 automated tests covering dedup, speaker gate, audio I/O, metrics, pipeline, practice studio, CLI/sync, AI coaching, MCP, and audit regressions |
| `.github/workflows/` | GitHub Actions workflow (`build-android-apk.yml`) for building the Android APK |

---

## Quick Start (macOS Apple Silicon)

1. **Install & download local models (`models/`):**
   ```bash
   ./scripts/speech-improver setup
   ```
2. **Enroll your voiceprint (20 seconds at your desk):**
   ```bash
   ./scripts/speech-improver enroll --seconds 20
   ```
   *(Optional: append a phone sample with `--append --source phone --file <clip.m4a>` for stronger pocket recall.)*
3. **Build & install the native macOS daemon, LaunchAgents, and Menu Bar Studio app:**
   ```bash
   ./scripts/build-mac-recorder.sh
   ./scripts/build-mac-app.sh
   ./scripts/install-mac-agent.sh
   ```
4. **Sync phone, process inbox, generate reports, or run Focused Practice:**
   ```bash
   ./scripts/speech-improver sync-phone
   ./scripts/speech-improver process --report
   ./scripts/speech-improver export-multimodal
   ./scripts/speech-improver dashboard --open
   ```
5. **Run the test suite:**
   ```bash
   .venv/bin/pytest -q
   ```

## Quick Start (Android 16)

Build & install locally (requires JDK 17 + Android SDK) or pass a prebuilt APK from GitHub Actions:
```bash
./scripts/install-phone.sh [path/to/app-debug.apk]
```

---

## Privacy & Core Invariants

1. **Verbatim transcription:** `AppConfig.strip_fillers` is hard-locked to `False` — fillers (`um`, `uh`, `like`, `you know`, etc.) are never stripped.
2. **Fail-closed speaker gate:** `process` refuses to run without an enrolled voiceprint unless `--allow-unenrolled` is explicitly passed.
3. **Ephemeral raw audio:** Raw inbox chunks are deleted only *after* SQLite commit succeeds (`retention_hours = 0` by default).
4. **100% local by default:** Nothing in `data/`, `models/`, or voiceprint files is ever committed or uploaded.
