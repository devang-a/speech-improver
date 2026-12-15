#!/usr/bin/env bash
# Install or uninstall lightweight macOS LaunchAgents for Speech Improver:
#   1. com.devang.speech-improver.recorder   — always-on native Swift CoreML Silero VAD (built-in Mac mic only)
#   2. com.devang.speech-improver.phone-sync — lightweight 30-min background ADB Wi-Fi/USB phone chunk sweep
#   3. com.devang.speech-improver.nightly    — nightly 22:30 IST phone sync + batch process + Gemini 4 Neon brief
#   4. com.devang.speech-improver.studio     — top-right Menu Bar Studio app auto-launch at login (zero Dock icon)
#
# Usage:
#   ./scripts/install-mac-agent.sh [install|install-recorder|uninstall]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LAUNCH_DIR="$HOME/Library/LaunchAgents"
LOG_DIR="$ROOT_DIR/data/logs"
REC_PLIST="$LAUNCH_DIR/com.devang.speech-improver.recorder.plist"
SYNC_PLIST="$LAUNCH_DIR/com.devang.speech-improver.phone-sync.plist"
NIGHTLY_PLIST="$LAUNCH_DIR/com.devang.speech-improver.nightly.plist"
STUDIO_PLIST="$LAUNCH_DIR/com.devang.speech-improver.studio.plist"
STUDIO_APP="/Applications/Speech Improver.app"
CLI_BIN="$ROOT_DIR/scripts/speech-improver"
NATIVE_SRC="$ROOT_DIR/mac_daemon/SpeechRecorder.swift"
NATIVE_PLIST="$ROOT_DIR/mac_daemon/Info.plist"
NATIVE_BIN="$ROOT_DIR/bin/speech-recorder-mac"
COREML_VAD="$HOME/Library/Application Support/FluidAudio/Models/silero-vad-coreml/silero-vad-unified-256ms-v6.0.0.mlmodelc"
UID_NUM="$(id -u)"

ACTION="${1:-install}"
case "$ACTION" in
  install|install-recorder|uninstall)
    ;;
  *)
    echo "Usage: $0 [install|install-recorder|uninstall]" >&2
    exit 2
    ;;
esac

mkdir -p "$LAUNCH_DIR" "$LOG_DIR"

unload_agent() {
  local plist="$1"
  if [[ -f "$plist" ]]; then
    launchctl bootout "gui/$UID_NUM" "$plist" 2>/dev/null || launchctl unload "$plist" 2>/dev/null || true
  fi
}

load_agent() {
  local plist="$1"
  plutil -lint "$plist" >/dev/null
  launchctl bootstrap "gui/$UID_NUM" "$plist" 2>/dev/null || launchctl load -w "$plist"
}

if [[ "$ACTION" == "uninstall" ]]; then
  unload_agent "$REC_PLIST"
  unload_agent "$SYNC_PLIST"
  unload_agent "$NIGHTLY_PLIST"
  unload_agent "$STUDIO_PLIST"
  rm -f "$REC_PLIST" "$SYNC_PLIST" "$NIGHTLY_PLIST" "$STUDIO_PLIST"
  echo "Uninstalled Speech Improver LaunchAgents."
  exit 0
fi

# Verify CoreML Silero VAD model exists before installing KeepAlive agent (avoid crash-loop)
if [[ ! -d "$COREML_VAD" ]]; then
  echo "Error: CoreML Silero VAD model not found at $COREML_VAD" >&2
  exit 1
fi

# Rebuild native Swift binary if missing or source/Info.plist changed
if [[ ! -x "$NATIVE_BIN" || "$NATIVE_SRC" -nt "$NATIVE_BIN" || "$NATIVE_PLIST" -nt "$NATIVE_BIN" ]]; then
  "$ROOT_DIR/scripts/build-mac-recorder.sh"
fi

# Read vad_threshold and skip_when_mac_speaker_playing from data/config.json if present
VAD_THRESHOLD="$("$ROOT_DIR/.venv/bin/python" -c "from speech_improver.config import AppConfig; print(AppConfig.load().vad_threshold)" 2>/dev/null || echo "0.5")"
SKIP_SPEAKER="$("$ROOT_DIR/.venv/bin/python" -c "from speech_improver.config import AppConfig; print('true' if AppConfig.load().skip_when_mac_speaker_playing else 'false')" 2>/dev/null || echo "false")"

ENV_PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"

# Unload recorder before overwriting its plist
unload_agent "$REC_PLIST"

python3 - "$REC_PLIST" "$NATIVE_BIN" "$ROOT_DIR" "$VAD_THRESHOLD" "$SKIP_SPEAKER" "$ENV_PATH" "$LOG_DIR" <<'PY'
import plistlib
import sys
from pathlib import Path

dst, native_bin, root_dir, threshold, skip_speaker, env_path, log_dir = sys.argv[1:8]
args = [native_bin, "--home", root_dir, "--threshold", threshold]
if skip_speaker == "false":
    args.append("--allow-during-speaker-audio")

payload = {
    "Label": "com.devang.speech-improver.recorder",
    "ProgramArguments": args,
    "WorkingDirectory": root_dir,
    "EnvironmentVariables": {"PATH": env_path},
    "RunAtLoad": True,
    "KeepAlive": True,
    "ThrottleInterval": 10,
    "ProcessType": "Background",
    "StandardOutPath": f"{log_dir}/recorder.out.log",
    "StandardErrorPath": f"{log_dir}/recorder.err.log",
}
with Path(dst).open("wb") as fh:
    plistlib.dump(payload, fh)
PY

if [[ "$ACTION" == "install-recorder" ]]; then
  sleep 0.3
  load_agent "$REC_PLIST"
  echo "Installed & started Speech Improver Recorder LaunchAgent: $REC_PLIST"
  exit 0
fi

# Unload remaining agents before overwriting their plists
unload_agent "$SYNC_PLIST"
unload_agent "$NIGHTLY_PLIST"
unload_agent "$STUDIO_PLIST"

python3 - "$SYNC_PLIST" "$NIGHTLY_PLIST" "$CLI_BIN" "$ROOT_DIR" "$ENV_PATH" "$LOG_DIR" <<'PY'
import plistlib
import sys
from pathlib import Path

sync_dst, nightly_dst, cli_bin, root_dir, env_path, log_dir = sys.argv[1:7]

sync_payload = {
    "Label": "com.devang.speech-improver.phone-sync",
    "ProgramArguments": [cli_bin, "sync-phone"],
    "WorkingDirectory": root_dir,
    "EnvironmentVariables": {"PATH": env_path},
    "RunAtLoad": True,
    "StartInterval": 1800,
    "LowPriorityIO": True,
    "ProcessType": "Background",
    "StandardOutPath": f"{log_dir}/phone-sync.out.log",
    "StandardErrorPath": f"{log_dir}/phone-sync.err.log",
}
with Path(sync_dst).open("wb") as fh:
    plistlib.dump(sync_payload, fh)

nightly_payload = {
    "Label": "com.devang.speech-improver.nightly",
    "ProgramArguments": [cli_bin, "process", "--sync-phone", "--report", "--ai-coach"],
    "WorkingDirectory": root_dir,
    "EnvironmentVariables": {"PATH": env_path},
    "StartCalendarInterval": {"Hour": 22, "Minute": 30},
    "StandardOutPath": f"{log_dir}/nightly.out.log",
    "StandardErrorPath": f"{log_dir}/nightly.err.log",
}
with Path(nightly_dst).open("wb") as fh:
    plistlib.dump(nightly_payload, fh)
PY

STUDIO_INSTALLED=false
if [[ -d "$STUDIO_APP" ]]; then
  python3 - "$STUDIO_PLIST" "$STUDIO_APP" <<'PY'
import plistlib
import sys
from pathlib import Path

studio_dst, studio_app = sys.argv[1:3]
studio_payload = {
    "Label": "com.devang.speech-improver.studio",
    "ProgramArguments": [
        "/bin/sh",
        "-c",
        'pgrep -x SpeechImprover >/dev/null 2>&1 || /usr/bin/open -g -a "$1"',
        "--",
        studio_app,
    ],
    "RunAtLoad": True,
    "KeepAlive": False,
}
with Path(studio_dst).open("wb") as fh:
    plistlib.dump(studio_payload, fh)
PY
  STUDIO_INSTALLED=true
else
  rm -f "$STUDIO_PLIST"
fi

sleep 0.5
load_agent "$REC_PLIST"
load_agent "$SYNC_PLIST"
load_agent "$NIGHTLY_PLIST"
if [[ "$STUDIO_INSTALLED" == "true" ]]; then
  load_agent "$STUDIO_PLIST"
fi

echo "Installed & started Speech Improver LaunchAgents:"
echo "  - Recorder (native Swift CoreML VAD): $REC_PLIST"
echo "  - Phone Sync (30-min Wi-Fi/USB ADB):  $SYNC_PLIST"
echo "  - Nightly (22:30 IST sync + process): $NIGHTLY_PLIST"
if [[ "$STUDIO_INSTALLED" == "true" ]]; then
  echo "  - Menu Bar Studio (login auto-start): $STUDIO_PLIST"
else
  echo "  - Menu Bar Studio: skipped ($STUDIO_APP not installed yet; run ./scripts/build-mac-app.sh first)"
fi
echo "Use \`$CLI_BIN pause\` / \`$CLI_BIN resume\` anytime to release/re-engage the Mac mic."
