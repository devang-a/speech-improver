#!/usr/bin/env bash
# Plug-and-play installer for the Nothing CMF Phone (Android 16) pocket VAD app.
# Usage:
#   ./scripts/install-phone.sh [path/to/app-debug.apk]
# If no APK is passed, builds android/app/build/outputs/apk/debug/app-debug.apk
# (requires JDK 17 + Android SDK or a prebuilt APK from GitHub Actions).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ANDROID_DIR="$ROOT_DIR/android"
APK_PATH="${1:-$ANDROID_DIR/app/build/outputs/apk/debug/app-debug.apk}"

# Auto-detect Homebrew OpenJDK 17 and Android command-line tools on Apple Silicon
if [[ -z "${JAVA_HOME:-}" && -d "/opt/homebrew/opt/openjdk@17" ]]; then
  export JAVA_HOME="/opt/homebrew/opt/openjdk@17"
  export PATH="$JAVA_HOME/bin:$PATH"
fi
if [[ -z "${ANDROID_HOME:-}" && -d "/opt/homebrew/share/android-commandlinetools" ]]; then
  export ANDROID_HOME="/opt/homebrew/share/android-commandlinetools"
  export PATH="$ANDROID_HOME/cmdline-tools/latest/bin:$PATH"
fi

if [[ $# -ge 1 && ! -f "$APK_PATH" ]]; then
  echo "Error: Specified APK file not found: $APK_PATH" >&2
  exit 1
fi

if [[ ! -f "$APK_PATH" ]]; then
  echo "APK not found at $APK_PATH — attempting local Gradle build..."
  if ! command -v gradle >/dev/null 2>&1 && [[ ! -x "$ANDROID_DIR/gradlew" ]]; then
    echo "Error: Gradle / JDK 17 / Android SDK are not installed locally on this Mac." >&2
    echo "Either:" >&2
    echo "  1. Push this repo to GitHub and download the built APK artifact from the 'Build Android APK' Action, then run:" >&2
    echo "       ./scripts/install-phone.sh ~/Downloads/app-debug.apk" >&2
    echo "  2. Or install JDK 17 + Android command-line tools locally:" >&2
    echo "       brew install openjdk@17 gradle android-commandlinetools" >&2
    exit 1
  fi
  if [[ -x "$ANDROID_DIR/gradlew" ]]; then
    (cd "$ANDROID_DIR" && ./gradlew assembleDebug)
  else
    (cd "$ANDROID_DIR" && gradle assembleDebug)
  fi
fi

# Auto-connect CMF Phone via phone-ctl if available
if [[ -x "$HOME/.local/bin/phone-ctl" ]]; then
  "$HOME/.local/bin/phone-ctl" connect || true
fi

ADB_BIN="$(command -v adb || echo /opt/homebrew/bin/adb)"
if [[ ! -x "$ADB_BIN" ]]; then
  echo "Error: adb not found." >&2
  exit 1
fi

echo "Installing $APK_PATH onto connected Android device..."
"$ADB_BIN" install -r "$APK_PATH"

echo "Granting runtime microphone & notification permissions and Doze whitelist..."
"$ADB_BIN" shell pm grant com.devang.speechimprover android.permission.RECORD_AUDIO || true
"$ADB_BIN" shell pm grant com.devang.speechimprover android.permission.POST_NOTIFICATIONS || true
"$ADB_BIN" shell dumpsys deviceidle whitelist +com.devang.speechimprover || true

echo "Launching Speech Improver on your CMF Phone..."
"$ADB_BIN" shell am start -n com.devang.speechimprover/.MainActivity
echo "Done! Tap 'Start Pocket VAD Recorder' on your phone, then run \`./scripts/speech-improver sync-phone\` anytime."
