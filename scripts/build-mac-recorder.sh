#!/usr/bin/env bash
# Compile the ultra-lightweight native ARM64 Swift CoreML Silero VAD recorder binary
# with an embedded Info.plist (LSUIElement=true + TCC usage descriptions).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT_DIR/mac_daemon/SpeechRecorder.swift"
PLIST="$ROOT_DIR/mac_daemon/Info.plist"
OUT_DIR="$ROOT_DIR/bin"
OUT_BIN="$OUT_DIR/speech-recorder-mac"

mkdir -p "$OUT_DIR"
echo "Compiling native Swift CoreML Silero VAD daemon..."
swiftc -O \
  -framework AppKit \
  -framework AVFoundation \
  -framework CoreAudio \
  -framework CoreMedia \
  -framework CoreML \
  -framework Foundation \
  -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$PLIST" \
  "$SRC" -o "$OUT_BIN"
chmod +x "$OUT_BIN"
echo "Built: $OUT_BIN ($(du -h "$OUT_BIN" | awk '{print $1}'))"
