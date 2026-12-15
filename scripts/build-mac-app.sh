#!/usr/bin/env bash
# Build and package the native standalone macOS SwiftUI app:
#   build/Speech Improver.app  ->  /Applications/Speech Improver.app
#
# Usage:
#   ./scripts/build-mac-app.sh              # build + install to /Applications
#   ./scripts/build-mac-app.sh --no-install # build locally only
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_SRC="$ROOT_DIR/mac_app"
BUILD_DIR="$ROOT_DIR/build"
APP_NAME="Speech Improver.app"
APP_BUNDLE="$BUILD_DIR/$APP_NAME"
CONTENTS="$APP_BUNDLE/Contents"
MACOS_DIR="$CONTENTS/MacOS"
RES_DIR="$CONTENTS/Resources"
INSTALL_DEST="/Applications/$APP_NAME"

INSTALL=true
if [[ "${1:-}" == "--no-install" ]]; then
  INSTALL=false
fi

mkdir -p "$MACOS_DIR" "$RES_DIR"

echo "1/4 Compiling native SwiftUI studio app..."
swiftc -O \
  -parse-as-library \
  -target arm64-apple-macosx14.0 \
  -framework AppKit \
  -framework SwiftUI \
  -framework AVFoundation \
  -framework CoreAudio \
  -framework CoreMedia \
  -framework Combine \
  -framework Foundation \
  "$APP_SRC/Models.swift" \
  "$APP_SRC/Theme.swift" \
  "$APP_SRC/BuiltInMicRecorder.swift" \
  "$APP_SRC/StudioStore.swift" \
  "$APP_SRC/StudioViews.swift" \
  "$APP_SRC/MenuBarPopoverView.swift" \
  "$APP_SRC/SpeechImproverApp.swift" \
  -o "$MACOS_DIR/SpeechImprover"

echo "2/4 Generating Info.plist and vector AppIcon.icns..."
python3 - "$APP_SRC/Info.plist" "$CONTENTS/Info.plist" "$ROOT_DIR" <<'PY'
import plistlib
import sys
from pathlib import Path
src, dst, root = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
with src.open("rb") as fh:
    data = plistlib.load(fh)
data["SpeechImproverProjectRoot"] = root
with dst.open("wb") as fh:
    plistlib.dump(data, fh)
PY

ICONSET_DIR="$BUILD_DIR/AppIcon.iconset"
STAGING_DEST="${INSTALL_DEST}.staging"
trap 'rm -rf "$ICONSET_DIR" "$STAGING_DEST"' EXIT
rm -rf "$ICONSET_DIR"
mkdir -p "$ICONSET_DIR"

swift - "$ICONSET_DIR" <<'SWIFT'
import AppKit
import CoreGraphics
import Foundation

let outDir = URL(fileURLWithPath: CommandLine.arguments[1])
let sizes: [(Int, String)] = [
    (16, "icon_16x16.png"),
    (32, "icon_16x16@2x.png"),
    (32, "icon_32x32.png"),
    (64, "icon_32x32@2x.png"),
    (128, "icon_128x128.png"),
    (256, "icon_128x128@2x.png"),
    (256, "icon_256x256.png"),
    (512, "icon_256x256@2x.png"),
    (512, "icon_512x512.png"),
    (1024, "icon_512x512@2x.png"),
]

for (px, filename) in sizes {
    guard let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: px,
        pixelsHigh: px,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    ) else { continue }
    rep.size = NSSize(width: px, height: px)

    NSGraphicsContext.saveGraphicsState()
    defer { NSGraphicsContext.restoreGraphicsState() }
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    guard let ctx = NSGraphicsContext.current?.cgContext else { continue }

    let s = CGFloat(px)
    let inset = s * 0.08
    let rect = CGRect(x: inset, y: inset, width: s - inset * 2, height: s - inset * 2)
    let corner = s * 0.20

    // Deep studio graphite rounded tile
    let tilePath = CGPath(roundedRect: rect, cornerWidth: corner, cornerHeight: corner, transform: nil)
    ctx.saveGState()
    ctx.addPath(tilePath)
    ctx.clip()
    let cs = CGColorSpaceCreateDeviceRGB()
    let colors = [
        CGColor(red: 0.125, green: 0.130, blue: 0.145, alpha: 1.0),
        CGColor(red: 0.082, green: 0.086, blue: 0.098, alpha: 1.0),
    ] as CFArray
    if let grad = CGGradient(colorsSpace: cs, colors: colors, locations: [0.0, 1.0]) {
        ctx.drawLinearGradient(grad, start: CGPoint(x: 0, y: s), end: CGPoint(x: 0, y: 0), options: [])
    }
    ctx.restoreGState()

    // Crisp hairline border
    ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.12))
    ctx.setLineWidth(max(1.0, s * 0.012))
    ctx.addPath(tilePath)
    ctx.strokePath()

    // Editorial acoustic waveform bars (5 symmetrical bars, center signal vermilion)
    let heights: [CGFloat] = [0.20, 0.36, 0.54, 0.32, 0.18]
    let barW = s * 0.072
    let gap = s * 0.054
    let totalW = CGFloat(heights.count) * barW + CGFloat(heights.count - 1) * gap
    let startX = (s - totalW) / 2.0

    for (i, hFrac) in heights.enumerated() {
        let bh = s * hFrac
        let bx = startX + CGFloat(i) * (barW + gap)
        let by = (s - bh) / 2.0
        let barRect = CGRect(x: bx, y: by, width: barW, height: bh)
        let barPath = CGPath(roundedRect: barRect, cornerWidth: barW * 0.45, cornerHeight: barW * 0.45, transform: nil)
        if i == 2 {
            ctx.setFillColor(CGColor(red: 0.898, green: 0.282, blue: 0.180, alpha: 1.0)) // #E5482E
        } else {
            ctx.setFillColor(CGColor(red: 0.94, green: 0.93, blue: 0.91, alpha: 0.92))
        }
        ctx.addPath(barPath)
        ctx.fillPath()
    }

    // Subtle sage status LED in top-right corner
    let dotR = s * 0.036
    let dotRect = CGRect(x: rect.maxX - s * 0.155, y: rect.maxY - s * 0.155, width: dotR * 2, height: dotR * 2)
    ctx.setFillColor(CGColor(red: 0.133, green: 0.627, blue: 0.420, alpha: 1.0)) // #22A06B
    ctx.fillEllipse(in: dotRect)

    if let png = rep.representation(using: .png, properties: [:]) {
        try? png.write(to: outDir.appendingPathComponent(filename))
    }
}
SWIFT

iconutil -c icns "$ICONSET_DIR" -o "$RES_DIR/AppIcon.icns"
rm -rf "$ICONSET_DIR"

echo "3/4 Ad-hoc signing $APP_BUNDLE..."
codesign --force --deep --sign - "$APP_BUNDLE"
codesign --verify --deep --strict "$APP_BUNDLE"

echo "4/4 Built: $APP_BUNDLE ($(du -sh "$APP_BUNDLE" | awk '{print $1}'))"

if [[ "$INSTALL" == "true" ]]; then
  WAS_RUNNING=false
  if pgrep -x SpeechImprover >/dev/null 2>&1; then
    WAS_RUNNING=true
    pkill -x SpeechImprover 2>/dev/null || true
    sleep 0.3
  fi
  rm -rf "$STAGING_DEST"
  ditto "$APP_BUNDLE" "$STAGING_DEST"
  rm -rf "$INSTALL_DEST"
  mv "$STAGING_DEST" "$INSTALL_DEST"
  echo "Installed: $INSTALL_DEST"
  if [[ "$WAS_RUNNING" == "true" ]]; then
    open -g -a "$INSTALL_DEST"
    echo "Relaunched Menu Bar app: $INSTALL_DEST"
  fi
fi
