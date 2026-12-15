import AppKit
import SwiftUI

enum StudioTheme {
    // Editorial Signal & Sage Accents (matching assets/ui-ux-concept.html)
    static let signal = Color(red: 0.898, green: 0.282, blue: 0.180)       // #E5482E
    static let signalSoft = Color(red: 0.898, green: 0.282, blue: 0.180).opacity(0.14)
    static let sage = Color(red: 0.133, green: 0.627, blue: 0.420)         // #22A06B
    static let sageSoft = Color(red: 0.133, green: 0.627, blue: 0.420).opacity(0.14)
    static let amber = Color(red: 0.84, green: 0.62, blue: 0.08)           // warm hedge accent
    static let info = Color(red: 0.231, green: 0.510, blue: 0.965)         // #3B82F6 (Apple Music)

    // Adaptive macOS surfaces
    static let windowBg = Color(nsColor: .windowBackgroundColor)
    static let cardBg = Color(nsColor: .controlBackgroundColor)
    static let secondaryBg = Color(nsColor: .underPageBackgroundColor)
    static let hairline = Color(nsColor: .separatorColor).opacity(0.65)
    static let muted = Color.secondary

    // Editorial Typography
    static func serif(_ size: CGFloat, weight: Font.Weight = .medium) -> Font {
        .system(size: size, weight: weight, design: .serif)
    }

    static func mono(_ size: CGFloat, weight: Font.Weight = .regular) -> Font {
        .system(size: size, weight: weight, design: .monospaced).monospacedDigit()
    }
}
