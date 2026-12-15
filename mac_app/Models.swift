import Foundation

struct StudioSnapshot: Codable {
    let generatedAtUtc: String
    let todayDate: String
    let daemon: DaemonStatus
    let voiceprint: VoiceprintSummary?
    let activeFocus: FocusHabit?
    let auditCounts: [String: Int]
    let aiCoach: AICoachStatus?
    let speakerMemory: SpeakerMemory?
    let dailyAIReview: DailyAIReview?
    let kpis: KPIStats
    let saying: SayingLedger
    let notSaying: [MissingHabitItem]
    let trend7d: [TrendDay]
    let drills: [PracticeDrill]
    let practiceSessions: [PracticeSession]
    let recentUtterances: [RecentUtterance]

    enum CodingKeys: String, CodingKey {
        case generatedAtUtc = "generated_at_utc"
        case todayDate = "today_date"
        case daemon
        case voiceprint
        case activeFocus = "active_focus"
        case auditCounts = "audit_counts"
        case aiCoach = "ai_coach"
        case speakerMemory = "speaker_memory"
        case dailyAIReview = "daily_ai_review"
        case kpis
        case saying
        case notSaying = "not_saying"
        case trend7d = "trend_7d"
        case drills
        case practiceSessions = "practice_sessions"
        case recentUtterances = "recent_utterances"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        generatedAtUtc = try c.decode(String.self, forKey: .generatedAtUtc)
        todayDate = try c.decode(String.self, forKey: .todayDate)
        daemon = try c.decode(DaemonStatus.self, forKey: .daemon)
        voiceprint = try? c.decodeIfPresent(VoiceprintSummary.self, forKey: .voiceprint)
        activeFocus = try? c.decodeIfPresent(FocusHabit.self, forKey: .activeFocus)
        auditCounts = (try? c.decode([String: Int].self, forKey: .auditCounts)) ?? [:]
        // Lossy decode for optional AI payloads so corrupt AI rows never break the dashboard
        aiCoach = try? c.decodeIfPresent(AICoachStatus.self, forKey: .aiCoach)
        speakerMemory = try? c.decodeIfPresent(SpeakerMemory.self, forKey: .speakerMemory)
        dailyAIReview = try? c.decodeIfPresent(DailyAIReview.self, forKey: .dailyAIReview)
        kpis = try c.decode(KPIStats.self, forKey: .kpis)
        saying = try c.decode(SayingLedger.self, forKey: .saying)
        notSaying = try c.decode([MissingHabitItem].self, forKey: .notSaying)
        trend7d = try c.decode([TrendDay].self, forKey: .trend7d)
        drills = try c.decode([PracticeDrill].self, forKey: .drills)
        practiceSessions = try c.decode([PracticeSession].self, forKey: .practiceSessions)
        recentUtterances = try c.decode([RecentUtterance].self, forKey: .recentUtterances)
    }
}

struct AICoachStatus: Codable {
    let enabled: Bool
    let provider: String
    let model: String
    let ready: Bool
    let sessionsLearned: Int

    enum CodingKeys: String, CodingKey {
        case enabled
        case provider
        case model
        case ready
        case sessionsLearned = "sessions_learned"
    }
}

struct SpeakerMemory: Codable {
    let sessionsAnalyzed: Int
    let priorityHabits: [String]
    let recurringPatterns: [String]
    let strengths: [String]
    let recentTopics: [String]

    enum CodingKeys: String, CodingKey {
        case sessionsAnalyzed = "sessions_analyzed"
        case priorityHabits = "priority_habits"
        case recurringPatterns = "recurring_patterns"
        case strengths
        case recentTopics = "recent_topics"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sessionsAnalyzed = (try? c.decodeIfPresent(Int.self, forKey: .sessionsAnalyzed)) ?? 0
        priorityHabits = (try? c.decodeIfPresent([String].self, forKey: .priorityHabits)) ?? []
        recurringPatterns = (try? c.decodeIfPresent([String].self, forKey: .recurringPatterns)) ?? []
        strengths = (try? c.decodeIfPresent([String].self, forKey: .strengths)) ?? []
        recentTopics = (try? c.decodeIfPresent([String].self, forKey: .recentTopics)) ?? []
    }
}

struct DaemonStatus: Codable {
    let state: String
    let label: String
    let micName: String
    let pid: Int?
    let running: Bool
    let userPaused: Bool
    let practicePaused: Bool
    let pendingInboxChunks: Int
    let skipWhenMacSpeakerPlaying: Bool
    let asrBackend: String
    let asrModel: String

    enum CodingKeys: String, CodingKey {
        case state
        case label
        case micName = "mic_name"
        case pid
        case running
        case userPaused = "user_paused"
        case practicePaused = "practice_paused"
        case pendingInboxChunks = "pending_inbox_chunks"
        case skipWhenMacSpeakerPlaying = "skip_when_mac_speaker_playing"
        case asrBackend = "asr_backend"
        case asrModel = "asr_model"
    }
}

struct VoiceprintSummary: Codable {
    let owner: String
    let sources: [String]
    let references: Int
}

struct FocusHabit: Codable {
    let id: Int
    let habitKey: String
    let title: String
    let targetDescription: String
    let startedDate: String

    enum CodingKeys: String, CodingKey {
        case id
        case habitKey = "habit_key"
        case title
        case targetDescription = "target_description"
        case startedDate = "started_date"
    }
}

struct KPIStats: Codable {
    let window: String
    let verifiedMinutes: Double
    let todayVerifiedMinutes: Double
    let macMinutes: Double
    let phoneMinutes: Double
    let utteranceCount: Int
    let avgWpm: Double
    let fillersPerMin: Double
    let fillersDeltaPct: Double?
    let hedgesPerMin: Double
    let topHedges: [String]
    let endingConvictionPct: Double?
    let trailingOffPct: Double

    enum CodingKeys: String, CodingKey {
        case window
        case verifiedMinutes = "verified_minutes"
        case todayVerifiedMinutes = "today_verified_minutes"
        case macMinutes = "mac_minutes"
        case phoneMinutes = "phone_minutes"
        case utteranceCount = "utterance_count"
        case avgWpm = "avg_wpm"
        case fillersPerMin = "fillers_per_min"
        case fillersDeltaPct = "fillers_delta_pct"
        case hedgesPerMin = "hedges_per_min"
        case topHedges = "top_hedges"
        case endingConvictionPct = "ending_conviction_pct"
        case trailingOffPct = "trailing_off_pct"
    }
}

struct SayingLedger: Codable {
    let windowLabel: String
    let items: [SayingItem]

    enum CodingKeys: String, CodingKey {
        case windowLabel = "window_label"
        case items
    }
}

struct SayingItem: Codable, Identifiable {
    var id: String { "\(kind):\(phrase)" }
    let phrase: String
    let kind: String
    let count: Int
    let perMin: Double
    let ratio: Double

    enum CodingKeys: String, CodingKey {
        case phrase
        case kind
        case count
        case perMin = "per_min"
        case ratio
    }
}

struct MissingHabitItem: Codable, Identifiable {
    var id: String { key }
    let index: String
    let key: String
    let title: String
    let detail: String
    let status: String
}

struct TrendDay: Codable, Identifiable {
    var id: String { date }
    let date: String
    let label: String
    let hasData: Bool
    let source: String
    let minutes: Double
    let wpm: Double
    let fillersPerMin: Double
    let hedgesPerMin: Double
    let avgDropoff: Double

    enum CodingKeys: String, CodingKey {
        case date
        case label
        case hasData = "has_data"
        case source
        case minutes
        case wpm
        case fillersPerMin = "fillers_per_min"
        case hedgesPerMin = "hedges_per_min"
        case avgDropoff = "avg_dropoff"
    }
}

struct PracticeDrill: Codable, Identifiable, Equatable {
    let id: String
    let category: String
    let focusKey: String
    let title: String
    let goal: String
    let targetMinutes: Double
    let watchlist: [String]
    let cues: [String]
    let reason: String
    let source: String?

    enum CodingKeys: String, CodingKey {
        case id
        case category
        case focusKey = "focus_key"
        case title
        case goal
        case targetMinutes = "target_minutes"
        case watchlist
        case cues
        case reason
        case source
    }
}

struct TranscriptSpan: Codable {
    let kind: String
    let text: String
    let label: String?
    let durationSec: Double?

    enum CodingKeys: String, CodingKey {
        case kind
        case text
        case label
        case durationSec = "duration_sec"
    }
}

struct RewritePair: Codable {
    let before: String
    let after: String
}

struct CoachingFeedback: Codable {
    let scoreLabel: String
    let wins: [String]
    let fixes: [String]
    let rewrites: [RewritePair]
    let nextDrillTip: String
    let ollamaNote: String?

    enum CodingKeys: String, CodingKey {
        case scoreLabel = "score_label"
        case wins
        case fixes
        case rewrites
        case nextDrillTip = "next_drill_tip"
        case ollamaNote = "ollama_note"
    }
}

struct AIDiagnosis: Codable {
    let structure: String
    let delivery: String
    let clarity: String
    let hiddenPattern: String

    enum CodingKeys: String, CodingKey {
        case structure
        case delivery
        case clarity
        case hiddenPattern = "hidden_pattern"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        structure = (try? c.decodeIfPresent(String.self, forKey: .structure)) ?? ""
        delivery = (try? c.decodeIfPresent(String.self, forKey: .delivery)) ?? ""
        clarity = (try? c.decodeIfPresent(String.self, forKey: .clarity)) ?? ""
        hiddenPattern = (try? c.decodeIfPresent(String.self, forKey: .hiddenPattern)) ?? ""
    }
}

struct AIRewritePair: Codable {
    let before: String
    let after: String
    let why: String

    enum CodingKeys: String, CodingKey {
        case before
        case after
        case why
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        before = (try? c.decodeIfPresent(String.self, forKey: .before)) ?? ""
        after = (try? c.decodeIfPresent(String.self, forKey: .after)) ?? ""
        why = (try? c.decodeIfPresent(String.self, forKey: .why)) ?? ""
    }
}

struct AICoachingFeedback: Codable {
    let scoreLabel: String
    let executiveSummary: String
    let diagnosis: AIDiagnosis?
    let wins: [String]
    let fixes: [String]
    let rewrites: [AIRewritePair]
    let nextDrillTip: String
    let model: String?
    let latencySec: Double?
    let memorySessionsUsed: Int?

    enum CodingKeys: String, CodingKey {
        case scoreLabel = "score_label"
        case executiveSummary = "executive_summary"
        case diagnosis
        case wins
        case fixes
        case rewrites
        case nextDrillTip = "next_drill_tip"
        case model
        case latencySec = "latency_sec"
        case memorySessionsUsed = "memory_sessions_used"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        scoreLabel = (try? c.decodeIfPresent(String.self, forKey: .scoreLabel)) ?? "Reviewed"
        executiveSummary = (try? c.decodeIfPresent(String.self, forKey: .executiveSummary)) ?? ""
        diagnosis = try? c.decodeIfPresent(AIDiagnosis.self, forKey: .diagnosis)
        wins = (try? c.decodeIfPresent([String].self, forKey: .wins)) ?? []
        fixes = (try? c.decodeIfPresent([String].self, forKey: .fixes)) ?? []
        rewrites = (try? c.decodeIfPresent([AIRewritePair].self, forKey: .rewrites)) ?? []
        nextDrillTip = (try? c.decodeIfPresent(String.self, forKey: .nextDrillTip)) ?? ""
        model = try? c.decodeIfPresent(String.self, forKey: .model)
        latencySec = try? c.decodeIfPresent(Double.self, forKey: .latencySec)
        memorySessionsUsed = try? c.decodeIfPresent(Int.self, forKey: .memorySessionsUsed)
    }
}

struct PracticeSession: Codable, Identifiable {
    let id: Int
    let sessionKey: String
    let localDate: String
    let startedAtMs: Int64
    let endedAtMs: Int64
    let durationSec: Double
    let speechSec: Double
    let topicTitle: String
    let topicGoal: String
    let targetMinutes: Double
    let watchlist: [String]
    let text: String
    let annotations: [TranscriptSpan]
    let wordCount: Int
    let wpm: Double
    let pauseCount: Int
    let deliberatePauseCount: Int
    let longPauseCount: Int
    let avgPauseSec: Double
    let fillerCount: Int
    let fillersPerMin: Double
    let fillerBreakdown: [String: Int]
    let hedgeCount: Int
    let hedgesPerMin: Double
    let hedgeBreakdown: [String: Int]
    let watchlistHits: [String: Int]
    let repetitionCount: Int
    let avgSentenceWords: Double
    let snrDb: Double
    let energyDropoffRatio: Double
    let coaching: CoachingFeedback
    let aiCoaching: AICoachingFeedback?
    let audioPath: String?

    enum CodingKeys: String, CodingKey {
        case id
        case sessionKey = "session_key"
        case localDate = "local_date"
        case startedAtMs = "started_at_ms"
        case endedAtMs = "ended_at_ms"
        case durationSec = "duration_sec"
        case speechSec = "speech_sec"
        case topicTitle = "topic_title"
        case topicGoal = "topic_goal"
        case targetMinutes = "target_minutes"
        case watchlist
        case text
        case annotations
        case wordCount = "word_count"
        case wpm
        case pauseCount = "pause_count"
        case deliberatePauseCount = "deliberate_pause_count"
        case longPauseCount = "long_pause_count"
        case avgPauseSec = "avg_pause_sec"
        case fillerCount = "filler_count"
        case fillersPerMin = "fillers_per_min"
        case fillerBreakdown = "filler_breakdown"
        case hedgeCount = "hedge_count"
        case hedgesPerMin = "hedges_per_min"
        case hedgeBreakdown = "hedge_breakdown"
        case watchlistHits = "watchlist_hits"
        case repetitionCount = "repetition_count"
        case avgSentenceWords = "avg_sentence_words"
        case snrDb = "snr_db"
        case energyDropoffRatio = "energy_dropoff_ratio"
        case coaching
        case aiCoaching = "ai_coaching"
        case audioPath = "audio_path"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(Int.self, forKey: .id)
        sessionKey = try c.decode(String.self, forKey: .sessionKey)
        localDate = try c.decode(String.self, forKey: .localDate)
        startedAtMs = try c.decode(Int64.self, forKey: .startedAtMs)
        endedAtMs = try c.decode(Int64.self, forKey: .endedAtMs)
        durationSec = try c.decode(Double.self, forKey: .durationSec)
        speechSec = try c.decode(Double.self, forKey: .speechSec)
        topicTitle = try c.decode(String.self, forKey: .topicTitle)
        topicGoal = try c.decode(String.self, forKey: .topicGoal)
        targetMinutes = try c.decode(Double.self, forKey: .targetMinutes)
        watchlist = (try? c.decode([String].self, forKey: .watchlist)) ?? []
        text = try c.decode(String.self, forKey: .text)
        annotations = (try? c.decode([TranscriptSpan].self, forKey: .annotations)) ?? []
        wordCount = try c.decode(Int.self, forKey: .wordCount)
        wpm = try c.decode(Double.self, forKey: .wpm)
        pauseCount = try c.decode(Int.self, forKey: .pauseCount)
        deliberatePauseCount = try c.decode(Int.self, forKey: .deliberatePauseCount)
        longPauseCount = try c.decode(Int.self, forKey: .longPauseCount)
        avgPauseSec = try c.decode(Double.self, forKey: .avgPauseSec)
        fillerCount = try c.decode(Int.self, forKey: .fillerCount)
        fillersPerMin = try c.decode(Double.self, forKey: .fillersPerMin)
        fillerBreakdown = (try? c.decode([String: Int].self, forKey: .fillerBreakdown)) ?? [:]
        hedgeCount = try c.decode(Int.self, forKey: .hedgeCount)
        hedgesPerMin = try c.decode(Double.self, forKey: .hedgesPerMin)
        hedgeBreakdown = (try? c.decode([String: Int].self, forKey: .hedgeBreakdown)) ?? [:]
        watchlistHits = (try? c.decode([String: Int].self, forKey: .watchlistHits)) ?? [:]
        repetitionCount = try c.decode(Int.self, forKey: .repetitionCount)
        avgSentenceWords = try c.decode(Double.self, forKey: .avgSentenceWords)
        snrDb = try c.decode(Double.self, forKey: .snrDb)
        energyDropoffRatio = try c.decode(Double.self, forKey: .energyDropoffRatio)
        coaching = try c.decode(CoachingFeedback.self, forKey: .coaching)
        // Lossy decode for optional AI payload so malformed AI data degrades cleanly to deterministic view
        aiCoaching = try? c.decodeIfPresent(AICoachingFeedback.self, forKey: .aiCoaching)
        audioPath = try? c.decodeIfPresent(String.self, forKey: .audioPath)
    }
}

struct RecentUtterance: Codable, Identifiable {
    let id: Int
    let localDate: String
    let time: String
    let source: String
    let durationSec: Double
    let wpm: Double
    let fillerCount: Int
    let hedgeCount: Int
    let energyDropoffRatio: Double
    let text: String

    enum CodingKeys: String, CodingKey {
        case id
        case localDate = "local_date"
        case time
        case source
        case durationSec = "duration_sec"
        case wpm
        case fillerCount = "filler_count"
        case hedgeCount = "hedge_count"
        case energyDropoffRatio = "energy_dropoff_ratio"
        case text
    }
}

struct TogglePauseResponse: Codable {
    let daemon: DaemonStatus
}

struct ProcessNowResponse: Codable {
    let summary: ProcessSummary
    let snapshot: StudioSnapshot
}

struct ProcessSummary: Codable {
    let chunksDiscovered: Int
    let chunksProcessed: Int
    let utterancesCreated: Int
    let chunksDroppedOverlap: Int
    let chunksRejectedOtherSpeaker: Int
    let chunksFailed: Int

    enum CodingKeys: String, CodingKey {
        case chunksDiscovered = "chunks_discovered"
        case chunksProcessed = "chunks_processed"
        case utterancesCreated = "utterances_created"
        case chunksDroppedOverlap = "chunks_dropped_overlap"
        case chunksRejectedOtherSpeaker = "chunks_rejected_other_speaker"
        case chunksFailed = "chunks_failed"
    }
}

struct SyncPhoneResponse: Codable {
    let method: String
    let pulled: Int
    let skipped: Int
    let errors: [String]
    let snapshot: StudioSnapshot
}

struct PracticeExportResponse: Codable {
    let promptPath: String
    let prompt: String

    enum CodingKeys: String, CodingKey {
        case promptPath = "prompt_path"
        case prompt
    }
}

struct CoachPracticeResponse: Codable {
    let session: PracticeSession
    let snapshot: StudioSnapshot
}

struct DailyAIReview: Codable {
    let localDate: String
    let utteranceCount: Int
    let wordCount: Int
    let aiCoaching: AICoachingFeedback
    let updatedAtUtc: String

    enum CodingKeys: String, CodingKey {
        case localDate = "local_date"
        case utteranceCount = "utterance_count"
        case wordCount = "word_count"
        case aiCoaching = "ai_coaching"
        case updatedAtUtc = "updated_at_utc"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        localDate = try c.decode(String.self, forKey: .localDate)
        utteranceCount = (try? c.decodeIfPresent(Int.self, forKey: .utteranceCount)) ?? 0
        wordCount = (try? c.decodeIfPresent(Int.self, forKey: .wordCount)) ?? 0
        aiCoaching = try c.decode(AICoachingFeedback.self, forKey: .aiCoaching)
        updatedAtUtc = (try? c.decodeIfPresent(String.self, forKey: .updatedAtUtc)) ?? ""
    }
}

struct CoachDailyResponse: Codable {
    let review: DailyAIReview
    let snapshot: StudioSnapshot
}

struct RefreshDrillsResponse: Codable {
    let snapshot: StudioSnapshot
}
