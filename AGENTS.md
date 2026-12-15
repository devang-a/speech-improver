# Speech Improver — Project Rules & Invariants

## Core Invariants (Never Violate)
1. **Verbatim transcription — NEVER strip filler words:** ASR must preserve hesitations and verbal crutches (`um`, `uh`, `ah`, `er`, `like`, `you know`, `basically`, `actually`, `kind of`, `sort of`). Never enable filler-removal post-processing.
2. **Privacy & ephemeral audio:** Raw audio chunks in `data/inbox/` MUST only be deleted *after* the SQLite write transaction commits cleanly (fail-safe: never lose audio on crash), and by default `retention_hours = 0` deletes processed/rejected/deduplicated raw audio immediately. Never commit anything in `data/`, `models/`, or voiceprint/audio files.
3. **Speaker verification fail-closed:** When `require_voiceprint` is enabled (default), `process` must refuse to run without an enrolled voiceprint rather than silently transcribing other people's conversations.
4. **UTC epoch timestamps everywhere:** All chunk filenames and DB timestamps use UTC epoch milliseconds (`int`) for deterministic cross-device (Mac + Android) overlap deduplication.
5. **Cross-device deduplication safety:** Never drop sequential non-overlapping utterances from the *same* device; cross-device overlap resolution prefers the cleaner recording (Mac + SNR bonus, unless Mac audio is dead/silent and phone audio is clear) and preserves uncovered portions of longer chunks via interval masking.
6. **Atomic file writes:** Recorder daemons (Mac & Android) must write to `.tmp` and atomically rename to final `.m4a` so the batch processor never ingests a half-written file.
7. **Low resource footprint:** Capture daemons must run only lightweight VAD (Silero VAD) and never run heavy ASR/LLM models in the background.
