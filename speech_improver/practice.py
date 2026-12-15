"""Focused Practice Mode, verbatim editorial proofing, missing-habit analytics, and Studio API.

Core invariants preserved:
- Verbatim transcription: NEVER strip fillers from stored transcripts.
- Privacy & ephemeral audio: delete temporary practice recordings ONLY after SQLite commit
  succeeds (unless keep_audio=True or retention_hours > 0).
- Honest analytics: never fabricate metrics when no data exists.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from speech_improver.ai_coach import is_ai_coach_ready, load_speaker_memory
from speech_improver.audio_io import discover_inbox_chunks, estimate_snr_db, load_audio_mono_16k
from speech_improver.coach import _aggregate_utterances, _try_ollama_critique
from speech_improver.config import AppConfig
from speech_improver.metrics import (
    HEDGE_PHRASES,
    HEDGE_SINGLE_WORDS,
    HESITATION_FILLERS,
    MULTIWORD_FILLERS,
    SINGLE_DISCOURSE_FILLERS,
    _NON_FILLER_BEFORE_LIKE,
    _WORD_RE,
    analyze_utterance,
    compute_energy_dropoff_ratio,
)
from speech_improver.recorder import _pid_alive, cleanup_stale_practice_pause, is_paused
from speech_improver.speaker import VoiceprintProfile
from speech_improver.storage import (
    PracticeSessionRecord,
    SpeechStore,
    local_date_from_epoch_ms,
)
from speech_improver.transcriber import TranscriberBackend, WordToken, create_transcriber
from speech_improver.vad import SileroVAD

logger = logging.getLogger(__name__)

# Sentence/utterance opening softeners ("What You're Not Saying: Direct openings")
OPENING_SOFTENERS = (
    "so basically",
    "so um",
    "so uh",
    "so like",
    "i guess",
    "i mean",
    "to be honest",
    "kind of",
    "sort of",
    "you know",
    "so",
    "basically",
    "actually",
    "honestly",
    "well",
    "um",
    "umm",
    "uh",
    "uhh",
    "like",
    "maybe",
    "literally",
)

# Structural signposts ("What You're Not Saying: Structural signposts")
STRUCTURAL_SIGNPOSTS = (
    "first,",
    "first ",
    "second,",
    "second ",
    "third,",
    "third ",
    "finally,",
    "finally ",
    "the key point",
    "the main point",
    "the core",
    "the tradeoff",
    "the trade-off",
    "the reason",
    "in short",
    "to summarize",
    "to recap",
    "to sum up",
    "bottom line",
    "for example",
    "specifically",
    "on the other hand",
    "in contrast",
    "as a result",
    "the takeaway",
)

_LIKE_PREV_FILLER = {
    "so",
    "and",
    "but",
    "because",
    "then",
    "um",
    "uh",
    "well",
    "was",
    "is",
    "were",
    "it's",
    "that's",
    "he's",
    "she's",
    "they're",
}
_LIKE_NEXT_FILLER = {
    "um",
    "uh",
    "really",
    "super",
    "very",
    "totally",
    "literally",
    "basically",
    "actually",
}

_STUTTER_ALLOW = {"ha", "no", "yeah", "okay", "ok"}


def get_live_daemon_status(config: AppConfig) -> dict[str, Any]:
    """Inspect live Mac recorder daemon state without disturbing macOS TCC permissions."""
    practice_active = cleanup_stale_practice_pause(config)
    user_paused = is_paused(config) and not practice_active
    inbox_chunks = discover_inbox_chunks(
        config.inbox_dir,
        phone_clock_offset_ms=config.phone_clock_offset_ms,
    )

    # Check if native speech-recorder-mac process is alive
    pid: int | None = None
    running = False
    try:
        proc = subprocess.run(
            ["pgrep", "-f", "speech-recorder-mac"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().isdigit()]
            if lines:
                pid = int(lines[0])
                running = _pid_alive(pid)
    except Exception:
        pass

    mic_name = "MacBook Air Mic"
    state = "stopped"
    label = "DAEMON STOPPED"

    # Prefer explicit daemon_status.json if present and fresh
    status_file = config.daemon_status_path
    used_status_file = False
    if running and status_file.exists():
        try:
            payload = json.loads(status_file.read_text(encoding="utf-8"))
            updated_ms = int(payload.get("updated_at_ms", 0))
            age_sec = (time.time() * 1000.0 - updated_ms) / 1000.0
            if age_sec <= 90.0:
                candidate_state = str(payload.get("state", "listening"))
                mic_name = str(payload.get("mic_name", mic_name))
                # Don't trust stale pause/practice states after the flag was already cleared
                if (candidate_state == "paused_user" and not user_paused) or (
                    candidate_state == "practice" and not practice_active
                ):
                    used_status_file = False
                else:
                    state = candidate_state
                    used_status_file = True
        except Exception:
            used_status_file = False

    if practice_active:
        state = "practice"
        label = "PRACTICE · BUILT-IN MIC"
    elif not running:
        state = "stopped"
        label = "DAEMON OFF · CLICK TO START"
    elif user_paused:
        state = "paused_user"
        label = "PAUSED · MIC RELEASED"
    elif not used_status_file:
        # Infer live state accurately from recent lines of data/logs/recorder.err.log
        state = "listening"
        log_path = config.data_dir / "logs" / "recorder.err.log"
        if log_path.exists():
            try:
                raw = log_path.read_bytes()[-4096:].decode("utf-8", errors="ignore")
                for line in reversed(raw.splitlines()):
                    low = line.lower()
                    if "listening on built-in mic" in low:
                        m = re.search(r"'([^']+)'", line)
                        if m:
                            mic_name = m.group(1)
                        state = "listening"
                        break
                    if "apple music playing" in low:
                        state = "paused_music"
                        break
                    if "mac speaker audio playing" in low:
                        state = "paused_speaker"
                        break
                    if "microphone permission is denied" in low or "permission was not granted" in low:
                        state = "permission_denied"
                        break
                    if "built-in macbook microphone not found" in low:
                        state = "no_mic"
                        break
            except Exception:
                pass

    if state == "listening":
        short_mic = mic_name.replace("Microphone", "Mic").strip().upper()
        label = f"{short_mic} · LISTENING"
    elif state == "paused_music":
        label = "APPLE MUSIC · AUTO-PAUSED"
    elif state == "paused_speaker":
        label = "SPEAKER AUDIO · AUTO-PAUSED"
    elif state == "paused_user":
        label = "PAUSED · MIC RELEASED"
    elif state == "practice":
        label = "PRACTICE · BUILT-IN MIC"
    elif state == "permission_denied":
        label = "MIC PERMISSION REQUIRED"
    elif state == "no_mic":
        label = "BUILT-IN MIC UNAVAILABLE"

    return {
        "state": state,
        "label": label,
        "mic_name": mic_name,
        "pid": pid,
        "running": running,
        "user_paused": user_paused,
        "practice_paused": practice_active,
        "pending_inbox_chunks": len(inbox_chunks),
        "skip_when_mac_speaker_playing": config.skip_when_mac_speaker_playing,
        "asr_backend": config.asr_backend,
        "asr_model": config.parakeet_model if config.asr_backend == "parakeet" else config.whisper_model,
    }


def _normalize_word(raw: str) -> str:
    m = _WORD_RE.search(raw.lower())
    return m.group(0) if m else ""


def _is_hesitation_word(norm: str) -> bool:
    return norm in HESITATION_FILLERS


def annotate_transcript(
    text: str,
    words: list[WordToken] | None = None,
    *,
    pause_threshold_sec: float = 0.40,
) -> dict[str, Any]:
    """Produce non-destructive inline editorial annotations over verbatim text.

    Preserves every single character of `text` (hard invariant: NEVER strips fillers).
    Also injects clean `[0.6s]` pause pills from word timestamps where deliberate silent
    gaps occurred between words.
    """
    if not text.strip():
        return {
            "spans": [],
            "deliberate_pause_count": 0,
            "all_pause_count": 0,
            "filler_bridged_transitions": 0,
        }

    word_matches = list(_WORD_RE.finditer(text))
    tokens = [m.group(0).lower() for m in word_matches]
    n_tok = len(word_matches)

    # Non-overlapping char tags: (start_char, end_char, kind, label)
    tagged: list[tuple[int, int, str, str]] = []
    occupied = [False] * len(text)

    def _can_claim(s: int, e: int) -> bool:
        return s < e and not any(occupied[s:e])

    def _claim(s: int, e: int, kind: str, label: str) -> None:
        for i in range(s, e):
            occupied[i] = True
        tagged.append((s, e, kind, label))

    # 1. Multi-word fillers & hedges first (longest first so "i think maybe" beats "maybe")
    phrase_rules: list[tuple[str, str]] = []
    for p in MULTIWORD_FILLERS:
        phrase_rules.append((p, "filler"))
    for p in HEDGE_PHRASES:
        phrase_rules.append((p, "hedge"))
    phrase_rules.sort(key=lambda pair: len(pair[0]), reverse=True)

    for phrase, kind in phrase_rules:
        pat = re.compile(rf"(?<![A-Za-z']){re.escape(phrase)}(?![A-Za-z'])", re.IGNORECASE)
        for m in pat.finditer(text):
            if _can_claim(m.start(), m.end()):
                _claim(m.start(), m.end(), kind, phrase)

    # 2. Single-word fillers, contextual "like", hedges, and immediate stutters
    for i, m in enumerate(word_matches):
        s, e = m.start(), m.end()
        if not _can_claim(s, e):
            continue
        tok = tokens[i]
        prev_tok = tokens[i - 1] if i > 0 else ""
        next_tok = tokens[i + 1] if i + 1 < n_tok else ""

        if tok in HESITATION_FILLERS:
            norm_lbl = (
                "um" if tok.startswith("um")
                else "uh" if tok.startswith("uh")
                else "er" if tok.startswith("er")
                else "ah" if tok.startswith("ah")
                else tok
            )
            _claim(s, e, "filler", norm_lbl)
            continue

        if tok in SINGLE_DISCOURSE_FILLERS:
            _claim(s, e, "filler", tok)
            continue

        if tok == "like":
            before_slice = text[:s]
            after_slice = text[e:]
            comma_or_hesitation = bool(
                re.match(r"^\s*,|^\s+(?:um|uh|you\s+know)\b", after_slice, re.IGNORECASE)
            ) and (s == 0 or bool(re.search(r"[\s,;.!?]$", before_slice)))
            is_contextual = (
                comma_or_hesitation
                or (
                    prev_tok not in _NON_FILLER_BEFORE_LIKE
                    and (prev_tok in _LIKE_PREV_FILLER or next_tok in _LIKE_NEXT_FILLER)
                )
            )
            if is_contextual:
                _claim(s, e, "filler", "like")
                continue

        if tok in HEDGE_SINGLE_WORDS:
            _claim(s, e, "hedge", tok)
            continue

        if i > 0 and tok == prev_tok and tok not in _STUTTER_ALLOW:
            _claim(s, e, "stutter", f"{tok} {tok}")

    # 3. Map word-timestamp pauses onto text word positions (greedy sequential alignment)
    pause_after_word_idx: dict[int, tuple[float, bool]] = {}  # word_match_idx -> (gap_sec, is_deliberate)
    all_pause_count = 0
    deliberate_pause_count = 0

    if words and len(words) >= 2 and word_matches:
        # Align each WordToken to its corresponding regex word_match index
        aligned_idx: list[int | None] = []
        cursor = 0
        for wt in words:
            wn = _normalize_word(wt.word)
            if not wn:
                aligned_idx.append(None)
                continue
            found: int | None = None
            for probe in range(cursor, min(cursor + 6, n_tok)):
                if tokens[probe] == wn or tokens[probe].startswith(wn) or wn.startswith(tokens[probe]):
                    found = probe
                    cursor = probe + 1
                    break
            aligned_idx.append(found)

        for wi in range(len(words) - 1):
            gap = float(words[wi + 1].start - words[wi].end)
            if gap < pause_threshold_sec:
                continue
            all_pause_count += 1
            prev_w = _normalize_word(words[wi].word)
            next_w = _normalize_word(words[wi + 1].word)
            is_deliberate = (
                gap < 4.0
                and not _is_hesitation_word(prev_w)
                and not _is_hesitation_word(next_w)
            )
            if is_deliberate:
                deliberate_pause_count += 1
            wm_idx = aligned_idx[wi]
            if wm_idx is not None:
                pause_after_word_idx[wm_idx] = (round(gap, 2), is_deliberate)

    # Compute insertion character positions for pauses (after trailing punctuation of word wm_idx)
    pause_insertions: dict[int, tuple[float, bool]] = {}
    for wm_idx, pinfo in pause_after_word_idx.items():
        pos = word_matches[wm_idx].end()
        while pos < len(text) and text[pos] in ".,!?;:\"'":
            pos += 1
        pause_insertions[pos] = pinfo

    # 4. Merge character tags and pause insertions into ordered spans
    #    (splitting multi-word tagged spans cleanly if a pause fell inside them)
    tagged.sort(key=lambda item: item[0])
    spans: list[dict[str, Any]] = []
    emitted_pauses: set[int] = set()

    def _emit_pause(pos: int) -> None:
        if pos in emitted_pauses or pos not in pause_insertions:
            return
        emitted_pauses.add(pos)
        gap_sec, is_delib = pause_insertions[pos]
        spans.append(
            {
                "kind": "pause",
                "text": f"{gap_sec:.1f}s",
                "label": "deliberate" if is_delib else "hesitation",
                "duration_sec": gap_sec,
            }
        )

    def _emit_segment_with_pauses(seg_start: int, seg_end: int, kind: str, label: str | None) -> None:
        if seg_start >= seg_end:
            return
        cur = seg_start
        p_positions = sorted(p for p in pause_insertions if seg_start <= p <= seg_end and p not in emitted_pauses)
        for p in p_positions:
            if p > cur:
                spans.append({"kind": kind, "text": text[cur:p], "label": label, "duration_sec": None})
            _emit_pause(p)
            cur = p
        if cur < seg_end:
            spans.append({"kind": kind, "text": text[cur:seg_end], "label": label, "duration_sec": None})

    cursor_ch = 0
    for s, e, kind, label in tagged:
        if s > cursor_ch:
            _emit_segment_with_pauses(cursor_ch, s, "text", None)
        elif s == cursor_ch and s in pause_insertions:
            _emit_pause(s)
        _emit_segment_with_pauses(s, e, kind, label)
        cursor_ch = e
    if cursor_ch < len(text):
        _emit_segment_with_pauses(cursor_ch, len(text), "text", None)

    filler_bridged = sum(1 for _, _, kind, _ in tagged if kind == "filler")
    return {
        "spans": spans,
        "deliberate_pause_count": deliberate_pause_count,
        "all_pause_count": all_pause_count,
        "filler_bridged_transitions": filler_bridged,
    }


def _starts_with_softener(text: str) -> str | None:
    cleaned = re.sub(r"^[\s\"'“”(\[]+", "", text.strip()).lower()
    for soft in OPENING_SOFTENERS:
        if re.match(rf"^{re.escape(soft)}(?:\b|[,.:;!?])", cleaned):
            return soft
    return None


def _count_signposts(text: str) -> int:
    low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    total = 0
    for marker in STRUCTURAL_SIGNPOSTS:
        if marker.endswith(" ") or marker.endswith(","):
            total += len(re.findall(rf"(?<![a-z]){re.escape(marker)}", low))
        else:
            total += len(re.findall(rf"(?<![a-z]){re.escape(marker)}(?![a-z])", low))
    return total


def compute_missing_habits(
    utterances: list[dict[str, Any]],
    practice_sessions: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Compute real, evidence-backed 'What You're Not Saying' items from verified speech."""
    transcribed = [u for u in utterances if int(u.get("word_count", 0)) > 0]
    source_rows: list[dict[str, Any]] = list(transcribed)
    if not source_rows and practice_sessions:
        source_rows = [p for p in practice_sessions if int(p.get("word_count", 0)) > 0]

    if not source_rows:
        return [
            {
                "index": "01",
                "key": "silent_transitions",
                "title": "Silent transitions",
                "detail": "No verified transcripts yet — process inbox chunks or finish a 5-min drill to measure clean pauses vs. filler bridges.",
                "status": "empty",
            },
            {
                "index": "02",
                "key": "direct_openings",
                "title": "Direct openings",
                "detail": "Tracks how often your explanations open cleanly vs. leading with softeners ('so', 'basically', 'I guess').",
                "status": "empty",
            },
            {
                "index": "03",
                "key": "structural_signposts",
                "title": "Structural signposts",
                "detail": "Counts verbal signposts ('First…', 'The core tradeoff…', 'In short…') inside longer answers.",
                "status": "empty",
            },
            {
                "index": "04",
                "key": "firm_landings",
                "title": "Firm sentence landings",
                "detail": "Measures vocal projection on the final 25% of each utterance so thoughts land with conviction.",
                "status": "empty",
            },
        ]

    # 1. Silent transitions vs filler bridges
    total_pauses = sum(int(r.get("pause_count", 0)) for r in source_rows)
    total_fillers = sum(int(r.get("filler_count", 0)) for r in source_rows)
    denom_trans = total_pauses + total_fillers
    if denom_trans > 0:
        filler_bridge_pct = round((total_fillers / denom_trans) * 100.0)
        if filler_bridge_pct >= 55:
            t_detail = (
                f"{filler_bridge_pct}% of thought shifts were bridged with fillers ({total_fillers}) "
                f"instead of a clean 0.5s silent pause ({total_pauses})."
            )
            t_status = "warn"
        else:
            t_detail = (
                f"{100 - filler_bridge_pct}% of pauses were clean silence ({total_pauses} pauses vs. {total_fillers} fillers) — keep holding the beat."
            )
            t_status = "good"
    else:
        t_detail = "Zero pauses >= 0.4s detected yet — try inserting one deliberate 0.5s beat between ideas."
        t_status = "warn"

    # 2. Direct openings
    multi_word_rows = [r for r in source_rows if int(r.get("word_count", 0)) >= 5]
    soft_hits: Counter[str] = Counter()
    for r in multi_word_rows:
        soft = _starts_with_softener(str(r.get("text", "")))
        if soft:
            soft_hits[soft] += 1
    if multi_word_rows:
        soft_total = sum(soft_hits.values())
        soft_pct = round((soft_total / len(multi_word_rows)) * 100.0)
        top_soft = ", ".join(f"“{w}”" for w, _ in soft_hits.most_common(2))
        if soft_pct >= 30:
            o_detail = (
                f"{soft_pct}% of explanations ({soft_total}/{len(multi_word_rows)}) opened with a softener ({top_soft}) instead of the main claim."
            )
            o_status = "warn"
        else:
            o_detail = (
                f"{100 - soft_pct}% of explanations opened directly without a softener ({len(multi_word_rows) - soft_total}/{len(multi_word_rows)})."
            )
            o_status = "good"
    else:
        o_detail = "Need utterances of 5+ words to measure direct vs. softened openings."
        o_status = "empty"

    # 3. Structural signposts on longer explanations (>= 25 words)
    long_rows = [r for r in source_rows if int(r.get("word_count", 0)) >= 25]
    signpost_total = sum(_count_signposts(str(r.get("text", ""))) for r in (long_rows or source_rows))
    if long_rows:
        if signpost_total == 0:
            s_detail = (
                f"0 uses across {len(long_rows)} longer explanations of “First… / The core tradeoff… / In short…”."
            )
            s_status = "warn"
        elif signpost_total < len(long_rows):
            s_detail = (
                f"Only {signpost_total} signpost{'s' if signpost_total != 1 else ''} across {len(long_rows)} longer explanations — frame shifts explicitly."
            )
            s_status = "warn"
        else:
            s_detail = (
                f"{signpost_total} clear signposts used across {len(long_rows)} longer explanations."
            )
            s_status = "good"
    else:
        s_detail = (
            f"{signpost_total} signposts detected so far; try a 5-min structured drill using “First / The key tradeoff / In short”."
        )
        s_status = "empty" if signpost_total == 0 else "good"

    # 4. Firm sentence landings (vocal projection)
    dropoffs = [float(r.get("energy_dropoff_ratio", 1.0)) for r in source_rows]
    trailing = sum(1 for d in dropoffs if d < 0.68)
    trailing_pct = round((trailing / len(dropoffs)) * 100.0) if dropoffs else 0
    if trailing_pct >= 20:
        f_detail = (
            f"{trailing_pct}% of utterances ({trailing}/{len(dropoffs)}) lost vocal projection on the last 3 words."
        )
        f_status = "warn"
    else:
        f_detail = (
            f"{100 - trailing_pct}% of utterances landed with steady volume (avg tail/head ratio {sum(dropoffs)/len(dropoffs):.2f})."
        )
        f_status = "good"

    return [
        {
            "index": "01",
            "key": "silent_transitions",
            "title": "Silent transitions",
            "detail": t_detail,
            "status": t_status,
        },
        {
            "index": "02",
            "key": "direct_openings",
            "title": "Direct openings",
            "detail": o_detail,
            "status": o_status,
        },
        {
            "index": "03",
            "key": "structural_signposts",
            "title": "Structural signposts",
            "detail": s_detail,
            "status": s_status,
        },
        {
            "index": "04",
            "key": "firm_landings",
            "title": "Firm sentence landings",
            "detail": f_detail,
            "status": f_status,
        },
    ]


def _default_watchlist(stats: dict[str, Any]) -> list[str]:
    picks: list[str] = []
    for word, _cnt in stats.get("top_fillers", []):
        if word not in picks:
            picks.append(str(word))
        if len(picks) >= 2:
            break
    for word, _cnt in stats.get("top_hedges", []):
        if word not in picks:
            picks.append(str(word))
        if len(picks) >= 3:
            break
    for fallback in ("like", "basically", "kind of"):
        if len(picks) >= 3:
            break
        if fallback not in picks:
            picks.append(fallback)
    return picks[:3]


def propose_practice_drills(
    store: SpeechStore,
    config: AppConfig,
    *,
    include_ai: bool = True,
) -> list[dict[str, Any]]:
    """Build tailored 5–8 minute speaking drills ranked by the user's real recent habits."""
    today = datetime.now(timezone.utc).astimezone(ZoneInfo(config.timezone)).date()
    start_7d = (today - timedelta(days=6)).isoformat()
    recent_utts = store.get_utterances(start_date=start_7d, end_date=today.isoformat())
    recent_practice = store.get_practice_sessions(limit=5)
    stats = _aggregate_utterances(recent_utts)
    watchlist = _default_watchlist(stats)
    w_fmt = " or ".join(f"“{w}”" for w in watchlist[:2])

    drills: list[dict[str, Any]] = [
        {
            "id": "tech_breakdown",
            "category": "Technical Breakdown",
            "focus_key": "fillers_per_min",
            "title": f"Explain a technical system you built recently — without saying {w_fmt}.",
            "goal": "Structure as Problem → Architecture → Tradeoff. Let silence hold the gap whenever you reach for a filler.",
            "target_minutes": 6,
            "watchlist": watchlist,
            "cues": [
                "Hold a 0.5s quiet beat between ideas.",
                "Land the final 3 words at full volume.",
                "State the thesis before the caveats.",
            ],
            "reason": (
                f"Targets your recent {stats['fillers_per_min']:.1f} fillers/min."
                if stats["utterance_count"] > 0 and stats["fillers_per_min"] >= 2.5
                else "Core daily drill for crisp, filler-free technical explanations."
            ),
        },
        {
            "id": "strong_opinion",
            "category": "Decisive Framing",
            "focus_key": "hedges_per_min",
            "title": "Defend one strong engineering or physics opinion you hold in under six minutes.",
            "goal": "State your thesis in the very first sentence — zero softeners (“I guess / maybe / kind of”). Finish every sentence cleanly.",
            "target_minutes": 6,
            "watchlist": ["I guess", "maybe", "kind of"],
            "cues": [
                "Open sentence 1 with the conclusion, not background.",
                "Replace 'kind of / maybe' with concrete conditions.",
                "Pause 0.6s after your main claim so it lands.",
            ],
            "reason": (
                f"Targets your {stats['hedges_per_min']:.1f} hedges/min."
                if stats["utterance_count"] > 0 and stats["hedges_per_min"] >= 1.5
                else "Builds direct openings and decisive claims."
            ),
        },
        {
            "id": "concept_teaching",
            "category": "Structured Teaching",
            "focus_key": "wpm",
            "title": "Teach a physics or AI concept cleanly to a curious friend.",
            "goal": "Keep a steady 140–155 WPM cadence and signpost each shift (“First…”, “The core reason…”, “To recap…”).",
            "target_minutes": 7,
            "watchlist": ["actually", "you know", "um"],
            "cues": [
                "Slow down by 10% whenever introducing a new term.",
                "Use at least 3 explicit signposts ('First', 'Second', 'In short').",
                "Keep sentences under 20 words.",
            ],
            "reason": (
                f"Calibrates pace from your recent {stats['avg_wpm']:.0f} WPM."
                if stats["utterance_count"] > 0 and stats["avg_wpm"] >= 170
                else "Builds signposting and controlled explanatory cadence."
            ),
        },
        {
            "id": "impromptu_story",
            "category": "Vocal Conviction",
            "focus_key": "trailing_off",
            "title": "Walk through a tricky bug or decision you solved this week — and what changed.",
            "goal": "Narrative arc: Context → Turning Point → Lesson. Keep steady vocal volume all the way through the last word of each sentence.",
            "target_minutes": 5,
            "watchlist": watchlist,
            "cues": [
                "Breathe before long clauses so you don't run out of air.",
                "Project the final 3 words of every sentence.",
                "Cut 'so yeah' at story endings — stop cleanly on a period.",
            ],
            "reason": (
                f"Targets your {stats['trailing_off_pct']:.0f}% trailing-off endings."
                if stats["utterance_count"] > 0 and stats["trailing_off_pct"] >= 20
                else "Sharpens narrative presence and strong sentence endings."
            ),
        },
        {
            "id": "tradeoff_brief",
            "category": "Executive Brief",
            "focus_key": "conciseness",
            "title": "Pitch a 5-minute project status update: what works, what's risky, and what's next.",
            "goal": "Headline first, then 3 crisp bullets spoken aloud. Zero rambling clauses over 22 words.",
            "target_minutes": 5,
            "watchlist": ["basically", "literally", "sort of"],
            "cues": [
                "Lead with the 1-sentence verdict.",
                "Number your points aloud ('Point one…', 'Point two…').",
                "End with one concrete decision or next step.",
            ],
            "reason": "Trains punchy, structured high-signal updates.",
        },
    ]

    # Promote the highest-leverage drill to position 0 based on real recent metrics
    preferred_key = "fillers_per_min"
    if stats["utterance_count"] > 0:
        if stats["fillers_per_min"] >= 3.0:
            preferred_key = "fillers_per_min"
        elif stats["hedges_per_min"] >= 1.8:
            preferred_key = "hedges_per_min"
        elif stats["avg_wpm"] >= 172.0:
            preferred_key = "wpm"
        elif stats["trailing_off_pct"] >= 25.0:
            preferred_key = "trailing_off"
        elif stats["avg_sentence_words"] >= 25.0:
            preferred_key = "conciseness"
    elif recent_practice:
        last = recent_practice[0]
        if float(last.get("fillers_per_min", 0)) >= 3.0:
            preferred_key = "fillers_per_min"
        elif float(last.get("hedges_per_min", 0)) >= 1.8:
            preferred_key = "hedges_per_min"
        elif float(last.get("energy_dropoff_ratio", 1.0)) < 0.72:
            preferred_key = "trailing_off"

    drills.sort(key=lambda d: 0 if d["focus_key"] == preferred_key else 1)

    # Prepend active AI-tailored drills (from Gemini 4 Neon / T3 Code MCP) ahead of deterministic fallbacks
    ai_drills = store.get_active_ai_drills(limit=6) if include_ai else []
    if ai_drills:
        seen_titles = {str(d.get("title", "")).strip().lower() for d in ai_drills}
        merged_drills: list[dict[str, Any]] = []
        for d in ai_drills:
            item = dict(d)
            item["source"] = "ai"
            merged_drills.append(item)
        for d in drills:
            if str(d.get("title", "")).strip().lower() not in seen_titles:
                item = dict(d)
                item["source"] = "deterministic"
                merged_drills.append(item)
        return merged_drills

    for d in drills:
        d["source"] = "deterministic"
    return drills


def _count_watchlist_hits(text: str, watchlist: list[str]) -> dict[str, int]:
    low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    hits: dict[str, int] = {}
    for raw_term in watchlist:
        term = raw_term.strip().lower()
        if not term:
            continue
        if term == "like":
            # Respect contextual 'like' so literal 'I like' isn't penalized
            from speech_improver.metrics import _count_contextual_like

            cnt = _count_contextual_like(text)
        else:
            cnt = len(re.findall(rf"(?<![a-z']){re.escape(term)}(?![a-z'])", low))
        if cnt > 0:
            hits[raw_term.strip()] = cnt
    return hits


def _clean_sentence_for_rewrite(sentence: str) -> str:
    """Create a sharper phrasing example for coaching feedback ONLY (never alters stored transcript)."""
    cleaned = sentence.strip()
    # Strip leading discourse softeners
    cleaned = re.sub(
        r"^(?:so\s+basically|so\s+um+|so\s+uh+|well\s*,?\s*|so\s*,?\s*|um+\s*,?\s*|uh+\s*,?\s*|basically\s*,?\s*|actually\s*,?\s*|i\s+guess\s*,?\s*|i\s+mean\s*,?\s*)+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Remove multi-word fillers/hedges
    for phrase in sorted((*MULTIWORD_FILLERS, *HEDGE_PHRASES), key=len, reverse=True):
        cleaned = re.sub(
            rf"(?<![A-Za-z']){re.escape(phrase)}(?![A-Za-z'])[\s,]*",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
    # Remove hesitation fillers and single discourse crutches
    for word in (*HESITATION_FILLERS, *SINGLE_DISCOURSE_FILLERS):
        cleaned = re.sub(
            rf"(?<![A-Za-z']){re.escape(word)}(?![A-Za-z'])[\s,]*",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
    # Remove comma-isolated "like"
    cleaned = re.sub(r",\s*like\s*,", ",", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-")
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
        if cleaned[-1] not in ".!?":
            cleaned += "."
    return cleaned


def generate_practice_coaching(
    *,
    text: str,
    metrics: dict[str, Any],
    deliberate_pause_count: int,
    watchlist: list[str],
    watchlist_hits: dict[str, int],
    topic_title: str,
    config: AppConfig,
) -> dict[str, Any]:
    """Generate immediate, concrete offline coaching feedback for a completed practice drill."""
    wpm = float(metrics["wpm"])
    fpm = float(metrics["fillers_per_min"])
    hpm = float(metrics["hedges_per_min"])
    dropoff = float(metrics["energy_dropoff_ratio"])
    avg_sent = float(metrics["avg_sentence_words"])
    total_watch_hits = sum(watchlist_hits.values())

    wins: list[str] = []
    fixes: list[str] = []

    if 130.0 <= wpm <= 165.0:
        wins.append(f"Controlled speaking pace ({wpm:.0f} WPM — right inside the 135–165 sweet spot).")
    elif wpm > 175.0:
        fixes.append(f"Pace ran hot at {wpm:.0f} WPM — insert a breath at comma/clause boundaries.")
    elif 0 < wpm < 110.0:
        fixes.append(f"Pace was slow at {wpm:.0f} WPM — tighten transitions between points.")

    if total_watch_hits == 0 and watchlist:
        wins.append(f"Clean sweep on your watchlist ({', '.join(watchlist)} — 0 slips).")
    elif total_watch_hits > 0:
        hit_str = ", ".join(f"“{k}”×{v}" for k, v in sorted(watchlist_hits.items(), key=lambda kv: -kv[1]))
        fixes.append(f"Watchlist slips: {hit_str}. Replace each with a silent 0.5s beat.")

    if deliberate_pause_count >= 3:
        wins.append(f"Used {deliberate_pause_count} clean deliberate pauses instead of filling silence.")
    else:
        fixes.append(
            f"Only {deliberate_pause_count} clean pauses detected — let 0.5s silence separate major points."
        )

    if dropoff >= 0.78:
        wins.append(f"Strong sentence landings (ending vocal energy {dropoff:.2f}).")
    elif dropoff < 0.68:
        fixes.append(f"Endings trailed off softly (ratio {dropoff:.2f}) — project the final 3 words.")

    if fpm <= 2.0 and metrics["word_count"] >= 20:
        wins.append(f"Low filler density ({fpm:.1f}/min).")
    elif fpm >= 3.5:
        top_f = sorted(metrics["filler_breakdown"].items(), key=lambda kv: -kv[1])[:2]
        top_s = ", ".join(f"“{k}”×{v}" for k, v in top_f) if top_f else "fillers"
        fixes.append(f"High filler rate ({fpm:.1f}/min: {top_s}).")

    if hpm >= 2.0:
        top_h = sorted(metrics["hedge_breakdown"].items(), key=lambda kv: -kv[1])[:2]
        top_s = ", ".join(f"“{k}”×{v}" for k, v in top_h) if top_h else "hedges"
        fixes.append(f"Tentative framing ({hpm:.1f} hedges/min: {top_s}) — state claims directly.")

    if avg_sent >= 28.0:
        fixes.append(f"Long sentences ({avg_sent:.0f} words avg) — split thoughts into crisp 15–20 word periods.")

    if not wins:
        wins.append("Completed a focused verbatim drill — baseline captured for your trend line.")
    if not fixes:
        fixes.append("Push for explicit signposts ('First… / The core tradeoff… / In short…') on your next pass.")

    # Pick 1–2 highest-filler/hedge sentences for concrete Before -> Sharper rewrites
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(_WORD_RE.findall(s)) >= 7]
    scored_sents: list[tuple[int, str]] = []
    for sent in raw_sentences:
        ann = annotate_transcript(sent, [])
        crutch_hits = sum(1 for sp in ann["spans"] if sp["kind"] in ("filler", "hedge", "stutter"))
        if crutch_hits > 0:
            scored_sents.append((crutch_hits, sent))
    scored_sents.sort(key=lambda pair: (-pair[0], -len(pair[1])))

    rewrites: list[dict[str, str]] = []
    seen_before: set[str] = set()
    for _score, orig in scored_sents:
        key = orig.strip().lower()
        if key in seen_before:
            continue
        sharper = _clean_sentence_for_rewrite(orig)
        if sharper and sharper.lower() != key:
            seen_before.add(key)
            rewrites.append({"before": orig, "after": sharper})
            if len(rewrites) >= 2:
                break

    # Overall concise label
    if fpm <= 2.2 and hpm <= 1.5 and total_watch_hits == 0 and dropoff >= 0.72:
        score_label = "Sharp"
    elif fpm <= 4.0 and dropoff >= 0.68:
        score_label = "Steady"
    elif wpm > 175.0:
        score_label = "Fast Pace"
    else:
        score_label = "Watch Crutches"

    next_drill_tip = fixes[0] if fixes else "Repeat with a tougher topic and keep pauses crisp."

    # Optional local Ollama critique if user configured one
    ollama_note = None
    if config.ollama_model and text.strip():
        prompt = (
            f"You are a concise communication coach reviewing a focused speaking drill.\n"
            f"Topic: {topic_title}\n"
            f"Metrics: WPM={wpm:.0f}, fillers/min={fpm:.1f}, hedges/min={hpm:.1f}, "
            f"deliberate pauses={deliberate_pause_count}, ending energy={dropoff:.2f}\n"
            f"Verbatim transcript:\n{text[:3000]}\n\n"
            "Give 3 tight bullet points: (1) biggest pattern to fix, (2) one sharper 1-sentence rewrite, (3) cue for next drill."
        )
        ollama_note = _try_ollama_critique(config, prompt)

    return {
        "score_label": score_label,
        "wins": wins[:3],
        "fixes": fixes[:3],
        "rewrites": rewrites,
        "next_drill_tip": next_drill_tip,
        "ollama_note": ollama_note,
    }


def _is_within_dir(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def analyze_practice_audio(
    config: AppConfig,
    audio_path: Path,
    *,
    topic_title: str,
    topic_goal: str = "",
    target_minutes: float = 6.0,
    watchlist: list[str] | None = None,
    started_at_ms: int | None = None,
    ended_at_ms: int | None = None,
    keep_audio: bool = False,
    delete_source: bool | None = None,
    vad: SileroVAD | None = None,
    transcriber: TranscriberBackend | None = None,
) -> dict[str, Any]:
    """Run verbatim ASR + prosody + inline editorial analysis on a focused practice clip.

    Fail-safe privacy invariant: raw practice audio is ONLY deleted AFTER SQLite commit
    succeeds (unless keep_audio=True or config.retention_hours > 0).
    """
    config.ensure_dirs()
    audio_path = Path(audio_path).expanduser().resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Practice audio file not found: {audio_path}")

    pcm = load_audio_mono_16k(audio_path, sample_rate=config.sample_rate)
    if pcm.size < int(0.4 * config.sample_rate):
        raise ValueError("Practice recording is too short (< 0.4s) to analyze.")

    total_duration_sec = pcm.size / float(config.sample_rate)
    now_ms = int(round(time.time() * 1000))
    end_ms = int(ended_at_ms) if ended_at_ms is not None else now_ms
    start_ms = int(started_at_ms) if started_at_ms is not None else max(0, end_ms - int(round(total_duration_sec * 1000)))
    local_date = local_date_from_epoch_ms(start_ms, tz_name=config.timezone)

    # Segment long 5-10 min practice audio cleanly via offline Silero VAD so Parakeet stays fast & accurate
    if vad is None:
        vad_model = config.models_dir / "silero_vad.onnx"
        if vad_model.exists():
            vad = SileroVAD.from_models_dir(
                config.models_dir,
                sample_rate=config.sample_rate,
                threshold=max(0.35, config.vad_threshold - 0.08),
                min_silence_duration=0.75,
                min_speech_duration=0.25,
                max_speech_duration=40.0,
            )

    segments_pcm: list[tuple[float, np.ndarray]] = []
    if vad is not None:
        for seg in vad.segment_audio(pcm):
            segments_pcm.append((seg.start_ms / 1000.0, seg.samples))

    if not segments_pcm:
        # Check if audio actually has voice energy even if VAD missed it
        rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2) + 1e-12))
        if rms < 1e-4:
            raise ValueError("No speech detected in practice recording (audio appears silent).")
        # Chunk directly in 35s windows
        win = int(35.0 * config.sample_rate)
        for offset in range(0, pcm.size, win):
            chunk = pcm[offset : offset + win]
            if chunk.size >= int(0.4 * config.sample_rate):
                segments_pcm.append((offset / float(config.sample_rate), chunk))

    if transcriber is None:
        transcriber = create_transcriber(config)

    text_parts: list[str] = []
    all_words: list[WordToken] = []
    seg_dropoffs: list[float] = []
    seg_snrs: list[float] = []

    for seg_offset_sec, seg_samples in segments_pcm:
        tr = transcriber.transcribe(seg_samples, sample_rate=config.sample_rate)
        seg_text = tr.text.strip()
        if seg_text:
            text_parts.append(seg_text)
            for w in tr.words:
                all_words.append(
                    WordToken(
                        word=w.word,
                        start=round(seg_offset_sec + w.start, 3),
                        end=round(seg_offset_sec + w.end, 3),
                        probability=w.probability,
                    )
                )
            seg_dropoffs.append(compute_energy_dropoff_ratio(seg_samples, sample_rate=config.sample_rate))
            seg_snrs.append(estimate_snr_db(seg_samples, sample_rate=config.sample_rate))

    full_text = " ".join(text_parts).strip()
    if not full_text:
        raise ValueError("No intelligible speech transcribed from practice recording.")

    metrics = analyze_utterance(
        text=full_text,
        words=all_words,
        audio=pcm,
        sample_rate=config.sample_rate,
    )
    avg_dropoff = round(sum(seg_dropoffs) / len(seg_dropoffs), 3) if seg_dropoffs else metrics.energy_dropoff_ratio
    avg_snr = round(sum(seg_snrs) / len(seg_snrs), 2) if seg_snrs else metrics.snr_db

    ann = annotate_transcript(full_text, all_words)
    clean_watchlist = [w.strip() for w in (watchlist or []) if w.strip()]
    watchlist_hits = _count_watchlist_hits(full_text, clean_watchlist)

    metrics_dict = {
        "duration_sec": metrics.duration_sec,
        "speech_sec": metrics.speech_sec,
        "word_count": metrics.word_count,
        "wpm": metrics.wpm,
        "pause_count": metrics.pause_count,
        "long_pause_count": metrics.long_pause_count,
        "avg_pause_sec": metrics.avg_pause_sec,
        "filler_count": metrics.filler_count,
        "fillers_per_min": metrics.fillers_per_min,
        "filler_breakdown": metrics.filler_breakdown,
        "hedge_count": metrics.hedge_count,
        "hedges_per_min": metrics.hedges_per_min,
        "hedge_breakdown": metrics.hedge_breakdown,
        "repetition_count": metrics.repetition_count,
        "avg_sentence_words": metrics.avg_sentence_words,
        "snr_db": avg_snr,
        "energy_dropoff_ratio": avg_dropoff,
    }
    coaching = generate_practice_coaching(
        text=full_text,
        metrics=metrics_dict,
        deliberate_pause_count=int(ann["deliberate_pause_count"]),
        watchlist=clean_watchlist,
        watchlist_hits=watchlist_hits,
        topic_title=topic_title,
        config=config,
    )

    session_key = f"practice_{start_ms}_{uuid.uuid4().hex[:8]}"
    keep_final_audio = keep_audio or config.retention_hours > 0
    is_internal_temp = _is_within_dir(audio_path, config.data_dir)
    should_remove_source = is_internal_temp if delete_source is None else bool(delete_source)

    saved_audio_path: str | None = None
    staged_dest: Path | None = None
    if keep_final_audio:
        config.practice_audio_dir.mkdir(parents=True, exist_ok=True)
        dest_audio = config.practice_audio_dir / f"{session_key}{audio_path.suffix or '.m4a'}"
        if audio_path != dest_audio:
            tmp_dest = config.practice_audio_dir / f".tmp-{dest_audio.name}"
            shutil.copy2(audio_path, tmp_dest)
            tmp_dest.replace(dest_audio)
            staged_dest = dest_audio
        saved_audio_path = str(dest_audio)

    words_payload = [
        {
            "word": w.word,
            "start": round(w.start, 3),
            "end": round(w.end, 3),
            "prob": round(w.probability, 3),
        }
        for w in all_words
    ]

    store = SpeechStore(config.db_path)
    rec = PracticeSessionRecord(
        session_key=session_key,
        local_date=local_date,
        started_at_ms=start_ms,
        ended_at_ms=end_ms,
        duration_sec=metrics.duration_sec,
        speech_sec=metrics.speech_sec,
        topic_title=topic_title,
        topic_goal=topic_goal,
        target_minutes=float(target_minutes),
        watchlist_json=json.dumps(clean_watchlist),
        text=full_text,
        words_json=json.dumps(words_payload),
        annotations_json=json.dumps(ann["spans"]),
        word_count=metrics.word_count,
        wpm=metrics.wpm,
        pause_count=metrics.pause_count,
        deliberate_pause_count=int(ann["deliberate_pause_count"]),
        long_pause_count=metrics.long_pause_count,
        avg_pause_sec=metrics.avg_pause_sec,
        filler_count=metrics.filler_count,
        fillers_per_min=metrics.fillers_per_min,
        filler_breakdown_json=json.dumps(metrics.filler_breakdown),
        hedge_count=metrics.hedge_count,
        hedges_per_min=metrics.hedges_per_min,
        hedge_breakdown_json=json.dumps(metrics.hedge_breakdown),
        watchlist_hits_json=json.dumps(watchlist_hits),
        repetition_count=metrics.repetition_count,
        avg_sentence_words=metrics.avg_sentence_words,
        snr_db=avg_snr,
        energy_dropoff_ratio=avg_dropoff,
        coaching_json=json.dumps(coaching),
        audio_path=saved_audio_path,
    )

    try:
        session_id = store.record_practice_session(rec)
    except Exception:
        # Fail-safe: leave source audio untouched on DB failure and remove any staged archive copy
        if staged_dest is not None:
            staged_dest.unlink(missing_ok=True)
        raise

    # Privacy & ephemeral audio: only delete internal/temp source AFTER SQLite commit succeeded
    if should_remove_source and audio_path.exists():
        if staged_dest is None or audio_path != staged_dest:
            audio_path.unlink(missing_ok=True)

    stored = store.get_practice_session(session_id)
    assert stored is not None
    return stored


def export_practice_gemini_prompt(
    config: AppConfig,
    session_id: int,
) -> dict[str, str]:
    """Export a tight, paste-ready Gemini coaching prompt for a specific practice session."""
    config.ensure_dirs()
    store = SpeechStore(config.db_path)
    sess = store.get_practice_session(session_id)
    if sess is None:
        raise ValueError(f"Practice session #{session_id} not found.")

    datasets_dir = config.data_dir / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    out_path = datasets_dir / f"practice_prompt_{sess['session_key']}.md"

    audio_line = (
        f"Audio Recording: {sess['audio_path']}\n\n"
        if sess.get("audio_path") and Path(str(sess["audio_path"])).exists()
        else ""
    )
    prompt = (
        f"{audio_line}"
        f"You are a candid, high-precision speaking coach reviewing my focused practice drill ({sess['local_date']}).\n\n"
        f"**Drill Topic:** {sess['topic_title']}\n"
        f"**Goal:** {sess['topic_goal']}\n"
        f"**Watchlist (words to avoid):** {', '.join(sess['watchlist']) or '(none)'}\n"
        f"**Watchlist Hits:** {json.dumps(sess['watchlist_hits'])}\n\n"
        f"**Objective Metrics:**\n"
        f"- Duration: {sess['duration_sec']:.1f}s ({sess['word_count']} words)\n"
        f"- Pace: {sess['wpm']} WPM\n"
        f"- Fillers: {sess['fillers_per_min']}/min ({sess['filler_count']} total) -> {json.dumps(sess['filler_breakdown'])}\n"
        f"- Hedges: {sess['hedges_per_min']}/min ({sess['hedge_count']} total) -> {json.dumps(sess['hedge_breakdown'])}\n"
        f"- Deliberate clean pauses: {sess['deliberate_pause_count']}\n"
        f"- Ending vocal energy ratio: {sess['energy_dropoff_ratio']} (< 0.68 = trailing off)\n\n"
        f"**Verbatim Transcript (fillers intentionally preserved):**\n"
        f"\"{sess['text']}\"\n\n"
        "Respond tightly with:\n"
        "1. Structure & clarity critique (did I lead with the thesis and signpost transitions?).\n"
        "2. Top 2 subconscious crutch/hedging patterns in this clip.\n"
        "3. 3 concrete Before -> Sharper rewrites of my exact sentences.\n"
        "4. One tailored 5-minute follow-up drill for tomorrow.\n"
    )
    out_path.write_text(prompt, encoding="utf-8")
    return {"prompt_path": str(out_path), "prompt": prompt}


def _build_saying_ledger(
    utterances_7d: list[dict[str, Any]],
    practice_7d: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build 'What You're Saying' ranked crutches/hedges/stutters from 7-day data."""
    source = [u for u in utterances_7d if int(u.get("word_count", 0)) > 0]
    window_label = "7-day crutches"
    if not source and practice_7d:
        source = [p for p in practice_7d if int(p.get("word_count", 0)) > 0]
        window_label = "practice drills"

    if not source:
        return {"window_label": window_label, "items": []}

    total_mins = max(sum(float(r.get("duration_sec", 0.0)) for r in source) / 60.0, 1.0 / 60.0)
    counts: Counter[tuple[str, str]] = Counter()
    for r in source:
        for k, v in (r.get("filler_breakdown") or {}).items():
            counts[(str(k), "filler")] += int(v)
        for k, v in (r.get("hedge_breakdown") or {}).items():
            counts[(str(k), "hedge")] += int(v)
        reps = int(r.get("repetition_count", 0))
        if reps > 0:
            counts[("stutters / restarts", "stutter")] += reps

    top = counts.most_common(6)
    max_cnt = top[0][1] if top else 1
    items = [
        {
            "phrase": phrase,
            "kind": kind,
            "count": int(cnt),
            "per_min": round(cnt / total_mins, 2),
            "ratio": round(cnt / float(max_cnt), 3),
        }
        for (phrase, kind), cnt in top
    ]
    return {"window_label": window_label, "items": items}


def build_studio_snapshot(config: AppConfig) -> dict[str, Any]:
    """Assemble the complete real-time Studio JSON payload for Speech Improver.app."""
    config.ensure_dirs()
    store = SpeechStore(config.db_path)

    tz = ZoneInfo(config.timezone)
    today_dt = datetime.now(timezone.utc).astimezone(tz).date()
    today_str = today_dt.isoformat()
    start_7d = (today_dt - timedelta(days=6)).isoformat()
    prev_7d_start = (today_dt - timedelta(days=13)).isoformat()
    prev_7d_end = (today_dt - timedelta(days=7)).isoformat()

    daemon = get_live_daemon_status(config)
    today_utts = store.get_utterances(start_date=today_str, end_date=today_str)
    utts_7d = store.get_utterances(start_date=start_7d, end_date=today_str)
    utts_prev_7d = store.get_utterances(start_date=prev_7d_start, end_date=prev_7d_end)
    practice_sessions = store.get_practice_sessions(limit=15)
    practice_7d = store.get_practice_sessions(start_date=start_7d, end_date=today_str, limit=500)

    today_stats = _aggregate_utterances(today_utts)
    stats_7d = _aggregate_utterances(utts_7d)
    stats_prev_7d = _aggregate_utterances(utts_prev_7d)

    # Active KPI source: prefer today's passive data; if none processed yet today, show 7d or practice clearly labeled
    has_today = today_stats["utterance_count"] > 0
    if has_today:
        kpi_source = today_stats
        kpi_window = "today"
        mac_minutes = round(
            sum(float(u["duration_sec"]) for u in today_utts if u["source"] == "mac") / 60.0, 1
        )
        phone_minutes = round(
            sum(float(u["duration_sec"]) for u in today_utts if u["source"] == "phone") / 60.0, 1
        )
    elif stats_7d["utterance_count"] > 0:
        kpi_source = stats_7d
        kpi_window = "7d"
        mac_minutes = round(
            sum(float(u["duration_sec"]) for u in utts_7d if u["source"] == "mac") / 60.0, 1
        )
        phone_minutes = round(
            sum(float(u["duration_sec"]) for u in utts_7d if u["source"] == "phone") / 60.0, 1
        )
    elif practice_7d:
        total_dur = sum(float(p["duration_sec"]) for p in practice_7d)
        total_mins = max(total_dur / 60.0, 1e-6)
        wpm_vals = [float(p["wpm"]) for p in practice_7d if float(p["wpm"]) > 0]
        dropoffs = [float(p["energy_dropoff_ratio"]) for p in practice_7d]
        trailing_cnt = sum(1 for d in dropoffs if d < 0.68)
        hedges_c: Counter[str] = Counter()
        for p in practice_7d:
            hedges_c.update(p.get("hedge_breakdown") or {})
        kpi_source = {
            "utterance_count": len(practice_7d),
            "total_minutes": round(total_dur / 60.0, 1),
            "avg_wpm": round(sum(wpm_vals) / len(wpm_vals), 1) if wpm_vals else 0.0,
            "fillers_per_min": round(sum(int(p["filler_count"]) for p in practice_7d) / total_mins, 2),
            "hedges_per_min": round(sum(int(p["hedge_count"]) for p in practice_7d) / total_mins, 2),
            "top_hedges": hedges_c.most_common(4),
            "trailing_off_pct": round((trailing_cnt / len(dropoffs)) * 100.0, 1) if dropoffs else 0.0,
            "avg_dropoff": round(sum(dropoffs) / len(dropoffs), 3) if dropoffs else 1.0,
        }
        kpi_window = "practice"
        mac_minutes = kpi_source["total_minutes"]
        phone_minutes = 0.0
    else:
        kpi_source = today_stats
        kpi_window = "empty"
        mac_minutes = 0.0
        phone_minutes = 0.0

    fillers_delta_pct: float | None = None
    if stats_prev_7d["utterance_count"] > 0 and stats_prev_7d["fillers_per_min"] > 0 and kpi_source["utterance_count"] > 0:
        fillers_delta_pct = round(
            ((kpi_source["fillers_per_min"] - stats_prev_7d["fillers_per_min"]) / stats_prev_7d["fillers_per_min"]) * 100.0,
            1,
        )

    ending_conviction_pct = (
        round(max(0.0, min(100.0, 100.0 - float(kpi_source["trailing_off_pct"]))), 1)
        if int(kpi_source["utterance_count"]) > 0
        else None
    )

    # Build 7-day calendar trajectory (fillers, hedges, WPM, ending conviction)
    daily_rows = {r["local_date"]: r for r in store.get_daily_summary(days=14)}
    practice_by_day: dict[str, list[dict[str, Any]]] = {}
    for p in practice_7d:
        practice_by_day.setdefault(str(p["local_date"]), []).append(p)

    trend_7d: list[dict[str, Any]] = []
    for offset in range(6, -1, -1):
        d = today_dt - timedelta(days=offset)
        d_str = d.isoformat()
        day_lbl = "TODAY" if offset == 0 else d.strftime("%a").upper()
        row = daily_rows.get(d_str)
        if row and int(row.get("total_words", 0)) > 0:
            trend_7d.append(
                {
                    "date": d_str,
                    "label": day_lbl,
                    "has_data": True,
                    "source": "passive",
                    "minutes": float(row["total_minutes"]),
                    "wpm": float(row["avg_wpm"]),
                    "fillers_per_min": float(row["fillers_per_min"]),
                    "hedges_per_min": float(row["hedges_per_min"]),
                    "avg_dropoff": float(row["avg_dropoff"]),
                }
            )
        elif d_str in practice_by_day:
            plist = practice_by_day[d_str]
            mins = max(sum(float(p["duration_sec"]) for p in plist) / 60.0, 1e-6)
            trend_7d.append(
                {
                    "date": d_str,
                    "label": day_lbl,
                    "has_data": True,
                    "source": "practice",
                    "minutes": round(mins, 2),
                    "wpm": round(sum(float(p["wpm"]) for p in plist) / len(plist), 1),
                    "fillers_per_min": round(sum(int(p["filler_count"]) for p in plist) / mins, 2),
                    "hedges_per_min": round(sum(int(p["hedge_count"]) for p in plist) / mins, 2),
                    "avg_dropoff": round(sum(float(p["energy_dropoff_ratio"]) for p in plist) / len(plist), 3),
                }
            )
        else:
            trend_7d.append(
                {
                    "date": d_str,
                    "label": day_lbl,
                    "has_data": False,
                    "source": "none",
                    "minutes": 0.0,
                    "wpm": 0.0,
                    "fillers_per_min": 0.0,
                    "hedges_per_min": 0.0,
                    "avg_dropoff": 0.0,
                }
            )

    # Recent verified utterances (newest first, capped to 20)
    all_recent = store.get_utterances(start_date=start_7d, end_date=today_str)
    recent_utts_out = [
        {
            "id": int(u["id"]),
            "local_date": u["local_date"],
            "time": datetime.fromtimestamp(int(u["start_ms"]) / 1000.0, tz=timezone.utc).astimezone(tz).strftime("%H:%M"),
            "source": u["source"],
            "duration_sec": float(u["duration_sec"]),
            "wpm": float(u["wpm"]),
            "filler_count": int(u["filler_count"]),
            "hedge_count": int(u["hedge_count"]),
            "energy_dropoff_ratio": float(u["energy_dropoff_ratio"]),
            "text": u["text"],
        }
        for u in reversed(all_recent[-20:])
    ]

    vp_info: dict[str, Any] | None = None
    if config.voiceprint_path.exists():
        vp = VoiceprintProfile.load(config.voiceprint_path)
        vp_info = {
            "owner": vp.owner,
            "sources": list(vp.source_centroids.keys()),
            "references": len(vp.reference_embeddings),
        }

    speaker_mem = load_speaker_memory(config)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "today_date": today_str,
        "daemon": daemon,
        "voiceprint": vp_info,
        "active_focus": store.get_active_focus(),
        "audit_counts": store.get_audit_counts(),
        "ai_coach": {
            "enabled": bool(config.ai_coach_enabled),
            "provider": config.ai_coach_provider,
            "model": config.ai_coach_model,
            "ready": is_ai_coach_ready(config),
            "sessions_learned": int(speaker_mem.get("sessions_analyzed", 0)),
        },
        "speaker_memory": speaker_mem,
        "daily_ai_review": store.get_daily_ai_review(),
        "kpis": {
            "window": kpi_window,
            "verified_minutes": round(float(kpi_source["total_minutes"]), 1),
            "today_verified_minutes": round(float(today_stats["total_minutes"]), 1),
            "mac_minutes": mac_minutes,
            "phone_minutes": phone_minutes,
            "utterance_count": int(kpi_source["utterance_count"]),
            "avg_wpm": round(float(kpi_source["avg_wpm"]), 1),
            "fillers_per_min": round(float(kpi_source["fillers_per_min"]), 2),
            "fillers_delta_pct": fillers_delta_pct,
            "hedges_per_min": round(float(kpi_source["hedges_per_min"]), 2),
            "top_hedges": [str(k) for k, _ in kpi_source.get("top_hedges", [])[:2]],
            "ending_conviction_pct": ending_conviction_pct,
            "trailing_off_pct": round(float(kpi_source["trailing_off_pct"]), 1),
        },
        "saying": _build_saying_ledger(utts_7d, practice_7d),
        "not_saying": compute_missing_habits(utts_7d, practice_7d),
        "trend_7d": trend_7d,
        "drills": propose_practice_drills(store, config),
        "practice_sessions": practice_sessions,
        "recent_utterances": recent_utts_out,
    }
