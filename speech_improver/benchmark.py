"""Head-to-head parallel benchmark: Deterministic Engine vs. Gemini 4 Neon (+ Longitudinal Memory).

Evaluates both coaching engines on:
  1. Devang's real verified utterances from SQLite (if present), PLUS
  2. Controlled scenario cases (technical fillers, hedged opinion, rushed trailing postmortem,
     clean control for false-positive restraint, and longitudinal memory follow-up).

All scores are computed deterministically from real outputs (zero fabricated numbers).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import replace
from datetime import datetime, timezone
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

from speech_improver.ai_coach import (
    coach_text_with_neon,
    default_speaker_memory,
    merge_memory_updates,
    run_parallel_coaching,
)
from speech_improver.config import AppConfig
from speech_improver.metrics import (
    HEDGE_PHRASES,
    HEDGE_SINGLE_WORDS,
    HESITATION_FILLERS,
    MULTIWORD_FILLERS,
    SINGLE_DISCOURSE_FILLERS,
    _WORD_RE,
    analyze_utterance,
)
from speech_improver.practice import (
    annotate_transcript,
    generate_practice_coaching,
    propose_practice_drills,
)
from speech_improver.storage import SpeechStore

_STOPWORDS = {
    "about", "after", "again", "against", "almost", "also", "always", "another",
    "because", "before", "being", "between", "could", "every", "first", "found",
    "going", "great", "have", "having", "ideas", "instead", "just", "keep",
    "might", "more", "most", "much", "never", "other", "pause", "point",
    "really", "right", "sentence", "sentences", "should", "silence", "since",
    "speak", "speaking", "start", "still", "structure", "system", "their",
    "there", "these", "thing", "things", "think", "this", "those", "through",
    "today", "under", "using", "very", "volume", "where", "which", "while",
    "without", "words", "work", "working", "would", "your", "yourself",
    "basically", "actually", "literally", "like", "kind", "sort", "maybe",
    "probably", "guess", "mean", "know", "explain", "recent", "recently",
}


def _content_keywords(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _WORD_RE.findall(text)
        if len(tok) >= 5 and tok.lower() not in _STOPWORDS
    }


def _residual_crutch_count(text: str) -> int:
    low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    cnt = 0
    for phrase in (*MULTIWORD_FILLERS, *HEDGE_PHRASES):
        cnt += len(re.findall(rf"(?<![a-z']){re.escape(phrase)}(?![a-z'])", low))
    for tok in _WORD_RE.findall(low):
        if tok in HESITATION_FILLERS or tok in SINGLE_DISCOURSE_FILLERS or tok in HEDGE_SINGLE_WORDS:
            cnt += 1
    return cnt


def _jaccard_distance(a: str, b: str) -> float:
    sa = {t.lower() for t in _WORD_RE.findall(a)}
    sb = {t.lower() for t in _WORD_RE.findall(b)}
    if not sa and not sb:
        return 0.0
    union = sa | sb
    return 1.0 - (len(sa & sb) / float(len(union)))


def _score_rewrite_quality(rewrites: list[dict[str, Any]], is_clean_control: bool) -> float:
    if is_clean_control:
        # Clean speech should have few/zero forced rewrites, or ultra-clean polish without crutches
        if not rewrites:
            return 100.0
        clean_ok = all(_residual_crutch_count(str(r.get("after", ""))) == 0 for r in rewrites)
        return 90.0 if clean_ok else 50.0

    if not rewrites:
        return 10.0

    scores: list[float] = []
    for rw in rewrites[:2]:
        before = str(rw.get("before", "")).strip()
        after = str(rw.get("after", "")).strip()
        why = str(rw.get("why", "")).strip()
        if not after:
            scores.append(0.0)
            continue
        before_crutches = _residual_crutch_count(before) if before else 1
        after_crutches = _residual_crutch_count(after)
        # 1. Filler/hedge elimination (40 pts)
        cleanup = 40.0 if after_crutches == 0 else max(0.0, 40.0 * (1.0 - after_crutches / max(1, before_crutches)))
        # 2. Structural/semantic improvement vs mere word deletion (35 pts)
        # Pure regex deletion introduces 0 new words; genuine semantic rewrites introduce crisp new verbs/structure
        b_words = {t.lower() for t in _WORD_RE.findall(before)}
        a_words = {t.lower() for t in _WORD_RE.findall(after)}
        novel_ratio = (len(a_words - b_words) / float(max(1, len(a_words)))) if a_words else 0.0
        # Sweet spot: 15%-65% refreshed phrasing (preserves meaning while genuinely tightening syntax)
        if 0.12 <= novel_ratio <= 0.70:
            semantic = 35.0
        elif novel_ratio > 0.0:
            semantic = 20.0
        else:
            semantic = 8.0  # Pure deletion only
        # 3. Explanation & polish (25 pts)
        has_why = 15.0 if len(why) >= 15 else 0.0
        no_awkward_double_punct = 10.0 if not re.search(r",\s*,|\.\s*,|^\s*,", after) else 0.0
        scores.append(min(100.0, cleanup + semantic + has_why + no_awkward_double_punct))
    return round(sum(scores) / len(scores), 1)


def _score_diagnosis_depth(
    coaching: dict[str, Any],
    expected_signals: list[str],
    is_clean_control: bool,
) -> float:
    blob_parts = [
        str(coaching.get("executive_summary", "")),
        str(coaching.get("next_drill_tip", "")),
        " ".join(str(x) for x in coaching.get("wins", [])),
        " ".join(str(x) for x in coaching.get("fixes", [])),
    ]
    diag = coaching.get("diagnosis")
    if isinstance(diag, dict):
        blob_parts.extend(str(v) for v in diag.values())
    blob = " ".join(blob_parts).lower()

    if is_clean_control:
        # Reward restraint: should NOT falsely accuse clean speech of high fillers/hedges/trailing off/rushing
        false_alarms = 0
        for bad in (
            "high filler",
            "too many filler",
            "filler overload",
            "excessive filler",
            "tentative framing",
            "too much hedging",
            "heavy hedging",
            "trailed off",
            "trailing off",
            "ran hot",
            "too fast",
            "rushed pace",
        ):
            if bad in blob:
                false_alarms += 1
        has_positive = any(k in blob for k in ("signpost", "crisp", "clean", "steady", "strong", "clear", "direct"))
        base = 100.0 if has_positive else 75.0
        return round(max(0.0, base - false_alarms * 25.0), 1)

    signal_keywords: dict[str, tuple[str, ...]] = {
        "fillers": ("filler", "basically", "um", "uh", "like", "crutch"),
        "hedges": ("hedge", "hedging", "tentative", "kind of", "maybe", "i guess", "soften"),
        "buried_thesis": ("thesis", "lead", "opening", "upfront", "buried", "main point", "first sentence"),
        "fast_pace": ("pace", "wpm", "fast", "rush", "slow down", "speed", "breath"),
        "trailing_off": ("trail", "ending", "volume", "last", "projection", "fade", "drop"),
        "rambling": ("long sentence", "run-on", "rambling", "split", "shorter", "concise", "clause"),
        "pauses": ("pause", "silence", "silent", "beat", "breathe"),
        "signposts": ("signpost", "structure", "transition", "first", "frame"),
    }

    hits = 0
    for sig in expected_signals:
        kws = signal_keywords.get(sig, (sig,))
        if any(kw in blob for kw in kws):
            hits += 1
    recall = (hits / float(max(1, len(expected_signals)))) * 80.0
    # Bonus 20 pts for multi-dimensional diagnosis (structure + delivery + hidden pattern)
    richness = 20.0 if isinstance(diag, dict) and all(len(str(diag.get(k, ""))) >= 20 for k in ("structure", "delivery", "clarity", "hidden_pattern")) else 5.0
    return round(min(100.0, recall + richness), 1)


def _score_drill_personalization(
    drill: dict[str, Any] | None,
    transcript: str,
    topic_title: str,
) -> float:
    if not isinstance(drill, dict):
        return 0.0
    drill_blob = " ".join(
        [
            str(drill.get("title", "")),
            str(drill.get("goal", "")),
            str(drill.get("reason", "")),
            " ".join(str(c) for c in (drill.get("cues") or [])),
        ]
    )
    source_kw = _content_keywords(transcript + " " + topic_title)
    drill_kw = _content_keywords(drill_blob)
    overlap = source_kw & drill_kw
    # 0 overlap = generic static template (20 pts); 1 = 55; 2 = 80; 3+ = 100
    if len(overlap) >= 3:
        return 100.0
    if len(overlap) == 2:
        return 82.0
    if len(overlap) == 1:
        return 58.0
    return 20.0


def _score_memory_adaptation(
    coaching: dict[str, Any],
    memory: dict[str, Any],
) -> float:
    if int(memory.get("sessions_analyzed", 0)) == 0:
        return 0.0
    blob_parts = [
        str(coaching.get("executive_summary", "")),
        str(coaching.get("next_drill_tip", "")),
        " ".join(str(x) for x in coaching.get("wins", [])),
        " ".join(str(x) for x in coaching.get("fixes", [])),
    ]
    diag = coaching.get("diagnosis")
    if isinstance(diag, dict):
        blob_parts.extend(str(v) for v in diag.values())
    nd = coaching.get("tailored_next_drill")
    if isinstance(nd, dict):
        blob_parts.extend([str(nd.get("title", "")), str(nd.get("reason", ""))])
    blob = " ".join(blob_parts).lower()

    mem_terms: set[str] = set()
    for field in ("priority_habits", "recurring_patterns", "recent_topics"):
        for item in memory.get(field) or []:
            mem_terms.update(_content_keywords(str(item)))
    temporal_cues = any(
        cue in blob
        for cue in ("recurring", "again", "previous", "prior", "history", "progress", "pattern", "last session", "memory", "still", "improved")
    )
    overlap = len(mem_terms & _content_keywords(blob))
    score = (45.0 if temporal_cues else 0.0) + min(55.0, overlap * 18.0)
    return round(min(100.0, score), 1)


def build_benchmark_cases(config: AppConfig) -> list[dict[str, Any]]:
    """Build real-data + controlled-scenario benchmark cases."""
    cases: list[dict[str, Any]] = []
    store = SpeechStore(config.db_path)
    real_utts = [u for u in store.get_utterances() if int(u.get("word_count", 0)) >= 4]
    if real_utts:
        picked = real_utts[-12:]
        combined_text = " ".join(str(u["text"]).strip() for u in picked).strip()
        total_dur = sum(float(u["duration_sec"]) for u in picked)
        wpm_vals = [float(u["wpm"]) for u in picked if float(u["wpm"]) > 0]
        avg_wpm = round(sum(wpm_vals) / len(wpm_vals), 1) if wpm_vals else 150.0
        avg_drop = round(sum(float(u["energy_dropoff_ratio"]) for u in picked) / len(picked), 3)
        pauses = sum(int(u["pause_count"]) for u in picked)
        dates_used = sorted({str(u.get("local_date", "")) for u in picked if u.get("local_date")})
        srcs_used = sorted({str(u.get("source", "")).title() for u in picked if u.get("source")})
        date_span = dates_used[0] if len(dates_used) == 1 else f"{dates_used[0]}..{dates_used[-1]}" if dates_used else "Recent"
        src_lbl = "/".join(srcs_used) if srcs_used else "Captured"
        fake_audio = np.ones(max(16000, int(total_dur * 16000)), dtype=np.float32) * 0.1
        m = analyze_utterance(combined_text, [], fake_audio, sample_rate=16000)
        expected = []
        if m.fillers_per_min >= 3.0:
            expected.append("fillers")
        if m.hedges_per_min >= 1.2:
            expected.append("hedges")
        if avg_wpm >= 170.0:
            expected.append("fast_pace")
        if avg_drop < 0.68:
            expected.append("trailing_off")
        if not expected:
            expected = ["pauses", "signposts"]
        cases.append(
            {
                "id": "real_captured_today",
                "label": f"Real Captured Speech ({date_span} {src_lbl} Audio)",
                "is_real": True,
                "is_clean_control": False,
                "uses_longitudinal_memory": False,
                "topic_title": "Natural ambient Mac speech captured today",
                "topic_goal": "Identify genuine subconscious habits and high-leverage rewrites.",
                "watchlist": list(m.filler_breakdown.keys())[:3] or ["like", "basically", "um"],
                "text": combined_text,
                "metrics": {
                    "duration_sec": round(total_dur, 1),
                    "word_count": m.word_count,
                    "wpm": avg_wpm,
                    "filler_count": m.filler_count,
                    "fillers_per_min": round(m.filler_count / max(total_dur / 60.0, 1e-3), 2),
                    "filler_breakdown": m.filler_breakdown,
                    "hedge_count": m.hedge_count,
                    "hedges_per_min": round(m.hedge_count / max(total_dur / 60.0, 1e-3), 2),
                    "hedge_breakdown": m.hedge_breakdown,
                    "avg_sentence_words": m.avg_sentence_words,
                    "energy_dropoff_ratio": avg_drop,
                },
                "deliberate_pause_count": pauses,
                "expected_signals": expected,
            }
        )

    synthetic_specs = [
        {
            "id": "tech_architecture_fillers",
            "label": "Technical Breakdown (Heavy Fillers + Buried Thesis)",
            "is_real": False,
            "is_clean_control": False,
            "uses_longitudinal_memory": False,
            "topic_title": "Explain the CoreML Silero VAD + WeSpeaker audio pipeline",
            "topic_goal": "Structure as Problem -> Architecture -> Tradeoff with zero filler bridges.",
            "watchlist": ["basically", "like", "um"],
            "text": (
                "So basically, um, when I started building the audio daemon, I was like looking at "
                "whether we should run Whisper all day, and um, that would basically burn the MacBook battery "
                "really fast, you know. So like we kind of split it into two stages where CoreML Silero VAD "
                "runs on the Neural Engine and only saves speech chunks, and then at night WeSpeaker filters "
                "out roommates before Parakeet transcribes everything."
            ),
            "duration_sec": 24.0,
            "wpm": 172.0,
            "dropoff": 0.81,
            "deliberate_pause_count": 1,
            "expected_signals": ["fillers", "hedges", "buried_thesis", "rambling", "pauses"],
        },
        {
            "id": "hedged_opinion_soft_opening",
            "label": "Opinion Defense (Tentative Hedging + Soft Opening)",
            "is_real": False,
            "is_clean_control": False,
            "uses_longitudinal_memory": False,
            "topic_title": "Defend why local-first privacy beats cloud always-on wearables",
            "topic_goal": "Lead with a bold thesis in sentence 1; eliminate hedging.",
            "watchlist": ["I guess", "maybe", "kind of"],
            "text": (
                "So I guess maybe local-first recording is kind of better than cloud pendants, if that makes sense. "
                "I mean, I might be wrong, but people sort of underestimate how sketchy it is to stream every "
                "conversation to a third-party server, and probably keeping ephemeral audio deleted right after "
                "SQLite commits is a little bit safer in a way."
            ),
            "duration_sec": 22.0,
            "wpm": 149.0,
            "dropoff": 0.74,
            "deliberate_pause_count": 2,
            "expected_signals": ["hedges", "buried_thesis", "signposts"],
        },
        {
            "id": "rushed_postmortem_trailing",
            "label": "Rushed Bug Postmortem (194 WPM + Trailing Endings)",
            "is_real": False,
            "is_clean_control": False,
            "uses_longitudinal_memory": False,
            "topic_title": "Walk through debugging the campus Wi-Fi captive portal timeout",
            "topic_goal": "Keep 145 WPM, pause between clauses, land endings firmly.",
            "watchlist": ["actually", "so yeah", "uh"],
            "text": (
                "Actually we hit this weird FortiGate EOF error because the Automate flow jumped straight "
                "to posting credentials without running a GET on the magic token URL first and then on top "
                "of that strict Private DNS over port 853 was getting blocked by the campus firewall so Android "
                "refused to validate the Wi-Fi connection until we flipped it to opportunistic mode, so yeah."
            ),
            "duration_sec": 19.0,
            "wpm": 194.0,
            "dropoff": 0.54,
            "deliberate_pause_count": 0,
            "expected_signals": ["fast_pace", "trailing_off", "rambling", "pauses", "fillers"],
        },
        {
            "id": "clean_baseline_control",
            "label": "Clean Control Talk (False-Positive Restraint Test)",
            "is_real": False,
            "is_clean_control": True,
            "uses_longitudinal_memory": False,
            "topic_title": "Explain why energy conservation governs orbital mechanics",
            "topic_goal": "Crisp signposting, steady 148 WPM, strong endings.",
            "watchlist": ["like", "basically", "um"],
            "text": (
                "First, an orbit is simply perpetual free fall balanced by tangential velocity. "
                "The core tradeoff is kinetic energy against gravitational potential energy. "
                "When a spacecraft fires prograde at periapsis, its apoapsis rises cleanly on the opposite side. "
                "In short, every orbital maneuver is an energy transfer."
            ),
            "duration_sec": 20.0,
            "wpm": 148.0,
            "dropoff": 0.92,
            "deliberate_pause_count": 5,
            "expected_signals": [],
        },
        {
            "id": "longitudinal_followup",
            "label": "Longitudinal Follow-Up (Tests Memory Adaptation Over Time)",
            "is_real": False,
            "is_clean_control": False,
            "uses_longitudinal_memory": True,
            "topic_title": "Explain your quantum optics lab setup for the semester presentation",
            "topic_goal": "Apply lessons from prior sessions: direct opening, steady pace, crisp transitions.",
            "watchlist": ["basically", "kind of", "so yeah"],
            "text": (
                "Our interferometer measures phase shifts down to fractions of a wavelength. "
                "So basically we aligned the beam splitter first, and um the photodiode readout was kind of "
                "noisy until we isolated the optical table from air-conditioning vibrations, so yeah it worked."
            ),
            "duration_sec": 18.0,
            "wpm": 168.0,
            "dropoff": 0.62,
            "deliberate_pause_count": 1,
            "expected_signals": ["fillers", "hedges", "trailing_off", "pauses"],
        },
    ]

    for spec in synthetic_specs:
        fake_audio = np.ones(int(spec["duration_sec"] * 16000), dtype=np.float32) * 0.1
        m = analyze_utterance(spec["text"], [], fake_audio, sample_rate=16000)
        cases.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "is_real": spec["is_real"],
                "is_clean_control": spec["is_clean_control"],
                "uses_longitudinal_memory": spec["uses_longitudinal_memory"],
                "topic_title": spec["topic_title"],
                "topic_goal": spec["topic_goal"],
                "watchlist": spec["watchlist"],
                "text": spec["text"],
                "metrics": {
                    "duration_sec": spec["duration_sec"],
                    "word_count": m.word_count,
                    "wpm": spec["wpm"],
                    "filler_count": m.filler_count,
                    "fillers_per_min": round(m.filler_count / (spec["duration_sec"] / 60.0), 2),
                    "filler_breakdown": m.filler_breakdown,
                    "hedge_count": m.hedge_count,
                    "hedges_per_min": round(m.hedge_count / (spec["duration_sec"] / 60.0), 2),
                    "hedge_breakdown": m.hedge_breakdown,
                    "avg_sentence_words": m.avg_sentence_words,
                    "energy_dropoff_ratio": spec["dropoff"],
                },
                "deliberate_pause_count": spec["deliberate_pause_count"],
                "expected_signals": spec["expected_signals"],
            }
        )
    return cases


def run_benchmark(
    config: AppConfig,
    *,
    model: str | None = None,
    invoker: Callable[..., dict[str, Any]] | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Run parallel Deterministic vs. Gemini 4 Neon benchmark across real + controlled cases."""
    config.ensure_dirs()
    store = SpeechStore(config.db_path)
    cases = build_benchmark_cases(config)
    # Strictly exclude AI drills and disable Ollama so the Deterministic baseline is uncontaminated
    det_config = replace(config, ollama_model=None)
    det_drills = propose_practice_drills(store, det_config, include_ai=False)
    det_top_drill = det_drills[0] if det_drills else None

    # Evolving sandbox speaker memory (isolated from live data/speaker_memory.json during benchmark)
    bench_memory = default_speaker_memory()
    ai_model = model or config.ai_coach_model

    case_results: list[dict[str, Any]] = []

    for case in cases:
        text = case["text"]
        metrics = case["metrics"]
        watchlist = case["watchlist"]
        delib_pauses = int(case["deliberate_pause_count"])
        ann = annotate_transcript(text, [])
        from speech_improver.practice import _count_watchlist_hits

        watch_hits = _count_watchlist_hits(text, watchlist)
        # Snapshot memory passed into this case (populated for longitudinal_followup!)
        mem_for_case = dict(bench_memory) if case["uses_longitudinal_memory"] else default_speaker_memory()

        def _run_det(
            _text=text,
            _metrics=metrics,
            _delib=delib_pauses,
            _wl=watchlist,
            _wh=watch_hits,
            _topic=case["topic_title"],
        ) -> dict[str, Any]:
            return generate_practice_coaching(
                text=_text,
                metrics=_metrics,
                deliberate_pause_count=_delib,
                watchlist=_wl,
                watchlist_hits=_wh,
                topic_title=_topic,
                config=det_config,
            )

        def _run_ai(
            _text=text,
            _metrics=metrics,
            _delib=delib_pauses,
            _wl=watchlist,
            _wh=watch_hits,
            _topic=case["topic_title"],
            _goal=case["topic_goal"],
            _mem=mem_for_case,
        ) -> dict[str, Any]:
            return coach_text_with_neon(
                config,
                text=_text,
                topic_title=_topic,
                topic_goal=_goal,
                metrics=_metrics,
                deliberate_pause_count=_delib,
                watchlist=_wl,
                watchlist_hits=_wh,
                memory=_mem,
                model_override=ai_model,
                invoker=invoker,
            )

        par = run_parallel_coaching(_run_det, _run_ai)
        det_out = par["deterministic"] or {}
        ai_out = par["ai"]

        det_scores = {
            "rewrite_quality": _score_rewrite_quality(det_out.get("rewrites") or [], case["is_clean_control"]),
            "diagnosis_depth": _score_diagnosis_depth(det_out, case["expected_signals"], case["is_clean_control"]),
            "drill_personalization": _score_drill_personalization(det_top_drill, text, case["topic_title"]),
            "memory_adaptation": 0.0,
        }
        det_scores["overall"] = round(
            det_scores["rewrite_quality"] * 0.35
            + det_scores["diagnosis_depth"] * 0.40
            + det_scores["drill_personalization"] * 0.25,
            1,
        )

        if ai_out:
            ai_scores = {
                "rewrite_quality": _score_rewrite_quality(ai_out.get("rewrites") or [], case["is_clean_control"]),
                "diagnosis_depth": _score_diagnosis_depth(ai_out, case["expected_signals"], case["is_clean_control"]),
                "drill_personalization": _score_drill_personalization(
                    ai_out.get("tailored_next_drill"), text, case["topic_title"]
                ),
                "memory_adaptation": _score_memory_adaptation(ai_out, mem_for_case),
            }
            ai_scores["overall"] = round(
                ai_scores["rewrite_quality"] * 0.35
                + ai_scores["diagnosis_depth"] * 0.40
                + ai_scores["drill_personalization"] * 0.25,
                1,
            )
            # Feed non-control sessions into bench_memory so longitudinal_followup receives real accumulated memory
            if not case["is_clean_control"] and not case["uses_longitudinal_memory"]:
                bench_memory = merge_memory_updates(
                    bench_memory,
                    ai_out.get("memory_updates") or {},
                    date_str=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    source=case["id"],
                    summary=str(ai_out.get("executive_summary") or ""),
                    key_fix=str((ai_out.get("fixes") or [""])[0]),
                )
        else:
            ai_scores = {
                "rewrite_quality": 0.0,
                "diagnosis_depth": 0.0,
                "drill_personalization": 0.0,
                "memory_adaptation": 0.0,
                "overall": 0.0,
            }

        case_results.append(
            {
                "id": case["id"],
                "label": case["label"],
                "is_real": case["is_real"],
                "is_clean_control": case["is_clean_control"],
                "uses_longitudinal_memory": case["uses_longitudinal_memory"],
                "memory_sessions_passed": int(mem_for_case.get("sessions_analyzed", 0)),
                "input_metrics": metrics,
                "annotations_count": len(ann["spans"]),
                "deterministic": {
                    "latency_sec": par["deterministic_latency_sec"],
                    "scores": det_scores,
                    "output": det_out,
                    "error": par["deterministic_error"],
                },
                "gemini_neon": {
                    "latency_sec": par["ai_latency_sec"],
                    "scores": ai_scores,
                    "output": ai_out,
                    "error": par["ai_error"],
                },
            }
        )

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    det_all = [c["deterministic"] for c in case_results]
    ai_all = [c["gemini_neon"] for c in case_results]
    ai_ok = [a for a in ai_all if a["output"] is not None]
    long_cases = [c for c in case_results if c["uses_longitudinal_memory"]]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ai_model": ai_model,
        "cases_total": len(case_results),
        "ai_succeeded": len(ai_ok),
        "deterministic_avg": {
            "overall": _avg([x["scores"]["overall"] for x in det_all]),
            "rewrite_quality": _avg([x["scores"]["rewrite_quality"] for x in det_all]),
            "diagnosis_depth": _avg([x["scores"]["diagnosis_depth"] for x in det_all]),
            "drill_personalization": _avg([x["scores"]["drill_personalization"] for x in det_all]),
            "memory_adaptation": 0.0,
            "latency_sec": _avg([float(x["latency_sec"]) for x in det_all]),
        },
        "gemini_neon_avg": {
            # Average over ALL cases (penalizing failures as 0.0) so there is zero survivor bias
            "overall": _avg([x["scores"]["overall"] for x in ai_all]),
            "rewrite_quality": _avg([x["scores"]["rewrite_quality"] for x in ai_all]),
            "diagnosis_depth": _avg([x["scores"]["diagnosis_depth"] for x in ai_all]),
            "drill_personalization": _avg([x["scores"]["drill_personalization"] for x in ai_all]),
            "memory_adaptation": _avg([c["gemini_neon"]["scores"]["memory_adaptation"] for c in long_cases]),
            "latency_sec": _avg([float(x["latency_sec"]) for x in ai_ok]),
        },
        "gemini_neon_succeeded_only_avg": {
            "overall": _avg([x["scores"]["overall"] for x in ai_ok]),
            "rewrite_quality": _avg([x["scores"]["rewrite_quality"] for x in ai_ok]),
            "diagnosis_depth": _avg([x["scores"]["diagnosis_depth"] for x in ai_ok]),
            "drill_personalization": _avg([x["scores"]["drill_personalization"] for x in ai_ok]),
            "latency_sec": _avg([float(x["latency_sec"]) for x in ai_ok]),
        },
        "cases": case_results,
    }

    if write_reports:
        def _atomic_write_text(dest: Path, text_data: str) -> None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp")
            tmp_p = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(text_data)
                    fh.flush()
                tmp_p.replace(dest)
            except Exception:
                tmp_p.unlink(missing_ok=True)
                raise

        json_path = config.reports_dir / "benchmark_latest.json"
        _atomic_write_text(json_path, json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

        md_lines = [
            f"# Benchmark: Deterministic Engine vs. Gemini 4 Neon (`{ai_model}`)",
            "",
            f"- **Run UTC:** {summary['generated_at_utc']}",
            f"- **Cases:** {summary['cases_total']} (AI succeeded: {summary['ai_succeeded']}/{summary['cases_total']})",
            "",
            "## Aggregate Scorecard",
            "",
            "| Dimension | Deterministic | Gemini 4 Neon | Delta |",
            "|---|---:|---:|---:|",
        ]
        da = summary["deterministic_avg"]
        ga = summary["gemini_neon_avg"]
        for key, lbl in (
            ("overall", "Overall Quality (0-100)"),
            ("rewrite_quality", "Rewrite Quality (0-100)"),
            ("diagnosis_depth", "Diagnosis Depth (0-100)"),
            ("drill_personalization", "Drill Personalization (0-100)"),
            ("memory_adaptation", "Longitudinal Memory Adaptation (0-100)"),
            ("latency_sec", "Mean Latency (sec)"),
        ):
            dv = da[key]
            gv = ga[key]
            diff = round(gv - dv, 2)
            sign = "+" if diff > 0 else ""
            md_lines.append(f"| {lbl} | {dv} | {gv} | {sign}{diff} |")

        md_lines.extend(["", "## Per-Case Comparison", ""])
        for c in case_results:
            ds = c["deterministic"]["scores"]
            gs = c["gemini_neon"]["scores"]
            md_lines.append(f"### {c['label']}")
            md_lines.append(
                f"- **Deterministic:** overall `{ds['overall']}` "
                f"(rewrite `{ds['rewrite_quality']}`, diagnosis `{ds['diagnosis_depth']}`, drill `{ds['drill_personalization']}`, "
                f"latency `{c['deterministic']['latency_sec']:.4f}s`)"
            )
            md_lines.append(
                f"- **Gemini 4 Neon:** overall `{gs['overall']}` "
                f"(rewrite `{gs['rewrite_quality']}`, diagnosis `{gs['diagnosis_depth']}`, drill `{gs['drill_personalization']}`, "
                f"memory `{gs['memory_adaptation']}`, latency `{c['gemini_neon']['latency_sec']:.2f}s`)"
            )
            det_rw = (c["deterministic"]["output"].get("rewrites") or [{}])[0].get("after", "(none)")
            ai_out = c["gemini_neon"]["output"] or {}
            ai_rw = (ai_out.get("rewrites") or [{}])[0].get("after", "(none)")
            ai_drill = (ai_out.get("tailored_next_drill") or {}).get("title", "(none)")
            md_lines.append(f"- **Deterministic Rewrite:** `{det_rw}`")
            md_lines.append(f"- **Gemini 4 Neon Rewrite:** `{ai_rw}`")
            md_lines.append(f"- **Gemini 4 Neon Next Drill:** `{ai_drill}`")
            md_lines.append("")

        md_path = config.reports_dir / "benchmark_latest.md"
        _atomic_write_text(md_path, "\n".join(md_lines) + "\n")
        summary["report_json"] = str(json_path)
        summary["report_md"] = str(md_path)

    return summary
