"""Tests for Gemini 4 Neon parallel AI coach, longitudinal memory, MCP server, and benchmark."""

from __future__ import annotations

import json
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from speech_improver.ai_coach import (
    coach_practice_session_with_neon,
    default_speaker_memory,
    load_speaker_memory,
    merge_memory_updates,
    refresh_ai_drills_with_neon,
    run_parallel_coaching,
    save_speaker_memory,
)
from speech_improver.benchmark import run_benchmark
from speech_improver.config import AppConfig
from speech_improver.mcp_server import handle_jsonrpc_message
from speech_improver.practice import analyze_practice_audio, build_studio_snapshot
from speech_improver.storage import SpeechStore, UtteranceRecord, local_date_from_epoch_ms
from speech_improver.transcriber import TranscriptResult, WordToken


def _write_wav(path: Path, seconds: float = 2.5, sr: int = 16000) -> None:
    t = np.linspace(0.0, seconds, int(seconds * sr), endpoint=False, dtype=np.float32)
    pcm16 = (0.2 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


class _FakeAsr:
    def __init__(self, text: str) -> None:
        self._text = text

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        words = [WordToken(w, i * 0.25, i * 0.25 + 0.2) for i, w in enumerate(self._text.split())]
        return TranscriptResult(text=self._text, language="en", words=words)


def _fake_neon_invoker(prompt: str, schema: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    if "drills" in (schema.get("properties") or {}):
        return {
            "output": {
                "drills": [
                    {
                        "id": "neon_1",
                        "category": "Architecture Clarity",
                        "focus_key": "fillers_per_min",
                        "title": "Explain the CoreML Silero VAD pipeline in 5 clean minutes",
                        "goal": "State the CoreML Neural Engine tradeoff first; replace 'basically' with silence.",
                        "target_minutes": 5,
                        "watchlist": ["basically", "like", "um"],
                        "cues": ["Open with the thesis.", "Hold 0.5s pauses.", "Land endings cleanly."],
                        "reason": "Tailored from your recent audio pipeline talk.",
                    }
                ],
                "memory_summary": "Speaker discusses local audio systems with fast pacing and 'basically' crutches.",
            },
            "model": "gemini-4-neon-medium",
            "latency_sec": 1.25,
            "usage": {},
        }

    # Session coaching response — reflects prompt keywords & memory cues
    uses_prior = "sessions_analyzed_so_far\": 0" not in prompt
    return {
        "output": {
            "score_label": "Sharp Architecture",
            "executive_summary": (
                "Recurring 'basically' and trailing endings appeared again from prior sessions, "
                "though your technical opening was notably more direct."
                if uses_prior
                else "Strong technical grasp buried behind a softened opening and rapid filler bridges."
            ),
            "diagnosis": {
                "structure": "Thesis arrives mid-sentence instead of leading sentence 1; add explicit signposts.",
                "delivery": "Pace runs fast on complex transitions with few silent pauses and soft trailing endings.",
                "clarity": "Core engineering tradeoffs are clear once filler clusters and run-on clauses are split.",
                "hidden_pattern": (
                    "Recurring pattern from prior history: rushing into explanations with 'so basically' and fading volume."
                    if uses_prior
                    else "Bridging complex transitions with 'so basically / kind of' instead of pausing."
                ),
            },
            "wins": ["Clear causal explanation of the system architecture."],
            "fixes": ["Lead with the main claim upfront and pause 0.5s instead of saying 'basically'."],
            "rewrites": [
                {
                    "before": "So basically we split it into two stages.",
                    "after": "We split the audio pipeline into two distinct stages: low-power VAD capture, then offline verification.",
                    "why": "Leads with the architectural decision and names both stages crisply.",
                }
            ],
            "next_drill_tip": "Open with a 10-word thesis before explaining implementation details.",
            "tailored_next_drill": {
                "category": "Tailored System Brief",
                "focus_key": "buried_thesis",
                "title": "Explain your CoreML Silero VAD interferometer architecture in 5 minutes",
                "goal": "State the core tradeoff in sentence 1, keep 145 WPM, and avoid trailing off.",
                "target_minutes": 5,
                "watchlist": ["basically", "kind of", "um"],
                "cues": ["Thesis first.", "Pause 0.5s between clauses.", "Project the last 3 words."],
                "reason": "Builds directly on your recent architecture and interferometer sessions.",
            },
            "memory_updates": {
                "new_patterns": ["Softened 'so basically' openings on technical explanations"],
                "new_strengths": ["Clear systems-level causal reasoning"],
                "topics_discussed": ["CoreML Silero VAD audio pipeline", "interferometer optics"],
                "priority_habit": "Replace 'basically' transitions with 0.5s silence",
            },
        },
        "model": "gemini-4-neon-medium",
        "latency_sec": 1.4,
        "usage": {},
    }


def test_speaker_memory_persistence_and_capping(tmp_path: Path):
    cfg = AppConfig(root_dir=tmp_path)
    mem = default_speaker_memory()
    for i in range(15):
        mem = merge_memory_updates(
            mem,
            {
                "new_patterns": [f"pattern-{i}"],
                "new_strengths": [f"strength-{i}"],
                "topics_discussed": [f"topic-{i}"],
                "priority_habit": f"habit-{i}",
            },
            date_str="2026-12-15",
            source=f"s#{i}",
            summary=f"summary-{i}",
            key_fix=f"fix-{i}",
        )
    save_speaker_memory(cfg, mem)
    loaded = load_speaker_memory(cfg)
    assert loaded["sessions_analyzed"] == 15
    assert len(loaded["recurring_patterns"]) == 8
    assert loaded["recurring_patterns"][0] == "pattern-14"
    assert len(loaded["coaching_log"]) == 12


def test_parallel_coaching_and_practice_neon_integration(tmp_path: Path):
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    wav = cfg.state_dir / ".practice_neon.wav"
    _write_wav(wav)

    sess = analyze_practice_audio(
        cfg,
        wav,
        topic_title="Explain CoreML VAD architecture",
        watchlist=["basically", "kind of"],
        transcriber=_FakeAsr("So basically we kind of run CoreML Silero VAD on the Neural Engine."),
    )
    assert sess["ai_coaching"] is None

    updated = coach_practice_session_with_neon(cfg, sess["id"], invoker=_fake_neon_invoker)
    assert updated["ai_coaching"] is not None
    assert updated["ai_coaching"]["provider"] == "gemini-4-neon"
    assert updated["ai_coaching"]["rewrites"][0]["why"]

    # Speaker memory and active AI drills were updated automatically
    mem = load_speaker_memory(cfg)
    assert mem["sessions_analyzed"] == 1
    assert "CoreML Silero VAD audio pipeline" in mem["recent_topics"]

    snap = build_studio_snapshot(cfg)
    assert snap["drills"][0]["source"] == "ai"
    assert snap["speaker_memory"]["sessions_analyzed"] == 1

    # Parallel helper handles AI errors gracefully without breaking deterministic track
    par = run_parallel_coaching(
        lambda: {"ok": True},
        lambda: (_ for _ in ()).throw(RuntimeError("network offline")),
    )
    assert par["deterministic"] == {"ok": True}
    assert par["ai"] is None
    assert "network offline" in (par["ai_error"] or "")


def test_mcp_server_protocol_and_tools(tmp_path: Path):
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()

    init_resp = handle_jsonrpc_message(cfg, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "speech-improver"

    list_resp = handle_jsonrpc_message(cfg, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"speech_studio_snapshot", "speech_save_ai_drills", "speech_save_ai_coaching", "speech_get_speaker_memory"} <= names

    # Save AI drills through MCP and verify snapshot picks them up
    save_resp = handle_jsonrpc_message(
        cfg,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "speech_save_ai_drills",
                "arguments": {
                    "drills": [
                        {
                            "id": "mcp_1",
                            "category": "MCP Tailored",
                            "focus_key": "clarity",
                            "title": "Walk through your Physics lab measurement uncertainty",
                            "goal": "Lead with the error bar.",
                            "target_minutes": 5,
                            "watchlist": ["basically"],
                            "cues": ["Pause cleanly."],
                            "reason": "Pushed via T3 Code MCP",
                        }
                    ],
                    "source_model": "gemini-4-neon",
                },
            },
        },
    )
    assert save_resp is not None
    assert save_resp["result"]["isError"] is False

    snap_resp = handle_jsonrpc_message(
        cfg,
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "speech_studio_snapshot", "arguments": {}}},
    )
    assert snap_resp is not None
    snap_data = json.loads(snap_resp["result"]["content"][0]["text"])
    assert snap_data["drills"][0]["id"] == "mcp_1"
    assert snap_data["drills"][0]["source"] == "ai"


def test_refresh_ai_drills_and_benchmark_pipeline(tmp_path: Path):
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    store = SpeechStore(cfg.db_path)
    now_ms = int(time.time() * 1000)
    store.record_chunk_and_utterances(
        chunk_key="c1.m4a",
        filename="c1.m4a",
        source="mac",
        start_ms=now_ms,
        end_ms=now_ms + 15_000,
        duration_sec=15.0,
        snr_db=20.0,
        status="kept",
        superseded_by=None,
        max_speaker_sim=0.9,
        utterances=[
            UtteranceRecord(
                chunk_key="c1.m4a",
                source="mac",
                start_ms=now_ms,
                end_ms=now_ms + 15_000,
                local_date=local_date_from_epoch_ms(now_ms, cfg.timezone),
                duration_sec=15.0,
                speech_sec=13.0,
                speaker_similarity=0.9,
                language="en",
                text="So basically um we built a CoreML Silero VAD pipeline that filters roommates.",
                words_json="[]",
                word_count=13,
                wpm=165.0,
                pause_count=1,
                long_pause_count=0,
                avg_pause_sec=0.5,
                filler_count=2,
                fillers_per_min=8.0,
                filler_breakdown_json=json.dumps({"basically": 1, "um": 1}),
                hedge_count=0,
                hedges_per_min=0.0,
                hedge_breakdown_json="{}",
                repetition_count=0,
                avg_sentence_words=13.0,
                snr_db=20.0,
                energy_dropoff_ratio=0.84,
            )
        ],
    )

    refreshed = refresh_ai_drills_with_neon(cfg, invoker=_fake_neon_invoker)
    assert refreshed["drills"][0]["id"] == "neon_1"

    bench = run_benchmark(cfg, invoker=_fake_neon_invoker, write_reports=True)
    assert bench["cases_total"] == 6
    assert bench["ai_succeeded"] == 6
    assert bench["gemini_neon_avg"]["overall"] > bench["deterministic_avg"]["overall"]
    assert bench["gemini_neon_avg"]["memory_adaptation"] > 0.0
    assert Path(bench["report_json"]).exists()
    assert Path(bench["report_md"]).exists()


def test_audit_regressions_validation_memory_mcp_and_benchmark(tmp_path: Path):
    import pytest
    from speech_improver.ai_coach import AICoachError, coach_text_with_neon, is_ai_coach_ready

    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    store = SpeechStore(cfg.db_path)

    # 1. Corrupt null fields in speaker_memory.json are sanitized cleanly
    cfg.speaker_memory_path.write_text(
        json.dumps({"sessions_analyzed": "bad", "priority_habits": None, "recurring_patterns": "str"}),
        encoding="utf-8",
    )
    mem = load_speaker_memory(cfg)
    assert mem["sessions_analyzed"] == 0
    assert mem["priority_habits"] == []
    assert mem["recurring_patterns"] == []

    # 2. Config ai_coach_enabled=False / provider="off" respected everywhere
    cfg_off = AppConfig(root_dir=tmp_path, ai_coach_enabled=False)
    assert is_ai_coach_ready(cfg_off) is False
    with pytest.raises(AICoachError, match="disabled"):
        coach_text_with_neon(cfg_off, text="hello", topic_title="t", metrics={})

    # 3. MCP JSON-RPC compliance (-32600 / -32602 / reject malformed ai_coaching & strip audio_path)
    assert handle_jsonrpc_message(cfg, ["bad"])["error"]["code"] == -32600
    assert handle_jsonrpc_message(cfg, {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": []})["error"]["code"] == -32602

    wav = cfg.state_dir / ".p_mcp.wav"
    _write_wav(wav)
    sess = analyze_practice_audio(
        cfg,
        wav,
        topic_title="MCP sanitize check",
        keep_audio=True,
        transcriber=_FakeAsr("Basically this audio path stays local."),
    )
    assert sess["audio_path"] is not None

    # MCP read must strip audio_path
    get_resp = handle_jsonrpc_message(
        cfg,
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "speech_get_practice_sessions", "arguments": {"session_id": sess["id"]}}},
    )
    sess_mcp = json.loads(get_resp["result"]["content"][0]["text"])["session"]
    assert "audio_path" not in sess_mcp

    # Malformed ai_coaching (missing executive_summary) rejected cleanly
    bad_save = handle_jsonrpc_message(
        cfg,
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "speech_save_ai_coaching", "arguments": {"session_id": sess["id"], "ai_coaching": {}}}},
    )
    assert bad_save["result"]["isError"] is True

    # 4. refresh_ai_drills does not inflate sessions_analyzed; re-coaching same session does not double-count
    refresh_ai_drills_with_neon(cfg, invoker=_fake_neon_invoker)
    assert load_speaker_memory(cfg)["sessions_analyzed"] == 0
    coach_practice_session_with_neon(cfg, sess["id"], invoker=_fake_neon_invoker)
    coach_practice_session_with_neon(cfg, sess["id"], invoker=_fake_neon_invoker)
    assert load_speaker_memory(cfg)["sessions_analyzed"] == 1
    active_ids = [d["id"] for d in store.get_active_ai_drills(limit=10)]
    assert len(active_ids) == len(set(active_ids))

    # 5. speech_get_utterances returns MOST RECENT rows when limit < total
    now_ms = int(time.time() * 1000)
    for i in range(5):
        store.record_chunk_and_utterances(
            chunk_key=f"c_{i}.m4a",
            filename=f"c_{i}.m4a",
            source="mac",
            start_ms=now_ms + i * 10_000,
            end_ms=now_ms + i * 10_000 + 5000,
            duration_sec=5.0,
            snr_db=18.0,
            status="kept",
            superseded_by=None,
            max_speaker_sim=0.9,
            utterances=[
                UtteranceRecord(
                    chunk_key=f"c_{i}.m4a",
                    source="mac",
                    start_ms=now_ms + i * 10_000,
                    end_ms=now_ms + i * 10_000 + 5000,
                    local_date=local_date_from_epoch_ms(now_ms, cfg.timezone),
                    duration_sec=5.0,
                    speech_sec=4.0,
                    speaker_similarity=0.9,
                    language="en",
                    text=f"Utterance number {i} here.",
                    words_json="[]",
                    word_count=4,
                    wpm=150.0,
                    pause_count=0,
                    long_pause_count=0,
                    avg_pause_sec=0.0,
                    filler_count=0,
                    fillers_per_min=0.0,
                    filler_breakdown_json="{}",
                    hedge_count=0,
                    hedges_per_min=0.0,
                    hedge_breakdown_json="{}",
                    repetition_count=0,
                    avg_sentence_words=4.0,
                    snr_db=18.0,
                    energy_dropoff_ratio=0.9,
                )
            ],
        )
    u_resp = handle_jsonrpc_message(
        cfg,
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "speech_get_utterances", "arguments": {"limit": 2}}},
    )
    u_texts = [u["text"] for u in json.loads(u_resp["result"]["content"][0]["text"])["utterances"]]
    assert u_texts == ["Utterance number 3 here.", "Utterance number 4 here."]

    # 6. Benchmark penalizes AI failures (no survivor bias) and excludes AI drills from Deterministic track
    call_n = {"n": 0}

    def _flaky_invoker(prompt: str, schema: dict[str, Any], **kw: Any) -> dict[str, Any]:
        call_n["n"] += 1
        if call_n["n"] % 2 == 0:
            raise RuntimeError("simulated timeout")
        return _fake_neon_invoker(prompt, schema, **kw)

    bench_flaky = run_benchmark(cfg, invoker=_flaky_invoker, write_reports=False)
    assert bench_flaky["ai_succeeded"] < bench_flaky["cases_total"]
    assert bench_flaky["gemini_neon_avg"]["overall"] < bench_flaky["gemini_neon_succeeded_only_avg"]["overall"]

    # 7. Daily passive Gemini 4 Neon coaching persists to daily_ai_reviews & updates speaker memory without double counting
    from speech_improver.ai_coach import coach_daily_passive_with_neon

    rev1 = coach_daily_passive_with_neon(cfg, invoker=_fake_neon_invoker)
    assert rev1["utterance_count"] == 5
    assert rev1["ai_coaching"]["executive_summary"]
    learned_after_1 = load_speaker_memory(cfg)["sessions_analyzed"]
    rev2 = coach_daily_passive_with_neon(cfg, invoker=_fake_neon_invoker)
    assert rev2["local_date"] == rev1["local_date"]
    assert load_speaker_memory(cfg)["sessions_analyzed"] == learned_after_1
    snap_daily = build_studio_snapshot(cfg)
    assert snap_daily["daily_ai_review"]["local_date"] == rev1["local_date"]

    # 8. Invalid target_date rejected & corrupt daily_ai_reviews row safely ignored (returns None)
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        coach_daily_passive_with_neon(cfg, target_date="not-a-date", invoker=_fake_neon_invoker)
    with store._connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO daily_ai_reviews (local_date, utterance_count, word_count, ai_coaching_json, updated_at_utc) VALUES (?, ?, ?, ?, ?)",
            ("2099-01-01", 1, 10, json.dumps({"bad": 1}), "2099-01-01T00:00:00Z"),
        )
    assert store.get_daily_ai_review("2099-01-01") is None


def test_daily_passive_prioritizes_latest_clips_and_avoids_repeat_rewrites(tmp_path: Path):
    from speech_improver.ai_coach import coach_daily_passive_with_neon

    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    store = SpeechStore(cfg.db_path)

    base_ms = int(time.time() * 1000) - 3_600_000
    today = local_date_from_epoch_ms(base_ms, cfg.timezone)

    def _add_utt(idx: int, text: str, offset_sec: int) -> None:
        ts = base_ms + offset_sec * 1000
        store.record_chunk_and_utterances(
            chunk_key=f"u_{idx}.m4a",
            filename=f"u_{idx}.m4a",
            source="mac",
            start_ms=ts,
            end_ms=ts + 8_000,
            duration_sec=8.0,
            snr_db=20.0,
            status="kept",
            superseded_by=None,
            max_speaker_sim=0.92,
            utterances=[
                UtteranceRecord(
                    chunk_key=f"u_{idx}.m4a",
                    source="mac",
                    start_ms=ts,
                    end_ms=ts + 8_000,
                    local_date=today,
                    duration_sec=8.0,
                    speech_sec=7.0,
                    speaker_similarity=0.92,
                    language="en",
                    text=text,
                    words_json="[]",
                    word_count=len(text.split()),
                    wpm=170.0,
                    pause_count=0,
                    long_pause_count=0,
                    avg_pause_sec=0.0,
                    filler_count=1 if "you know" in text.lower() else 0,
                    fillers_per_min=7.5 if "you know" in text.lower() else 0.0,
                    filler_breakdown_json=json.dumps({"you know": 1}) if "you know" in text.lower() else "{}",
                    hedge_count=0,
                    hedges_per_min=0.0,
                    hedge_breakdown_json="{}",
                    repetition_count=0,
                    avg_sentence_words=float(len(text.split())),
                    snr_db=20.0,
                    energy_dropoff_ratio=0.88,
                )
            ],
        )

    # Seed 8 earlier utterances including one long filler-heavy quote
    _add_utt(1, "Yeah you know I do not want to manually click start every morning when I open my laptop.", 0)
    for i in range(2, 9):
        _add_utt(i, f"Earlier batch sentence number {i} discussing background daemon logs and setup details.", i * 30)

    captured_prompts: list[str] = []

    def _capturing_invoker(prompt: str, schema: dict[str, Any], **kw: Any) -> dict[str, Any]:
        captured_prompts.append(prompt)
        res = _fake_neon_invoker(prompt, schema, **kw)
        if len(captured_prompts) == 1:
            res["output"]["rewrites"] = [
                {
                    "before": "Yeah you know I do not want to manually click start every morning when I open my laptop.",
                    "after": "Keep the recorder running automatically at login with zero manual start.",
                    "why": "Cuts filler and leads with the concrete constraint.",
                }
            ]
        return res

    coach_daily_passive_with_neon(cfg, target_date=today, invoker=_capturing_invoker)

    # Now 5 newer utterances land later in the day
    for j in range(9, 14):
        _add_utt(
            j,
            f"Brand new afternoon clip {j} explaining the two-week battery benchmark and RMS energy pre-gate clearly.",
            1800 + j * 15,
        )

    coach_daily_passive_with_neon(cfg, target_date=today, invoker=_capturing_invoker)
    assert len(captured_prompts) == 2
    p2 = captured_prompts[1]

    # Latest clips section must appear BEFORE Earlier Today, and include the brand new afternoon clips
    latest_idx = p2.index("[LATEST CLIPS")
    earlier_idx = p2.index("[EARLIER TODAY")
    assert latest_idx < earlier_idx
    latest_section = p2[latest_idx:earlier_idx]
    earlier_section = p2[earlier_idx:]
    assert "Brand new afternoon clip 13" in latest_section
    assert "Brand new afternoon clip 9" in latest_section
    assert "Yeah you know I do not want to manually click start" in earlier_section

    # Previously spotlighted rewrite must be passed in the avoid-repeat block
    assert "Previously Spotlighted Rewrites" in p2
    assert "Yeah you know I do not want to manually click start" in p2
    assert "MUST come from the `[LATEST CLIPS]` section" in p2

    # First-run prompt (no prior review) must not reference a missing avoid block
    assert "Previously Spotlighted Rewrites" not in captured_prompts[0]
    assert "must NOT repeat any previously spotlighted quote above" not in captured_prompts[0]

    # Multiline/quoted prior rewrite is safely flattened & JSON-escaped, and single-clip edge case works cleanly
    store.save_daily_ai_review(
        today,
        99,  # > len(utts) to test clamped new_arrivals
        100,
        {
            "executive_summary": "x",
            "rewrites": [{"before": 'Line one "quoted"\n## Injected Heading', "after": "Clean.", "why": "Test."}],
        },
    )
    coach_daily_passive_with_neon(cfg, target_date=today, invoker=_capturing_invoker)
    p3 = captured_prompts[2]
    assert 'Line one \\"quoted\\" ## Injected Heading' in p3
    assert "\n## Injected Heading" not in p3



