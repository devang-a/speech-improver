"""Tests for Focused Practice Mode, verbatim annotations, missing habits, and Studio API."""

from __future__ import annotations

import json
import os
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from speech_improver.cli import main as cli_main
from speech_improver.config import AppConfig
from speech_improver.practice import (
    analyze_practice_audio,
    annotate_transcript,
    build_studio_snapshot,
    compute_missing_habits,
    export_practice_gemini_prompt,
    generate_practice_coaching,
    get_live_daemon_status,
    propose_practice_drills,
)
from speech_improver.recorder import cleanup_stale_practice_pause, is_paused
from speech_improver.storage import SpeechStore, UtteranceRecord, local_date_from_epoch_ms
from speech_improver.transcriber import TranscriptResult, WordToken


def _write_test_wav(path: Path, seconds: float = 3.0, sr: int = 16000, amp: float = 0.2) -> None:
    t = np.linspace(0.0, seconds, int(seconds * sr), endpoint=False, dtype=np.float32)
    wave_data = (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    pcm16 = (np.clip(wave_data, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


class _FakeTranscriber:
    def __init__(self, text: str, words: list[WordToken]) -> None:
        self._text = text
        self._words = words

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        return TranscriptResult(text=self._text, language="en", words=self._words)


def test_annotate_transcript_preserves_verbatim_and_tags_fillers_hedges_pauses():
    text = (
        "So basically I like pizza, and um we kind of built this engine "
        "which is like really fast. The the key point works."
    )
    words = [
        WordToken("So", 0.0, 0.2),
        WordToken("basically", 0.25, 0.6),
        WordToken("I", 0.65, 0.75),
        WordToken("like", 0.8, 1.0),
        WordToken("pizza,", 1.05, 1.4),
        WordToken("and", 2.1, 2.3),  # 0.70s clean deliberate pause after "pizza,"
        WordToken("um", 2.35, 2.55),
        WordToken("we", 3.1, 3.25),  # 0.55s hesitation-adjacent pause after "um"
        WordToken("kind", 3.3, 3.5),
        WordToken("of", 3.55, 3.7),
        WordToken("built", 3.75, 4.0),
        WordToken("this", 4.05, 4.2),
        WordToken("engine", 4.25, 4.6),
        WordToken("which", 4.65, 4.9),
        WordToken("is", 4.95, 5.1),
        WordToken("like", 5.15, 5.35),
        WordToken("really", 5.4, 5.7),
        WordToken("fast.", 5.75, 6.1),
        WordToken("The", 6.8, 6.95),  # 0.70s clean deliberate pause after "fast."
        WordToken("the", 7.0, 7.15),
        WordToken("key", 7.2, 7.4),
        WordToken("point", 7.45, 7.7),
        WordToken("works.", 7.75, 8.1),
    ]
    res = annotate_transcript(text, words)
    spans = res["spans"]

    # Exact verbatim reconstruction (excluding injected pause badges)
    reconstructed = "".join(sp["text"] for sp in spans if sp["kind"] != "pause")
    assert reconstructed == text

    fillers = [sp["text"].lower() for sp in spans if sp["kind"] == "filler"]
    hedges = [sp["text"].lower() for sp in spans if sp["kind"] == "hedge"]
    stutters = [sp["text"].lower() for sp in spans if sp["kind"] == "stutter"]
    pauses = [sp for sp in spans if sp["kind"] == "pause"]

    # Literal "I like pizza" must NOT be tagged, while "is like really" MUST be tagged
    assert fillers == ["basically", "um", "like"]
    assert hedges == ["kind of"]
    assert stutters == ["the"]
    assert len(pauses) == 3
    assert res["deliberate_pause_count"] == 2  # excludes pause immediately after "um"


def test_practice_analyze_ephemeral_deletion_and_sqlite_persistence(tmp_path: Path):
    cfg = AppConfig(root_dir=tmp_path, retention_hours=0.0)
    cfg.ensure_dirs()
    wav_path = cfg.state_dir / ".practice_test.wav"
    _write_test_wav(wav_path, seconds=4.0)

    text = "So basically the architecture runs locally and um kind of filters other voices cleanly."
    words = [
        WordToken("So", 0.0, 0.2),
        WordToken("basically", 0.25, 0.7),
        WordToken("the", 0.75, 0.9),
        WordToken("architecture", 0.95, 1.5),
        WordToken("runs", 1.55, 1.8),
        WordToken("locally", 1.85, 2.2),
        WordToken("and", 2.85, 3.0),
        WordToken("um", 3.05, 3.2),
        WordToken("kind", 3.25, 3.45),
        WordToken("of", 3.48, 3.6),
        WordToken("filters", 3.65, 3.95),
        WordToken("other", 4.0, 4.2),
        WordToken("voices", 4.25, 4.55),
        WordToken("cleanly.", 4.6, 4.95),
    ]
    fake_asr = _FakeTranscriber(text, words)

    sess = analyze_practice_audio(
        cfg,
        wav_path,
        topic_title="Explain your local recorder architecture",
        topic_goal="Avoid basically and kind of",
        target_minutes=5.0,
        watchlist=["basically", "kind of", "like"],
        keep_audio=False,
        vad=None,
        transcriber=fake_asr,
    )

    # Hard invariant: verbatim text preserved, fillers intact
    assert sess["text"] == text
    assert sess["filler_count"] == 2
    assert sess["hedge_count"] == 1
    assert sess["watchlist_hits"] == {"basically": 1, "kind of": 1}
    assert sess["deliberate_pause_count"] == 1
    assert sess["coaching"]["rewrites"]
    # Hard invariant: ephemeral raw audio deleted AFTER SQLite commit when retention_hours=0
    assert not wav_path.exists()
    assert sess["audio_path"] is None

    # Verify stored cleanly in practice_sessions and separate from utterances
    store = SpeechStore(cfg.db_path)
    assert len(store.get_utterances()) == 0
    sessions = store.get_practice_sessions(limit=5)
    assert len(sessions) == 1
    assert sessions[0]["id"] == sess["id"]

    # Gemini prompt export works cleanly
    exported = export_practice_gemini_prompt(cfg, sess["id"])
    assert Path(exported["prompt_path"]).exists()
    assert "Explain your local recorder architecture" in exported["prompt"]


def test_practice_analyze_keep_audio_archives_file(tmp_path: Path):
    cfg = AppConfig(root_dir=tmp_path, retention_hours=0.0)
    cfg.ensure_dirs()
    wav_path = cfg.state_dir / ".practice_keep.wav"
    _write_test_wav(wav_path, seconds=2.0)

    fake_asr = _FakeTranscriber(
        "First, the design isolates audio capture. In short, it stays fast.",
        [WordToken("First,", 0.0, 0.3), WordToken("the", 0.35, 0.5)],
    )
    sess = analyze_practice_audio(
        cfg,
        wav_path,
        topic_title="Keep audio test",
        keep_audio=True,
        transcriber=fake_asr,
    )
    assert sess["audio_path"] is not None
    assert Path(sess["audio_path"]).exists()
    assert not wav_path.exists()


def test_compute_missing_habits_real_metrics():
    utts = [
        {
            "text": "So basically I built this pipeline and it works.",
            "word_count": 9,
            "pause_count": 0,
            "filler_count": 2,
            "energy_dropoff_ratio": 0.55,
        },
        {
            "text": "First, the daemon isolates the Mac mic. Second, Parakeet transcribes verbatim. In short, latency stays low and every word is captured cleanly across devices.",
            "word_count": 26,
            "pause_count": 3,
            "filler_count": 0,
            "energy_dropoff_ratio": 0.92,
        },
    ]
    items = {item["key"]: item for item in compute_missing_habits(utts)}
    assert "50%" in items["direct_openings"]["detail"]
    assert "50%" in items["firm_landings"]["detail"]
    assert "3 clear signposts" in items["structural_signposts"]["detail"]
    assert "60%" in items["silent_transitions"]["detail"]


def test_stale_practice_pause_cleanup(tmp_path: Path):
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    # Dead PID with managed_paused_flag=True should clean up BOTH files
    cfg.practice_pause_flag_path.write_text(
        json.dumps({"pid": 999999, "managed_paused_flag": True}),
        encoding="utf-8",
    )
    cfg.pause_flag_path.write_text("12345\n", encoding="utf-8")
    assert cleanup_stale_practice_pause(cfg) is False
    assert not cfg.practice_pause_flag_path.exists()
    assert not cfg.pause_flag_path.exists()

    # Live PID (current process) must remain locked
    cfg.practice_pause_flag_path.write_text(
        json.dumps({"pid": os.getpid(), "managed_paused_flag": True}),
        encoding="utf-8",
    )
    assert cleanup_stale_practice_pause(cfg) is True
    assert cfg.practice_pause_flag_path.exists()


def test_studio_snapshot_and_cli_api_dashboard(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    store = SpeechStore(cfg.db_path)

    now_ms = int(time.time() * 1000)
    today = local_date_from_epoch_ms(now_ms, cfg.timezone)
    store.record_chunk_and_utterances(
        chunk_key="test_chunk.m4a",
        filename="test_chunk.m4a",
        source="mac",
        start_ms=now_ms,
        end_ms=now_ms + 30_000,
        duration_sec=30.0,
        snr_db=18.0,
        status="kept",
        superseded_by=None,
        max_speaker_sim=0.88,
        utterances=[
            UtteranceRecord(
                chunk_key="test_chunk.m4a",
                source="mac",
                start_ms=now_ms,
                end_ms=now_ms + 30_000,
                local_date=today,
                duration_sec=30.0,
                speech_sec=26.0,
                speaker_similarity=0.88,
                language="en",
                text="So basically um we should ship this native app.",
                words_json="[]",
                word_count=9,
                wpm=145.0,
                pause_count=1,
                long_pause_count=0,
                avg_pause_sec=0.55,
                filler_count=2,
                fillers_per_min=4.0,
                filler_breakdown_json=json.dumps({"basically": 1, "um": 1}),
                hedge_count=0,
                hedges_per_min=0.0,
                hedge_breakdown_json="{}",
                repetition_count=0,
                avg_sentence_words=9.0,
                snr_db=18.0,
                energy_dropoff_ratio=0.85,
            )
        ],
    )

    drills = propose_practice_drills(store, cfg)
    assert len(drills) >= 4
    assert drills[0]["watchlist"]

    snap = build_studio_snapshot(cfg)
    assert len(snap["trend_7d"]) == 7
    assert snap["saying"]["items"]

    rc = cli_main(["--home", str(tmp_path), "api", "dashboard"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "daemon" in payload
    assert "kpis" in payload
    assert "drills" in payload
    assert "not_saying" in payload


def test_annotate_transcript_preserves_pause_inside_multiword_span_and_040_threshold():
    text = "We kind of finished quickly today."
    words = [
        WordToken("We", 0.0, 0.2),
        WordToken("kind", 0.25, 0.45),
        WordToken("of", 1.05, 1.25),      # 0.60s pause strictly inside multi-word hedge "kind of"
        WordToken("finished", 1.67, 2.0),  # 0.42s pause (tests 0.40s threshold parity with metrics.py)
        WordToken("quickly", 2.05, 2.3),
        WordToken("today.", 2.35, 2.7),
    ]
    res = annotate_transcript(text, words)
    spans = res["spans"]
    reconstructed = "".join(sp["text"] for sp in spans if sp["kind"] != "pause")
    assert reconstructed == text
    pauses = [sp for sp in spans if sp["kind"] == "pause"]
    assert len(pauses) == 2
    assert res["deliberate_pause_count"] == 2
    assert [round(sp["duration_sec"], 2) for sp in pauses] == [0.6, 0.42]


def test_external_audio_not_deleted_and_db_failure_preserves_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = AppConfig(root_dir=tmp_path / "proj", retention_hours=0.0)
    cfg.ensure_dirs()
    external_wav = tmp_path / "external_talk.wav"
    _write_test_wav(external_wav, seconds=2.0)

    fake_asr = _FakeTranscriber(
        "Basically this stays on disk.",
        [WordToken("Basically", 0.0, 0.4), WordToken("this", 0.45, 0.6)],
    )
    sess = analyze_practice_audio(
        cfg,
        external_wav,
        topic_title="External file protection",
        keep_audio=False,
        transcriber=fake_asr,
    )
    assert sess["text"] == "Basically this stays on disk."
    # External user file outside data/ must NOT be deleted without explicit delete_source=True
    assert external_wav.exists()

    # Internal temp file MUST be preserved if SQLite commit raises
    internal_wav = cfg.state_dir / ".practice_fail.wav"
    _write_test_wav(internal_wav, seconds=2.0)

    def _boom(self, rec):
        raise RuntimeError("simulated sqlite failure")

    monkeypatch.setattr(SpeechStore, "record_practice_session", _boom)
    with pytest.raises(RuntimeError, match="simulated sqlite failure"):
        analyze_practice_audio(
            cfg,
            internal_wav,
            topic_title="Fail-safe test",
            keep_audio=False,
            transcriber=fake_asr,
        )
    assert internal_wav.exists()


def test_recorder_is_paused_recovers_stale_practice_pause(tmp_path: Path):
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    cfg.practice_pause_flag_path.write_text(
        json.dumps({"pid": 999999, "managed_paused_flag": True}),
        encoding="utf-8",
    )
    cfg.pause_flag_path.write_text("12345\n", encoding="utf-8")
    assert is_paused(cfg) is False
    assert not cfg.practice_pause_flag_path.exists()
    assert not cfg.pause_flag_path.exists()


def test_coaching_rewrites_deduplicate_and_fall_through(tmp_path: Path):
    cfg = AppConfig(root_dir=tmp_path)
    text = (
        "So like really fast systems matter when everything is like really busy here. "
        "Basically we shipped the native app cleanly today. "
        "Basically we shipped the native app cleanly today."
    )
    metrics = {
        "wpm": 148.0,
        "fillers_per_min": 4.0,
        "hedges_per_min": 0.0,
        "energy_dropoff_ratio": 0.85,
        "avg_sentence_words": 10.0,
        "word_count": 28,
        "filler_breakdown": {"basically": 2, "like": 2},
        "hedge_breakdown": {},
    }
    coaching = generate_practice_coaching(
        text=text,
        metrics=metrics,
        deliberate_pause_count=2,
        watchlist=["basically"],
        watchlist_hits={"basically": 2},
        topic_title="Dedup rewrite test",
        config=cfg,
    )
    befores = [rw["before"] for rw in coaching["rewrites"]]
    assert len(befores) == len(set(befores))
    assert any("We shipped the native app cleanly today." in rw["after"] for rw in coaching["rewrites"])


def test_stale_daemon_status_paused_user_overridden_on_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import subprocess
    import speech_improver.practice as practice_mod

    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    logs_dir = cfg.data_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "recorder.err.log").write_text(
        "[2026-12-15T03:40:00Z] Listening on built-in mic 'MacBook Air Microphone'\n"
        "[2026-12-15T03:41:00Z] Paused flag detected; releasing built-in Mac mic.\n",
        encoding="utf-8",
    )
    cfg.daemon_status_path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "state": "paused_user",
                "mic_name": "MacBook Air Microphone",
                "updated_at_ms": int(time.time() * 1000),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        practice_mod.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout=f"{os.getpid()}\n", stderr=""),
    )
    # Pause flag does NOT exist, so neither stale daemon_status.json nor old log line may report paused_user
    status = get_live_daemon_status(cfg)
    assert status["running"] is True
    assert status["user_paused"] is False
    assert status["state"] == "listening"

