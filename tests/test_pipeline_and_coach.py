"""Tests for end-to-end batch pipeline, fail-closed voiceprint gate, reels, and ephemeral cleanup."""

from pathlib import Path

import numpy as np
import pytest

from speech_improver.audio_io import format_chunk_filename, save_audio_atomic
from speech_improver.coach import (
    export_multimodal_bundle,
    generate_daily_report,
    generate_html_dashboard,
)
from speech_improver.config import AppConfig
from speech_improver.pipeline import run_batch_pipeline
from speech_improver.speaker import VoiceprintProfile
from speech_improver.storage import SpeechStore
from speech_improver.sync import sync_from_folder
from speech_improver.transcriber import TranscriptResult, WordToken
from speech_improver.vad import SpeechSegment


class _FakeVAD:
    def segment_audio(self, audio: np.ndarray) -> list[SpeechSegment]:
        if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-4:
            return []
        return [SpeechSegment(0, audio.size, audio.copy(), 16000)]


class _FakeEmbedder:
    def embed(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        # Tone frequency / sign distinguishes user vs other speaker
        return (
            np.array([1.0, 0.0, 0.0], dtype=np.float32)
            if float(np.mean(audio)) >= 0.0
            else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        )


class _FakeTranscriber:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        self.calls += 1
        return TranscriptResult(
            text="Um, so like, I basically think maybe this works cleanly.",
            language="en",
            words=[
                WordToken("Um,", 0.0, 0.2),
                WordToken("so", 0.3, 0.5),
                WordToken("like,", 0.6, 0.8),
                WordToken("I", 0.9, 1.0),
                WordToken("basically", 1.1, 1.5),
                WordToken("think", 1.6, 1.8),
                WordToken("maybe", 1.9, 2.2),
                WordToken("this", 2.3, 2.5),
                WordToken("works", 2.6, 2.8),
                WordToken("cleanly.", 2.9, 3.2),
            ],
        )


def _make_config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    return cfg


def test_pipeline_fails_closed_without_voiceprint(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    with pytest.raises(RuntimeError, match="No enrolled voiceprint"):
        run_batch_pipeline(cfg, vad=_FakeVAD(), embedder=_FakeEmbedder(), transcriber=_FakeTranscriber())


def test_pipeline_dedup_voiceprint_reel_ephemeral_and_reports(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    sr = 16000

    # Enroll user voiceprint (+DC bias -> [1, 0, 0])
    profile = VoiceprintProfile.create_new([np.array([1.0, 0.0, 0.0], dtype=np.float32)], source="mac")
    profile.save(cfg.voiceprint_path)

    # 1. Overlapping Mac + Phone user recordings at T=1797301200000 (Mac should win!)
    t = np.linspace(0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)
    user_pcm = (0.15 + 0.20 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    phone_pcm = (0.15 + 0.12 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)

    mac_file = cfg.inbox_dir / format_chunk_filename(1797301200000, 1797301203000, "mac", ".wav", "m1")
    phone_overlap = cfg.inbox_dir / format_chunk_filename(1797301200200, 1797301203100, "phone", ".wav", "p1")
    save_audio_atomic(user_pcm, mac_file, sr)
    save_audio_atomic(phone_pcm, phone_overlap, sr)

    # 2. Non-overlapping OTHER speaker chunk on phone (-DC bias -> [0, 1, 0], should be rejected!)
    other_pcm = (-0.15 + 0.20 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
    other_file = cfg.inbox_dir / format_chunk_filename(1797301250000, 1797301253000, "phone", ".wav", "p_other")
    save_audio_atomic(other_pcm, other_file, sr)

    transcriber = _FakeTranscriber()
    summary = run_batch_pipeline(
        cfg,
        vad=_FakeVAD(),
        embedder=_FakeEmbedder(),
        transcriber=transcriber,
    )

    assert summary.chunks_discovered == 3
    assert summary.chunks_processed == 1
    assert summary.chunks_dropped_overlap == 1
    assert summary.chunks_rejected_other_speaker == 1
    assert summary.utterances_created == 1
    assert transcriber.calls == 1  # Only the winning Mac user chunk was transcribed!

    # Privacy check: all 3 raw inbox audio files deleted after commit!
    assert summary.raw_audio_deleted == 3
    assert list(cfg.inbox_dir.iterdir()) == []

    # Daily multimodal audio reel created (ONLY user's verified speech!)
    assert len(summary.reels_updated) == 1
    reel_path = Path(summary.reels_updated[0])
    assert reel_path.exists() and reel_path.stat().st_size > 100

    # Verify DB contents preserve raw verbatim filler text
    store = SpeechStore(cfg.db_path)
    utts = store.get_utterances()
    assert len(utts) == 1
    assert "Um," in utts[0]["text"]
    assert utts[0]["source"] == "mac"
    assert utts[0]["filler_count"] == 3  # um, like, basically
    assert utts[0]["hedge_count"] == 1   # maybe

    # Verify reports, multimodal export bundle, and HTML dashboard
    day = utts[0]["local_date"]
    rep = generate_daily_report(cfg, target_date=day, use_ollama=False)
    assert rep.exists()
    rep_txt = rep.read_text(encoding="utf-8")
    assert "Daily Speech Coaching" in rep_txt
    assert "Um, so like" in rep_txt

    bundle = export_multimodal_bundle(cfg, target_date=day)
    assert bundle["audio_reel"] == reel_path
    assert bundle["dataset_jsonl"] is not None and bundle["dataset_jsonl"].exists()
    assert bundle["profile_json"] is not None and bundle["profile_json"].exists()
    assert bundle["prompt_md"] is not None and bundle["prompt_md"].exists()

    dash = generate_html_dashboard(cfg)
    assert dash.exists()
    assert "<svg" in dash.read_text(encoding="utf-8")


def test_sync_from_folder_ignores_tmp_and_cleans_source(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    src = tmp_path / "drivesync_phone"
    src.mkdir()

    (src / "1797301200000_1797301205000_phone_a1.m4a").write_bytes(b"fake-m4a-bytes")
    (src / ".1797301206000_1797301209000_phone_a2.m4a.tmp").write_bytes(b"in-progress")

    res = sync_from_folder(cfg, src, delete_source=True)
    assert res.pulled == 1
    assert res.skipped == 1
    assert res.deleted_remote == 1
    assert (cfg.inbox_dir / "1797301200000_1797301205000_phone_a1.m4a").exists()
    assert not (src / "1797301200000_1797301205000_phone_a1.m4a").exists()
    assert (src / ".1797301206000_1797301209000_phone_a2.m4a.tmp").exists()
