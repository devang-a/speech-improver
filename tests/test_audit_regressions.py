"""Targeted regression tests covering every issue caught during adversarial code audit."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from speech_improver.audio_io import estimate_snr_db, format_chunk_filename, save_audio_atomic
from speech_improver.coach import _aggregate_utterances, generate_daily_report
from speech_improver.config import AppConfig
from speech_improver.metrics import analyze_utterance
from speech_improver.pipeline import run_batch_pipeline
from speech_improver.speaker import VoiceprintProfile
from speech_improver.storage import SpeechStore, UtteranceRecord
from speech_improver.sync import sync_from_adb
from speech_improver.transcriber import TranscriptResult, WordToken
from speech_improver.vad import SpeechSegment


class _FakeVAD:
    def segment_audio(self, audio: np.ndarray) -> list[SpeechSegment]:
        if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-4:
            return []
        return [SpeechSegment(0, audio.size, audio.copy(), 16000)]


class _UserEmbedder:
    def embed(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


class _SimpleTranscriber:
    def __init__(self, text: str = "Um, this works cleanly.", fail_on_call: int | None = None) -> None:
        self.text = text
        self.fail_on_call = fail_on_call
        self.calls = 0

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("Simulated ASR crash")
        if not self.text:
            return TranscriptResult(text="", language="en", words=[])
        return TranscriptResult(
            text=self.text,
            language="en",
            words=[WordToken(w, i * 0.3, i * 0.3 + 0.25) for i, w in enumerate(self.text.split())],
        )


def _setup_enrolled_cfg(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    vp = VoiceprintProfile.create_new([np.array([1.0, 0.0, 0.0], dtype=np.float32)], source="mac")
    vp.save(cfg.voiceprint_path)
    return cfg


def test_cross_batch_dedup_prevents_double_counting_when_phone_syncs_later(tmp_path: Path) -> None:
    cfg = _setup_enrolled_cfg(tmp_path)
    sr = 16000
    t = np.linspace(0, 4.0, 4 * sr, endpoint=False, dtype=np.float32)
    pcm = (0.25 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)

    # Batch 1: Mac chunk processed at night
    mac_path = cfg.inbox_dir / format_chunk_filename(1797301200000, 1797301204000, "mac", ".wav", "m1")
    save_audio_atomic(pcm, mac_path, sr)
    tr = _SimpleTranscriber()
    s1 = run_batch_pipeline(cfg, vad=_FakeVAD(), embedder=_UserEmbedder(), transcriber=tr, build_reels=False)
    assert s1.chunks_processed == 1
    assert s1.utterances_created == 1

    # Batch 2: Overlapping Phone chunk synced the next morning
    phone_path = cfg.inbox_dir / format_chunk_filename(1797301200300, 1797301204100, "phone", ".wav", "p1")
    save_audio_atomic(pcm * 0.6, phone_path, sr)
    s2 = run_batch_pipeline(cfg, vad=_FakeVAD(), embedder=_UserEmbedder(), transcriber=tr, build_reels=False)
    assert s2.chunks_processed == 0
    assert s2.chunks_dropped_overlap == 1
    assert s2.utterances_created == 0
    assert tr.calls == 1  # Never transcribed twice!


def test_storage_reprocess_chunk_with_existing_utterances_does_not_violate_fk(tmp_path: Path) -> None:
    store = SpeechStore(tmp_path / "speech.db")
    utt = UtteranceRecord(
        chunk_key="c1.wav",
        source="mac",
        start_ms=1000,
        end_ms=4000,
        local_date="2026-12-15",
        duration_sec=3.0,
        speech_sec=2.8,
        speaker_similarity=0.9,
        language="en",
        text="Um, first version.",
        words_json="[]",
        word_count=3,
        wpm=120.0,
        pause_count=0,
        long_pause_count=0,
        avg_pause_sec=0.0,
        filler_count=1,
        fillers_per_min=20.0,
        filler_breakdown_json='{"um": 1}',
        hedge_count=0,
        hedges_per_min=0.0,
        hedge_breakdown_json="{}",
        repetition_count=0,
        avg_sentence_words=3.0,
        snr_db=20.0,
        energy_dropoff_ratio=0.95,
    )
    store.record_chunk_and_utterances(
        chunk_key="c1.wav",
        filename="c1.wav",
        source="mac",
        start_ms=1000,
        end_ms=4000,
        duration_sec=3.0,
        snr_db=20.0,
        status="kept",
        superseded_by=None,
        max_speaker_sim=0.9,
        utterances=[utt],
        active_intervals=[(1000, 4000)],
    )
    # Re-process same chunk_key with updated text — must NOT raise sqlite3.IntegrityError
    utt.text = "Um, updated version."
    store.record_chunk_and_utterances(
        chunk_key="c1.wav",
        filename="c1.wav",
        source="mac",
        start_ms=1000,
        end_ms=4000,
        duration_sec=3.0,
        snr_db=20.0,
        status="kept",
        superseded_by=None,
        max_speaker_sim=0.9,
        utterances=[utt],
        active_intervals=[(1000, 4000)],
    )
    rows = store.get_utterances()
    assert len(rows) == 1
    assert rows[0]["text"] == "Um, updated version."


def test_decode_failure_keeps_raw_audio_and_retries_on_next_run(tmp_path: Path) -> None:
    cfg = _setup_enrolled_cfg(tmp_path)
    bad = cfg.inbox_dir / format_chunk_filename(1797301200000, 1797301203000, "mac", ".m4a", "corrupt")
    bad.write_bytes(b"not-valid-m4a-audio")

    s1 = run_batch_pipeline(cfg, vad=_FakeVAD(), embedder=_UserEmbedder(), transcriber=_SimpleTranscriber(), build_reels=False)
    assert s1.chunks_failed == 1
    assert bad.exists()

    # Run 2 MUST NOT delete the failed raw chunk (it should retry cleanly)
    s2 = run_batch_pipeline(cfg, vad=_FakeVAD(), embedder=_UserEmbedder(), transcriber=_SimpleTranscriber(), build_reels=False)
    assert s2.chunks_failed == 1
    assert s2.raw_audio_deleted == 0
    assert bad.exists()


def test_winning_chunk_failure_preserves_overlapping_phone_backup(tmp_path: Path) -> None:
    cfg = _setup_enrolled_cfg(tmp_path)
    sr = 16000
    pcm = (0.25 * np.sin(2 * np.pi * 300 * np.linspace(0, 3.0, 3 * sr))).astype(np.float32)

    mac = cfg.inbox_dir / format_chunk_filename(1797301200000, 1797301203000, "mac", ".wav", "m1")
    phone = cfg.inbox_dir / format_chunk_filename(1797301200100, 1797301203100, "phone", ".wav", "p1")
    save_audio_atomic(pcm, mac, sr)
    save_audio_atomic(pcm * 0.5, phone, sr)

    # Transcriber crashes on Mac chunk -> BOTH Mac and Phone backup must remain in inbox!
    s = run_batch_pipeline(
        cfg,
        vad=_FakeVAD(),
        embedder=_UserEmbedder(),
        transcriber=_SimpleTranscriber(fail_on_call=1),
        build_reels=False,
    )
    assert s.chunks_failed == 1
    assert s.raw_audio_deleted == 0
    assert mac.exists() and phone.exists()


def test_partial_overlap_end_to_end_preserves_uncovered_speech(tmp_path: Path) -> None:
    cfg = _setup_enrolled_cfg(tmp_path)
    sr = 16000
    pcm_long = (0.25 * np.sin(2 * np.pi * 260 * np.linspace(0, 20.0, 20 * sr))).astype(np.float32)
    pcm_short = (0.30 * np.sin(2 * np.pi * 260 * np.linspace(0, 5.0, 5 * sr))).astype(np.float32)

    phone_long = cfg.inbox_dir / format_chunk_filename(1797301200000, 1797301220000, "phone", ".wav", "p_long")
    mac_mid = cfg.inbox_dir / format_chunk_filename(1797301207000, 1797301212000, "mac", ".wav", "m_mid")
    save_audio_atomic(pcm_long, phone_long, sr)
    save_audio_atomic(pcm_short, mac_mid, sr)

    tr = _SimpleTranscriber()
    s = run_batch_pipeline(cfg, vad=_FakeVAD(), embedder=_UserEmbedder(), transcriber=tr, build_reels=False)
    assert s.chunks_processed == 2
    # 1 from mac_mid + 2 uncovered halves from phone_long ([0..7s] and [12..20s])
    assert s.utterances_created == 3


def test_verified_user_empty_transcript_labeled_no_speech_not_other_speaker(tmp_path: Path) -> None:
    cfg = _setup_enrolled_cfg(tmp_path)
    sr = 16000
    pcm = (0.25 * np.sin(2 * np.pi * 260 * np.linspace(0, 2.0, 2 * sr))).astype(np.float32)
    mac = cfg.inbox_dir / format_chunk_filename(1797301200000, 1797301202000, "mac", ".wav", "m1")
    save_audio_atomic(pcm, mac, sr)

    s = run_batch_pipeline(
        cfg,
        vad=_FakeVAD(),
        embedder=_UserEmbedder(),
        transcriber=_SimpleTranscriber(text=""),
        build_reels=False,
    )
    assert s.chunks_rejected_no_speech == 1
    assert s.chunks_rejected_other_speaker == 0


def test_audio_only_clips_do_not_skew_wpm_or_filler_rates(tmp_path: Path) -> None:
    cfg = _setup_enrolled_cfg(tmp_path)
    sr = 16000
    pcm = (0.25 * np.sin(2 * np.pi * 260 * np.linspace(0, 4.0, 4 * sr))).astype(np.float32)

    # Chunk 1: normal transcribed utterance
    c1 = cfg.inbox_dir / format_chunk_filename(1797301200000, 1797301204000, "mac", ".wav", "c1")
    save_audio_atomic(pcm, c1, sr)
    run_batch_pipeline(cfg, vad=_FakeVAD(), embedder=_UserEmbedder(), transcriber=_SimpleTranscriber("Um, clear speech here."), build_reels=False)

    store = SpeechStore(cfg.db_path)
    before = store.get_daily_summary()[0]

    # Chunk 2: audio-only verified clip (word_count=0)
    c2 = cfg.inbox_dir / format_chunk_filename(1797301250000, 1797301254000, "phone", ".wav", "c2")
    save_audio_atomic(pcm, c2, sr)
    run_batch_pipeline(cfg, vad=_FakeVAD(), embedder=_UserEmbedder(), audio_only=True, build_reels=False)

    after = store.get_daily_summary()[0]
    assert after["avg_wpm"] == before["avg_wpm"]
    assert after["fillers_per_min"] == before["fillers_per_min"]
    agg = _aggregate_utterances(store.get_utterances())
    assert agg["avg_wpm"] == before["avg_wpm"]
    assert agg["fillers_per_min"] == before["fillers_per_min"]


def test_adb_sync_blocks_shell_metacharacters_and_quotes_remote_paths(tmp_path: Path) -> None:
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    executed_cmds: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        executed_cmds.append(list(cmd))
        proc = MagicMock()
        proc.returncode = 0
        proc.stderr = ""
        if cmd[1:] == ["devices"]:
            proc.stdout = "List of devices attached\nSERIAL123\tdevice\n"
        elif len(cmd) >= 4 and cmd[3] == "shell" and "ls -1" in cmd[4]:
            proc.stdout = (
                "clip; rm -rf /sdcard #.m4a\n"
                "$(id).m4a\n"
                "test (1).m4a\n"
                "1797301200000_1797301205000_phone_safe1.m4a\n"
            )
        elif "pull" in cmd:
            Path(cmd[-1]).write_bytes(b"valid-audio")
            proc.stdout = "1 file pulled"
        else:
            proc.stdout = ""
        return proc

    with patch("speech_improver.sync._find_adb", return_value="/opt/homebrew/bin/adb"), patch(
        "speech_improver.sync.subprocess.run", side_effect=fake_run
    ):
        res = sync_from_adb(cfg, delete_remote=True)

    assert res.pulled == 1
    assert res.skipped == 3
    assert res.deleted_remote == 1
    rm_cmds = [c for c in executed_cmds if len(c) >= 5 and c[3] == "shell" and "rm -f" in c[4]]
    assert len(rm_cmds) == 1
    assert "-- /sdcard/Documents/SpeechImprover/inbox/1797301200000_1797301205000_phone_safe1.m4a" in rm_cmds[0][4] or "'/sdcard/Documents/SpeechImprover/inbox/1797301200000_1797301205000_phone_safe1.m4a'" in rm_cmds[0][4]


def test_voiceprint_per_source_cap_and_nonfinite_rejection() -> None:
    mac_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    phone_vec = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)

    vp = VoiceprintProfile.create_new([mac_vec] * 4, source="mac")
    # Append 20 phone embeddings — must NOT evict mac references!
    vp.add_embeddings([phone_vec] * 20, source="phone")

    assert "mac" in vp.source_centroids
    assert "phone" in vp.source_centroids
    mac_refs = [r for r in vp.reference_embeddings if r["source"] == "mac"]
    phone_refs = [r for r in vp.reference_embeddings if r["source"] == "phone"]
    assert len(mac_refs) == 4
    assert len(phone_refs) == VoiceprintProfile.MAX_REFERENCES_PER_SOURCE

    with pytest.raises(ValueError):
        VoiceprintProfile.create_new([np.array([np.inf, 0.0, 0.0], dtype=np.float32)], source="mac")


def test_metrics_consecutive_like_and_no_hedge_double_count() -> None:
    audio = np.zeros(16000 * 3, dtype=np.float32)
    m1 = analyze_utterance("Like, like, um we should go.", [], audio, 16000)
    assert m1.filler_breakdown.get("like") == 2
    assert m1.filler_breakdown.get("um") == 1

    m2 = analyze_utterance("I think maybe we can ship today.", [], audio, 16000)
    assert m2.hedge_count == 1
    assert m2.hedge_breakdown == {"i think maybe": 1}


def test_nan_audio_snr_and_strip_fillers_invariant_and_date_validation(tmp_path: Path) -> None:
    nan_audio = np.full(16000, np.nan, dtype=np.float32)
    assert estimate_snr_db(nan_audio, 16000) == 0.0

    cfg = AppConfig(root_dir=tmp_path, strip_fillers=True)
    assert cfg.strip_fillers is False

    with pytest.raises(ValueError, match="Invalid date format"):
        generate_daily_report(cfg, target_date="../../etc/passwd", use_ollama=False)


def test_reel_write_failure_retries_cleanly_without_deleting_raw_audio(tmp_path: Path) -> None:
    cfg = _setup_enrolled_cfg(tmp_path)
    sr = 16000
    pcm = (0.25 * np.sin(2 * np.pi * 300 * np.linspace(0, 3.0, 3 * sr))).astype(np.float32)
    mac = cfg.inbox_dir / format_chunk_filename(1797301200000, 1797301203000, "mac", ".wav", "m1")
    save_audio_atomic(pcm, mac, sr)

    # Run 1: reel write fails -> raw audio kept AND status marked failed so Run 2 retries
    with patch("speech_improver.pipeline._append_to_daily_reel", side_effect=RuntimeError("disk full")):
        s1 = run_batch_pipeline(
            cfg,
            vad=_FakeVAD(),
            embedder=_UserEmbedder(),
            transcriber=_SimpleTranscriber(),
            build_reels=True,
        )
    assert s1.chunks_failed == 1
    assert s1.raw_audio_deleted == 0
    assert mac.exists()

    # Run 2: reel succeeds -> chunk retried, reel created, and raw audio deleted!
    s2 = run_batch_pipeline(
        cfg,
        vad=_FakeVAD(),
        embedder=_UserEmbedder(),
        transcriber=_SimpleTranscriber(),
        build_reels=True,
    )
    assert s2.chunks_failed == 0
    assert s2.chunks_processed == 1
    assert len(s2.reels_updated) == 1
    assert s2.raw_audio_deleted == 1
    assert not mac.exists()


def test_multi_winner_second_mac_failure_preserves_overlapping_phone_backup(tmp_path: Path) -> None:
    cfg = _setup_enrolled_cfg(tmp_path)
    sr = 16000
    # Add low-level quiet floor + tone so SNR > 3 dB (realistic speech)
    rng = np.random.default_rng(7)
    def speech_like(secs: float, amp: float) -> np.ndarray:
        n = int(secs * sr)
        t = np.linspace(0, secs, n, endpoint=False)
        sig = (rng.normal(0, 0.002, n) + amp * np.sin(2 * np.pi * 280 * t)).astype(np.float32)
        sig[: int(0.25 * n)] = rng.normal(0, 0.002, int(0.25 * n)).astype(np.float32)
        return sig

    # Phone covers [0..10s]; Mac1 covers [0..5s] (succeeds); Mac2 covers [5..10s] (fails!)
    phone = cfg.inbox_dir / format_chunk_filename(1797301200000, 1797301210000, "phone", ".wav", "p_full")
    mac1 = cfg.inbox_dir / format_chunk_filename(1797301200000, 1797301205000, "mac", ".wav", "m_first")
    mac2 = cfg.inbox_dir / format_chunk_filename(1797301205000, 1797301210000, "mac", ".wav", "m_second")
    save_audio_atomic(speech_like(10.0, 0.15), phone, sr)
    save_audio_atomic(speech_like(5.0, 0.30), mac1, sr)
    save_audio_atomic(speech_like(5.0, 0.30), mac2, sr)

    # Transcriber fails on the 2nd call (mac2) -> phone backup MUST be preserved!
    s = run_batch_pipeline(
        cfg,
        vad=_FakeVAD(),
        embedder=_UserEmbedder(),
        transcriber=_SimpleTranscriber(fail_on_call=2),
        build_reels=False,
    )
    assert s.chunks_failed == 1
    assert phone.exists()
    assert mac2.exists()

