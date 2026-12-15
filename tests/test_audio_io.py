"""Tests for UTC chunk filename formatting/parsing, audio I/O, and SNR estimation."""

from pathlib import Path

import numpy as np
import pytest

from speech_improver.audio_io import (
    discover_inbox_chunks,
    estimate_snr_db,
    format_chunk_filename,
    load_audio_mono_16k,
    parse_chunk_meta,
    save_audio_atomic,
)


def test_format_and_parse_epoch_filename(tmp_path: Path) -> None:
    name = format_chunk_filename(1797301200000, 1797301214500, "Mac", ext=".m4a", chunk_id="abc12345")
    assert name == "1797301200000_1797301214500_mac_abc12345.m4a"

    p = tmp_path / name
    p.write_bytes(b"placeholder")
    meta = parse_chunk_meta(p)
    assert meta is not None
    assert meta.start_ms == 1797301200000
    assert meta.end_ms == 1797301214500
    assert meta.duration_ms == 14500
    assert meta.source == "mac"
    assert meta.chunk_id == "abc12345"


def test_parse_iso_filename_and_clock_offset(tmp_path: Path) -> None:
    p = tmp_path / "2026-12-15T08-14-02.150Z_2026-12-15T08-14-18.400Z_phone_f00d.m4a"
    p.write_bytes(b"placeholder")
    meta = parse_chunk_meta(p, phone_clock_offset_ms=500)
    assert meta is not None
    assert meta.source == "phone"
    assert meta.duration_ms == 16250
    meta_no_offset = parse_chunk_meta(p, phone_clock_offset_ms=0)
    assert meta_no_offset is not None
    assert meta.start_ms - meta_no_offset.start_ms == 500


def test_discover_ignores_tmp_and_hidden(tmp_path: Path) -> None:
    (tmp_path / ".1797301200000_1797301210000_mac_1.m4a.tmp").write_bytes(b"x")
    (tmp_path / "1797301200000_1797301210000_mac_1.m4a.tmp").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("hi")
    (tmp_path / "1797301205000_1797301215000_phone_2.m4a").write_bytes(b"x")
    (tmp_path / "1797301200000_1797301210000_mac_1.m4a").write_bytes(b"x")

    chunks = discover_inbox_chunks(tmp_path)
    assert [c.chunk_id for c in chunks] == ["1", "2"]


def test_save_and_load_wav_and_m4a_roundtrip(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    wav_path = tmp_path / "1797301200000_1797301201000_mac_w1.wav"
    save_audio_atomic(tone, wav_path, sample_rate=sr)
    loaded_wav = load_audio_mono_16k(wav_path, sample_rate=sr)
    assert loaded_wav.size == sr
    assert float(np.max(np.abs(loaded_wav - tone))) < 1e-3

    m4a_path = tmp_path / "1797301200000_1797301201000_mac_m1.m4a"
    save_audio_atomic(tone, m4a_path, sample_rate=sr)
    assert m4a_path.exists() and m4a_path.stat().st_size > 100
    loaded_m4a = load_audio_mono_16k(m4a_path, sample_rate=sr)
    assert abs(loaded_m4a.size - sr) < 2500


def test_estimate_snr_distinguishes_clean_from_noisy() -> None:
    sr = 16000
    rng = np.random.default_rng(42)
    # Clean signal: 0.5s quiet floor + 1.0s strong tone
    clean = np.concatenate([
        rng.normal(0, 0.002, sr // 2),
        0.3 * np.sin(2 * np.pi * 300 * np.linspace(0, 1.0, sr)),
    ]).astype(np.float32)
    # Noisy muffled signal: loud constant background noise
    noisy = (rng.normal(0, 0.12, int(1.5 * sr)) + 0.15 * np.sin(2 * np.pi * 300 * np.linspace(0, 1.5, int(1.5 * sr)))).astype(np.float32)

    assert estimate_snr_db(clean, sr) > estimate_snr_db(noisy, sr) + 10.0
    assert estimate_snr_db(np.zeros(sr, dtype=np.float32), sr) == 0.0


def test_format_chunk_rejects_inverted_timestamps() -> None:
    with pytest.raises(ValueError):
        format_chunk_filename(2000, 1000, "mac")
