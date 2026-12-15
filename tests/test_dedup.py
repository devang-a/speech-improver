"""Tests for cross-device UTC deduplication (Mac vs. Phone)."""

from pathlib import Path

from speech_improver.audio_io import AudioChunkMeta
from speech_improver.dedup import deduplicate_chunks


def _mk(start_ms: int, end_ms: int, source: str, cid: str) -> AudioChunkMeta:
    return AudioChunkMeta(
        path=Path(f"/tmp/{start_ms}_{end_ms}_{source}_{cid}.m4a"),
        start_ms=start_ms,
        end_ms=end_ms,
        source=source,
        chunk_id=cid,
    )


def test_mac_beats_overlapping_phone_when_both_hear_speech() -> None:
    mac = _mk(10_000, 25_000, "mac", "m1")
    phone = _mk(10_600, 24_800, "phone", "p1")
    snrs = {"m1": 22.0, "p1": 20.0}

    decisions = deduplicate_chunks([mac, phone], snr_fn=lambda c: snrs[c.chunk_id])
    by_id = {d.chunk.chunk_id: d for d in decisions}

    assert by_id["m1"].keep is True
    assert by_id["m1"].reason == "kept"
    assert by_id["p1"].keep is False
    assert by_id["p1"].reason == "dropped_overlap"
    assert by_id["p1"].superseded_by == mac.path.name


def test_phone_wins_if_mac_is_silent_or_muted() -> None:
    mac = _mk(10_000, 25_000, "mac", "m_muted")
    phone = _mk(10_200, 24_900, "phone", "p_clear")
    # Mac mic muted/lid closed (SNR 0.5 dB < 3.0 -> no Mac bonus), phone clear (18 dB)
    snrs = {"m_muted": 0.5, "p_clear": 18.0}

    decisions = deduplicate_chunks([mac, phone], snr_fn=lambda c: snrs[c.chunk_id])
    by_id = {d.chunk.chunk_id: d for d in decisions}

    assert by_id["p_clear"].keep is True
    assert by_id["m_muted"].keep is False
    assert by_id["m_muted"].superseded_by == phone.path.name


def test_partial_overlap_preserves_uncovered_phone_speech() -> None:
    # Phone records [0s, 60s]; user walks near Mac which records [20s, 35s]
    phone = _mk(0, 60_000, "phone", "p_long")
    mac = _mk(20_000, 35_000, "mac", "m_desk")
    snrs = {"p_long": 18.0, "m_desk": 22.0}

    decisions = deduplicate_chunks([phone, mac], snr_fn=lambda c: snrs[c.chunk_id])
    by_id = {d.chunk.chunk_id: d for d in decisions}

    assert by_id["m_desk"].keep is True
    assert by_id["m_desk"].active_intervals == [(20_000, 35_000)]

    assert by_id["p_long"].keep is True
    assert by_id["p_long"].reason == "kept_partial"
    assert by_id["p_long"].active_intervals == [(0, 20_000), (35_000, 60_000)]


def test_sequential_same_device_chunks_are_never_dropped() -> None:
    c1 = _mk(0, 10_000, "mac", "m1")
    c2 = _mk(10_500, 20_000, "mac", "m2")
    decisions = deduplicate_chunks([c1, c2], snr_fn=lambda _: 20.0)
    assert all(d.keep for d in decisions)


def test_identical_same_device_reimport_is_dropped() -> None:
    c1 = _mk(10_000, 25_000, "phone", "p1")
    c2 = _mk(10_000, 25_000, "phone", "p2")
    decisions = deduplicate_chunks([c1, c2], snr_fn=lambda _: 18.0)
    kept = [d for d in decisions if d.keep]
    dropped = [d for d in decisions if not d.keep]
    assert len(kept) == 1
    assert len(dropped) == 1
    assert dropped[0].reason == "dropped_same_device_dup"
