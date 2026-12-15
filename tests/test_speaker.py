"""Tests for VoiceprintProfile, multi-source enrollment, and sliding-window verification."""

from pathlib import Path

import numpy as np

from speech_improver.speaker import (
    VoiceprintProfile,
    extract_enrollment_embeddings,
    verify_user_spans,
)


class _DeterministicEmbedder:
    """Fake embedder: positive-mean audio -> user vector; negative-mean audio -> other speaker."""

    def embed(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        mean_val = float(np.mean(audio))
        if mean_val >= 0:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)


def test_voiceprint_save_load_and_multisource_scoring(tmp_path: Path) -> None:
    v_mac = np.array([1.0, 0.1, 0.0, 0.0], dtype=np.float32)
    v_phone = np.array([0.9, 0.3, 0.1, 0.0], dtype=np.float32)
    v_other = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    profile = VoiceprintProfile.create_new([v_mac], source="mac", owner="devang")
    profile.add_embeddings([v_phone], source="phone")

    vp_path = tmp_path / "voiceprint.json"
    profile.save(vp_path)
    loaded = VoiceprintProfile.load(vp_path)

    assert loaded.score(v_mac, source="mac") > 0.95
    assert loaded.score(v_phone, source="phone") > 0.90
    assert loaded.score(v_other, source="mac") < 0.25


def test_sliding_window_keeps_only_user_in_mixed_speaker_chunk() -> None:
    sr = 16000
    # 6s of other speaker (-0.2), then 6s of user (+0.2), then 6s of other speaker (-0.2)
    other1 = np.full(6 * sr, -0.2, dtype=np.float32)
    user = np.full(6 * sr, 0.2, dtype=np.float32)
    other2 = np.full(6 * sr, -0.2, dtype=np.float32)
    mixed = np.concatenate([other1, user, other2])

    embedder = _DeterministicEmbedder()
    profile = VoiceprintProfile.create_new(
        extract_enrollment_embeddings(user, embedder, sample_rate=sr),
        source="mac",
    )

    spans, max_sim = verify_user_spans(
        mixed,
        profile=profile,
        embedder=embedder,
        threshold=0.6,
        source="mac",
        sample_rate=sr,
        window_sec=4.0,
        hop_sec=2.0,
    )
    assert max_sim > 0.95
    assert len(spans) == 1
    # Verified span should cover the middle user portion and exclude start/end other-speaker windows
    assert spans[0].start_sample >= 4 * sr
    assert spans[0].end_sample <= 14 * sr
