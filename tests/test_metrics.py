"""Tests for verbatim filler, hedging, pause, WPM, and vocal energy drop-off metrics."""

import numpy as np

from speech_improver.metrics import analyze_utterance, compute_energy_dropoff_ratio
from speech_improver.transcriber import WordToken


def test_filler_and_hedge_detection_preserves_literal_like() -> None:
    sr = 16000
    audio = (0.2 * np.sin(2 * np.pi * 250 * np.linspace(0, 10.0, 10 * sr))).astype(np.float32)

    text = "Um, so like, I basically think maybe we should, uh, kind of test this, you know?"
    words = [
        WordToken("Um,", 0.0, 0.3),
        WordToken("so", 0.4, 0.6),
        WordToken("like,", 0.7, 0.9),
        WordToken("I", 1.5, 1.6),  # 0.6s pause
        WordToken("basically", 1.65, 2.0),
        WordToken("think", 2.05, 2.3),
        WordToken("maybe", 2.35, 2.6),
        WordToken("we", 2.65, 2.8),
        WordToken("should,", 2.85, 3.1),
        WordToken("uh,", 4.5, 4.8),  # 1.4s long pause
        WordToken("kind", 4.9, 5.1),
        WordToken("of", 5.15, 5.3),
        WordToken("test", 5.35, 5.6),
        WordToken("this,", 5.65, 5.9),
        WordToken("you", 6.0, 6.2),
        WordToken("know?", 6.25, 6.5),
    ]
    m = analyze_utterance(text, words, audio, sample_rate=sr)

    assert m.filler_breakdown.get("um") == 1
    assert m.filler_breakdown.get("uh") == 1
    assert m.filler_breakdown.get("like") == 1
    assert m.filler_breakdown.get("basically") == 1
    assert m.filler_breakdown.get("you know") == 1
    assert m.filler_count == 5

    assert m.hedge_breakdown.get("maybe") == 1
    assert m.hedge_breakdown.get("kind of") == 1
    assert m.hedge_count == 2

    assert m.pause_count == 2
    assert m.long_pause_count == 1
    assert m.wpm > 0


def test_literal_like_is_not_flagged_as_filler() -> None:
    audio = np.zeros(16000 * 3, dtype=np.float32)
    text = "I really like coffee and this looks like a clean plan."
    m = analyze_utterance(text, [], audio, sample_rate=16000)
    assert m.filler_breakdown.get("like", 0) == 0
    assert m.filler_count == 0


def test_stutter_repetition_detection() -> None:
    audio = np.zeros(16000 * 3, dtype=np.float32)
    m = analyze_utterance("I I think the the design works well.", [], audio, sample_rate=16000)
    assert m.repetition_count == 2


def test_energy_dropoff_detects_trailing_off() -> None:
    sr = 16000
    t_head = np.linspace(0, 3.0, 3 * sr, endpoint=False)
    t_tail = np.linspace(0, 1.0, sr, endpoint=False)
    # Loud first 75%, very soft final 25%
    trailing = np.concatenate([
        0.40 * np.sin(2 * np.pi * 220 * t_head),
        0.10 * np.sin(2 * np.pi * 220 * t_tail),
    ]).astype(np.float32)
    steady = (0.35 * np.sin(2 * np.pi * 220 * np.linspace(0, 4.0, 4 * sr))).astype(np.float32)

    assert compute_energy_dropoff_ratio(trailing, sr) < 0.45
    assert 0.85 <= compute_energy_dropoff_ratio(steady, sr) <= 1.15
