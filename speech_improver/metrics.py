"""Prosody and verbatim linguistic habit analyzer.

Extracts objective communication signals BEFORE raw audio is deleted:
- Speaking pace (WPM over active speech time)
- Pause count, long pauses (>= 1.2s), mean pause duration
- Verbatim filler words (hesitations: um/uh/er/ah/hmm + discourse crutches:
  contextual 'like', 'you know', 'basically', 'actually', 'literally', 'i mean', 'so yeah')
- Hedging / tentative phrasing ('i guess', 'maybe', 'kind of', 'sort of', 'probably', ...)
- Immediate word stutters / restarts ('I I think', 'the the')
- Sentence length (rambling detector)
- Vocal energy drop-off ratio (detects trailing off at the end of thoughts)
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from speech_improver.audio_io import estimate_snr_db
from speech_improver.transcriber import WordToken

# Pure vocal hesitations — almost always filler disfluencies
HESITATION_FILLERS = {
    "um",
    "umm",
    "ummm",
    "uh",
    "uhh",
    "uhhh",
    "er",
    "err",
    "erm",
    "ah",
    "ahh",
    "hmm",
    "hm",
    "mhm",
}

# Multi-word discourse crutches (checked on lowercased normalized text)
MULTIWORD_FILLERS = (
    "you know",
    "i mean",
    "so yeah",
    "and stuff",
    "or whatever",
    "or something",
)

# Single-word discourse crutches
SINGLE_DISCOURSE_FILLERS = {
    "basically",
    "actually",
    "literally",
    "honestly",
    "obviously",
    "totally",
}

# Hedging / tentative language phrases (multi-word checked first)
HEDGE_PHRASES = (
    "i guess",
    "kind of",
    "sort of",
    "a little bit",
    "i think maybe",
    "might be wrong",
    "not sure if",
    "just wondering",
    "if that makes sense",
    "does that make sense",
    "to be honest",
    "in a way",
    "i suppose",
)

HEDGE_SINGLE_WORDS = {
    "maybe",
    "probably",
    "kinda",
    "sorta",
    "perhaps",
    "somewhat",
}

# Context words immediately before "like" that usually mean the VERB/PREPOSITION
# ("I like", "would like", "looks like", "feels like", "seems like", "something like")
_NON_FILLER_BEFORE_LIKE = {
    "i",
    "we",
    "you",
    "they",
    "dont",
    "don't",
    "didnt",
    "didn't",
    "would",
    "could",
    "might",
    "really",
    "also",
    "just",
    "looks",
    "look",
    "looked",
    "looking",
    "feels",
    "feel",
    "felt",
    "seems",
    "seem",
    "sounds",
    "sound",
    "acts",
    "something",
    "anything",
    "nothing",
    "things",
    "people",
    "someone",
    "more",
    "less",
    "not",
}

_WORD_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")


@dataclass
class UtteranceMetrics:
    duration_sec: float
    speech_sec: float
    word_count: int
    wpm: float
    pause_count: int
    long_pause_count: int
    avg_pause_sec: float
    filler_count: int
    fillers_per_min: float
    filler_breakdown: dict[str, int] = field(default_factory=dict)
    hedge_count: int = 0
    hedges_per_min: float = 0.0
    hedge_breakdown: dict[str, int] = field(default_factory=dict)
    repetition_count: int = 0
    avg_sentence_words: float = 0.0
    snr_db: float = 0.0
    energy_dropoff_ratio: float = 1.0  # < 0.65 indicates trailing off softly at the end


def _count_contextual_like(text: str) -> int:
    """Count filler uses of 'like' while avoiding common literal uses ('I like X', 'looks like')."""
    # Pattern 1: explicitly comma-isolated ", like," or sentence-initial "Like, ..."
    # Use a single non-consuming lookahead pass so consecutive "Like, like, um" counts accurately.
    stripped, count = re.subn(
        r"(?:^|(?<=[\s,;.!?]))like(?=\s*,|\s+um\b|\s+uh\b|\s+you know\b)",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    tokens = [t.lower() for t in _WORD_RE.findall(stripped)]
    for i, tok in enumerate(tokens):
        if tok != "like":
            continue
        prev = tokens[i - 1] if i > 0 else ""
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if prev in _NON_FILLER_BEFORE_LIKE:
            continue
        # Filler signals: "is like", "was like", "were like", "so like", "and like",
        # "but like", "because like", "um like", "uh like", or "like <number/filler>"
        if prev in {"so", "and", "but", "because", "then", "um", "uh", "well", "was", "is", "were", "it's", "that's", "he's", "she's", "they're"}:
            count += 1
        elif nxt in {"um", "uh", "really", "super", "very", "totally", "literally", "basically", "actually"}:
            count += 1
    return count


def compute_energy_dropoff_ratio(audio: np.ndarray, sample_rate: int = 16000) -> float:
    """Compare vocal RMS energy in the last 25% of an utterance vs the first 75%.

    Values around ~0.85-1.15 indicate steady projection; values < 0.65 suggest
    trailing off / swallowing the end of sentences.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size < int(sample_rate * 0.8):
        return 1.0

    # Trim leading/trailing near-silence so pauses don't skew drop-off
    abs_arr = np.abs(arr)
    peak = float(np.max(abs_arr))
    if peak < 1e-4:
        return 1.0
    active = np.where(abs_arr >= peak * 0.08)[0]
    if active.size < int(sample_rate * 0.5):
        return 1.0

    voiced = arr[active[0] : active[-1] + 1]
    split = int(voiced.size * 0.75)
    if split <= 0 or split >= voiced.size:
        return 1.0

    head_rms = float(np.sqrt(np.mean(voiced[:split] ** 2) + 1e-12))
    tail_rms = float(np.sqrt(np.mean(voiced[split:] ** 2) + 1e-12))
    if head_rms < 1e-5:
        return 1.0
    return float(max(0.1, min(3.0, tail_rms / head_rms)))


def analyze_utterance(
    text: str,
    words: list[WordToken],
    audio: np.ndarray,
    sample_rate: int = 16000,
) -> UtteranceMetrics:
    """Compute combined prosody + linguistic metrics for a verified utterance."""
    duration_sec = float(len(audio) / float(sample_rate)) if len(audio) > 0 else 0.0
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    word_count = len(tokens)

    # Pause & active speaking duration from word timestamps
    pauses: list[float] = []
    if len(words) >= 2:
        for prev_w, cur_w in zip(words, words[1:]):
            gap = cur_w.start - prev_w.end
            if gap >= 0.40:
                pauses.append(gap)
        speech_span = max(0.0, words[-1].end - words[0].start)
        total_pause = sum(pauses)
        speech_sec = max(0.25, speech_span - total_pause) if speech_span > 0 else duration_sec
    else:
        speech_sec = max(0.25, duration_sec) if duration_sec > 0 else 0.0

    pause_count = len(pauses)
    long_pause_count = sum(1 for p in pauses if p >= 1.20)
    avg_pause_sec = (sum(pauses) / pause_count) if pause_count > 0 else 0.0

    active_minutes = max(speech_sec / 60.0, 1.0 / 60.0) if word_count > 0 else 1.0
    wpm = (word_count / active_minutes) if (word_count > 0 and speech_sec > 0) else 0.0
    # Clamp obviously distorted 1-word bursts
    if word_count < 3 and wpm > 260.0:
        wpm = min(wpm, 220.0)

    # Filler breakdown
    filler_counts: Counter[str] = Counter()
    for tok in tokens:
        if tok in HESITATION_FILLERS:
            # Normalize umm/ummm -> um, uhh/uhhh -> uh
            if tok.startswith("um"):
                filler_counts["um"] += 1
            elif tok.startswith("uh"):
                filler_counts["uh"] += 1
            elif tok.startswith("er"):
                filler_counts["er"] += 1
            elif tok.startswith("ah"):
                filler_counts["ah"] += 1
            else:
                filler_counts[tok] += 1
        elif tok in SINGLE_DISCOURSE_FILLERS:
            filler_counts[tok] += 1

    lower_text = " " + re.sub(r"\s+", " ", text.lower()) + " "
    for phrase in MULTIWORD_FILLERS:
        hits = len(re.findall(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", lower_text))
        if hits:
            filler_counts[phrase] += hits

    like_hits = _count_contextual_like(text)
    if like_hits:
        filler_counts["like"] += like_hits

    # Hedging breakdown — strip matched multi-word phrases first so e.g.
    # "i think maybe" is not double-counted as both "i think maybe" and "maybe".
    hedge_counts: Counter[str] = Counter()
    hedge_working = lower_text
    for phrase in sorted(HEDGE_PHRASES, key=len, reverse=True):
        pat = rf"(?<![a-z]){re.escape(phrase)}(?![a-z])"
        hedge_working, hits = re.subn(pat, " ", hedge_working)
        if hits:
            hedge_counts[phrase] += hits
    for tok in _WORD_RE.findall(hedge_working):
        if tok in HEDGE_SINGLE_WORDS:
            hedge_counts[tok] += 1

    # Immediate stutters / restarts ("I I", "the the", "we we")
    repetition_count = 0
    for prev_t, cur_t in zip(tokens, tokens[1:]):
        if prev_t == cur_t and prev_t not in {"ha", "no", "yeah", "okay", "ok"}:
            repetition_count += 1

    # Sentence length (rambling indicator)
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if _WORD_RE.search(s)]
    if sentences:
        avg_sentence_words = sum(len(_WORD_RE.findall(s)) for s in sentences) / len(sentences)
    else:
        avg_sentence_words = float(word_count)

    filler_total = sum(filler_counts.values())
    hedge_total = sum(hedge_counts.values())

    # Rate per minute over total utterance duration (or speech_sec if longer)
    rate_minutes = max(max(duration_sec, speech_sec) / 60.0, 1.0 / 60.0)
    fillers_per_min = filler_total / rate_minutes if word_count > 0 else 0.0
    hedges_per_min = hedge_total / rate_minutes if word_count > 0 else 0.0

    snr_db = estimate_snr_db(audio, sample_rate=sample_rate) if len(audio) > 0 else 0.0
    dropoff = compute_energy_dropoff_ratio(audio, sample_rate=sample_rate) if len(audio) > 0 else 1.0

    return UtteranceMetrics(
        duration_sec=round(duration_sec, 3),
        speech_sec=round(speech_sec, 3),
        word_count=word_count,
        wpm=round(wpm, 1),
        pause_count=pause_count,
        long_pause_count=long_pause_count,
        avg_pause_sec=round(avg_pause_sec, 3),
        filler_count=filler_total,
        fillers_per_min=round(fillers_per_min, 2),
        filler_breakdown=dict(filler_counts),
        hedge_count=hedge_total,
        hedges_per_min=round(hedges_per_min, 2),
        hedge_breakdown=dict(hedge_counts),
        repetition_count=repetition_count,
        avg_sentence_words=round(avg_sentence_words, 1),
        snr_db=round(snr_db, 2),
        energy_dropoff_ratio=round(dropoff, 3),
    )
