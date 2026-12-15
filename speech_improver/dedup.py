"""Multi-device UTC timeline deduplication (Mac vs. Phone).

When both Mac and Android record the same speech moment:
- Computes exact UTC overlap between chunks.
- Prefers the clearer recording (Mac gets a configurable SNR quality bonus over pocket
  phone mic, while still letting phone win if Mac audio is dead/silent).
- Uses interval masking on partial overlaps so if a long phone recording overlaps a
  shorter Mac chunk (e.g., walking into your desk room), the overlapping middle is
  skipped on the phone while the uncovered start/end speech is preserved.
- Never drops sequential non-overlapping chunks from the same device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from speech_improver.audio_io import AudioChunkMeta


@dataclass(frozen=True)
class PreclaimedWindow:
    """An already-committed UTC interval from an earlier batch run (cross-batch dedup)."""

    start_ms: int
    end_ms: int
    source: str
    chunk_key: str


@dataclass
class ChunkDedupDecision:
    chunk: AudioChunkMeta
    snr_db: float
    effective_score: float
    keep: bool
    reason: str  # "kept" | "kept_partial" | "dropped_overlap" | "dropped_same_device_dup" | "dropped_empty"
    # Uncovered [start_ms, end_ms] UTC intervals to process for this chunk.
    active_intervals: list[tuple[int, int]] = field(default_factory=list)
    superseded_by: str | None = None
    superseded_by_keys: list[str] = field(default_factory=list)


def _subtract_interval(
    intervals: list[tuple[int, int]],
    cut_start: int,
    cut_end: int,
) -> list[tuple[int, int]]:
    """Subtract [cut_start, cut_end] from a sorted list of disjoint intervals."""
    out: list[tuple[int, int]] = []
    for s, e in intervals:
        if cut_end <= s or cut_start >= e:
            out.append((s, e))
        else:
            if s < cut_start:
                out.append((s, cut_start))
            if cut_end < e:
                out.append((cut_end, e))
    return out


def _overlap_ms(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def deduplicate_chunks(
    chunks: list[AudioChunkMeta],
    snr_fn: Callable[[AudioChunkMeta], float],
    overlap_ratio_threshold: float = 0.40,
    mac_snr_bonus_db: float = 6.0,
    min_uncovered_ms: int = 3000,
    same_device_overlap_threshold: float = 0.75,
    preclaimed_windows: list[PreclaimedWindow] | None = None,
) -> list[ChunkDedupDecision]:
    """Resolve overlapping UTC chunks across devices (both within-batch and cross-batch).

    Returns one ChunkDedupDecision per input chunk in chronological order.
    """
    if not chunks:
        return []

    scored: list[tuple[AudioChunkMeta, float, float]] = []
    for chunk in chunks:
        raw_snr = float(snr_fn(chunk))
        snr = raw_snr if math.isfinite(raw_snr) else 0.0
        # Only award Mac mic bonus when Mac actually heard non-trivial audio
        # (prevents a muted/lid-closed Mac recording with 0 dB SNR from beating a clear phone recording).
        bonus = mac_snr_bonus_db if (chunk.source == "mac" and snr >= 3.0) else 0.0
        scored.append((chunk, snr, snr + bonus))

    # Process highest-quality chunks first so winners claim their UTC windows greedily.
    # Tie-breaker: Mac first, longer duration, earlier start, filename.
    order = sorted(
        range(len(scored)),
        key=lambda i: (
            -scored[i][2],
            scored[i][0].source != "mac",
            -scored[i][0].duration_ms,
            scored[i][0].start_ms,
            scored[i][0].path.name,
        ),
    )

    # Track accepted intervals per chunk: (start_ms, end_ms, source, chunk_key)
    claimed_windows: list[tuple[int, int, str, str]] = [
        (pw.start_ms, pw.end_ms, pw.source, pw.chunk_key)
        for pw in (preclaimed_windows or [])
        if pw.end_ms > pw.start_ms
    ]
    decisions: list[ChunkDedupDecision | None] = [None] * len(scored)

    for idx in order:
        chunk, snr, eff_score = scored[idx]
        if chunk.duration_ms <= 0:
            decisions[idx] = ChunkDedupDecision(
                chunk=chunk,
                snr_db=snr,
                effective_score=eff_score,
                keep=False,
                reason="dropped_empty",
                active_intervals=[],
            )
            continue

        remaining: list[tuple[int, int]] = [(chunk.start_ms, chunk.end_ms)]
        superseded_by: str | None = None
        superseded_by_keys: list[str] = []
        same_device_dup = False
        had_cross_device_overlap = False

        for w_start, w_end, w_source, w_key in claimed_windows:
            ov = _overlap_ms(chunk.start_ms, chunk.end_ms, w_start, w_end)
            if ov <= 0:
                continue

            if w_source == chunk.source:
                # Same-device chunks are sequential unless heavily overlapping (re-import duplicate)
                shorter = max(1, min(chunk.duration_ms, w_end - w_start))
                if (ov / shorter) >= same_device_overlap_threshold:
                    remaining = _subtract_interval(remaining, w_start, w_end)
                    superseded_by = superseded_by or w_key
                    if w_key not in superseded_by_keys:
                        superseded_by_keys.append(w_key)
                    same_device_dup = True
            else:
                # Cross-device overlap (e.g., Mac vs Phone)
                shorter = max(1, min(chunk.duration_ms, w_end - w_start))
                if (ov / shorter) >= overlap_ratio_threshold or ov >= min_uncovered_ms:
                    remaining = _subtract_interval(remaining, w_start, w_end)
                    superseded_by = superseded_by or w_key
                    if w_key not in superseded_by_keys:
                        superseded_by_keys.append(w_key)
                    had_cross_device_overlap = True

        # Keep only uncovered intervals long enough to contain meaningful speech
        # If nothing was masked at all, keep the full chunk even if < min_uncovered_ms
        if not had_cross_device_overlap and not same_device_dup:
            filtered = remaining
        else:
            filtered = [(s, e) for (s, e) in remaining if (e - s) >= min_uncovered_ms]

        if not filtered:
            reason = "dropped_same_device_dup" if same_device_dup and not had_cross_device_overlap else "dropped_overlap"
            decisions[idx] = ChunkDedupDecision(
                chunk=chunk,
                snr_db=snr,
                effective_score=eff_score,
                keep=False,
                reason=reason,
                active_intervals=[],
                superseded_by=superseded_by,
                superseded_by_keys=superseded_by_keys,
            )
        else:
            is_partial = len(filtered) != 1 or filtered[0] != (chunk.start_ms, chunk.end_ms)
            decisions[idx] = ChunkDedupDecision(
                chunk=chunk,
                snr_db=snr,
                effective_score=eff_score,
                keep=True,
                reason="kept_partial" if is_partial else "kept",
                active_intervals=filtered,
                superseded_by=superseded_by if is_partial else None,
                superseded_by_keys=superseded_by_keys if is_partial else [],
            )
            for s, e in filtered:
                claimed_windows.append((s, e, chunk.source, chunk.path.name))

    result = [d for d in decisions if d is not None]
    result.sort(key=lambda d: (d.chunk.start_ms, d.chunk.source != "mac", d.chunk.path.name))
    return result
