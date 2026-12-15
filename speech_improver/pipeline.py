"""End-to-end batch processing pipeline.

Flow per run:
1. Discover UTC-timestamped chunks in `data/inbox/`.
2. Decode audio and isolate decode-failed chunks BEFORE deduplication so corrupt
   files never beat valid recordings (and keep failed files intact for retry).
3. Multi-device UTC deduplication seeded with previously committed windows from
   SQLite (`chunks_audit`) so cross-batch sync (e.g. Mac at 22:30, Phone next day)
   never double-counts overlapping speech.
4. Process `keep=True` chunks FIRST (VAD -> WeSpeaker voiceprint gate -> verbatim
   mlx-whisper + prosody -> SQLite commit -> daily multimodal reel).
5. Commit/delete `keep=False` (`dropped_overlap`) chunks ONLY if their winning
   `superseded_by` chunk succeeded (if the winner failed, keep the phone backup
   in inbox for retry!).
6. Apply ephemeral raw-audio deletion ONLY AFTER SQLite commit AND daily reel
   persistence succeed.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from speech_improver.audio_io import (
    AudioChunkMeta,
    discover_inbox_chunks,
    estimate_snr_db,
    load_audio_mono_16k,
    save_audio_atomic,
)
from speech_improver.config import AppConfig
from speech_improver.dedup import ChunkDedupDecision, deduplicate_chunks
from speech_improver.metrics import analyze_utterance
from speech_improver.speaker import (
    EmbeddingBackend,
    VerifiedSpan,
    VoiceprintProfile,
    WeSpeakerEmbedder,
    verify_user_spans,
)
from speech_improver.storage import SpeechStore, UtteranceRecord, local_date_from_epoch_ms
from speech_improver.transcriber import TranscriberBackend, create_transcriber
from speech_improver.vad import SileroVAD, SpeechSegment

logger = logging.getLogger(__name__)


@dataclass
class PipelineRunSummary:
    chunks_discovered: int = 0
    chunks_processed: int = 0
    chunks_skipped_already_done: int = 0
    chunks_dropped_overlap: int = 0
    chunks_rejected_other_speaker: int = 0
    chunks_rejected_no_speech: int = 0
    chunks_failed: int = 0
    utterances_created: int = 0
    raw_audio_deleted: int = 0
    reels_updated: list[str] = field(default_factory=list)


def _slice_audio_by_utc_interval(
    audio: np.ndarray,
    chunk: AudioChunkMeta,
    iv_start_ms: int,
    iv_end_ms: int,
    sample_rate: int,
) -> tuple[np.ndarray, int]:
    """Slice audio buffer corresponding to [iv_start_ms, iv_end_ms] within chunk."""
    offset_ms = max(0, iv_start_ms - chunk.start_ms)
    end_offset_ms = max(offset_ms, iv_end_ms - chunk.start_ms)
    s_idx = int(round((offset_ms / 1000.0) * sample_rate))
    e_idx = int(round((end_offset_ms / 1000.0) * sample_rate))
    s_idx = max(0, min(len(audio), s_idx))
    e_idx = max(s_idx, min(len(audio), e_idx))
    return audio[s_idx:e_idx], chunk.start_ms + int(round((s_idx / sample_rate) * 1000))


def _append_to_daily_reel(
    reels_dir: Path,
    local_date: str,
    spans: list[tuple[int, int, str, float, str, np.ndarray]],
    sample_rate: int = 16000,
    max_reel_minutes: float = 20.0,
) -> Path | None:
    """Append verified user-only audio spans into a compact daily multimodal reel (.m4a).

    Preserves existing reel audio even if the manifest file was missing/corrupted.
    """
    if not spans:
        return None
    reels_dir.mkdir(parents=True, exist_ok=True)
    reel_path = reels_dir / f"{local_date}_me.m4a"
    manifest_path = reels_dir / f"{local_date}_reel_manifest.json"

    existing_audio = np.zeros(0, dtype=np.float32)
    manifest: list[dict[str, object]] = []
    if reel_path.exists():
        try:
            existing_audio = load_audio_mono_16k(reel_path, sample_rate=sample_rate)
        except Exception as exc:
            logger.warning("Could not decode existing reel %s, starting fresh: %s", reel_path, exc)
            existing_audio = np.zeros(0, dtype=np.float32)
    if manifest_path.exists():
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(parsed, list):
                manifest = parsed
        except Exception as exc:
            logger.warning("Could not load existing manifest %s: %s", manifest_path, exc)

    max_samples = int(max_reel_minutes * 60 * sample_rate)
    if existing_audio.size >= max_samples:
        return reel_path

    seen_keys = {
        (int(m["utc_start_ms"]), int(m["utc_end_ms"]))
        for m in manifest
        if isinstance(m, dict) and "utc_start_ms" in m and "utc_end_ms" in m
    }
    gap = np.zeros(int(0.35 * sample_rate), dtype=np.float32)

    pieces: list[np.ndarray] = [existing_audio] if existing_audio.size > 0 else []
    cursor_samples = existing_audio.size
    added = False

    for start_ms, end_ms, source, sim, text, pcm in spans:
        if (start_ms, end_ms) in seen_keys or pcm.size == 0:
            continue
        if cursor_samples + pcm.size > max_samples:
            break
        if cursor_samples > 0:
            pieces.append(gap)
            cursor_samples += gap.size
        reel_start_sec = round(cursor_samples / float(sample_rate), 3)
        pieces.append(np.asarray(pcm, dtype=np.float32))
        cursor_samples += pcm.size
        reel_end_sec = round(cursor_samples / float(sample_rate), 3)
        manifest.append(
            {
                "reel_start_sec": reel_start_sec,
                "reel_end_sec": reel_end_sec,
                "utc_start_ms": int(start_ms),
                "utc_end_ms": int(end_ms),
                "source": source,
                "speaker_similarity": round(float(sim), 3),
                "text": text,
            }
        )
        seen_keys.add((start_ms, end_ms))
        added = True

    if not added:
        return reel_path if reel_path.exists() else None

    combined = np.concatenate(pieces)
    save_audio_atomic(combined, reel_path, sample_rate=sample_rate, bitrate="24k")
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp_manifest.replace(manifest_path)
    return reel_path


def _handle_post_commit_audio(
    chunk_path: Path,
    config: AppConfig,
    store: SpeechStore,
    chunk_key: str,
    keep_audio: bool,
) -> bool:
    """Apply retention policy ONLY after SQLite commit (and reel write) succeeded."""
    if keep_audio or config.retention_hours > 0:
        if chunk_path.exists():
            dest = config.archive_dir / chunk_path.name
            config.archive_dir.mkdir(parents=True, exist_ok=True)
            chunk_path.replace(dest)
        return False

    if chunk_path.exists():
        chunk_path.unlink()
    store.mark_audio_deleted(chunk_key)
    return True


def purge_expired_archive(config: AppConfig) -> int:
    """Delete archived audio files older than retention_hours."""
    if not config.archive_dir.exists() or config.retention_hours <= 0:
        return 0
    cutoff = time.time() - (config.retention_hours * 3600.0)
    deleted = 0
    for p in config.archive_dir.iterdir():
        if p.is_file() and p.stat().st_mtime < cutoff:
            p.unlink(missing_ok=True)
            deleted += 1
    return deleted


def run_batch_pipeline(
    config: AppConfig,
    *,
    allow_unenrolled: bool = False,
    keep_audio: bool = False,
    audio_only: bool = False,
    build_reels: bool = True,
    max_reel_minutes: float = 20.0,
    vad: SileroVAD | None = None,
    embedder: EmbeddingBackend | None = None,
    transcriber: TranscriberBackend | None = None,
) -> PipelineRunSummary:
    """Process all pending inbox audio chunks end-to-end."""
    config.ensure_dirs()
    store = SpeechStore(config.db_path)
    summary = PipelineRunSummary()

    # Load voiceprint (fail-closed by default unless explicitly overridden)
    profile: VoiceprintProfile | None = None
    if config.voiceprint_path.exists():
        profile = VoiceprintProfile.load(config.voiceprint_path)
    elif config.require_voiceprint and not allow_unenrolled:
        raise RuntimeError(
            "No enrolled voiceprint found at "
            f"{config.voiceprint_path}. Run `speech-improver enroll` first so only your "
            "voice is analyzed (or pass --allow-unenrolled for solo testing)."
        )

    all_chunks = discover_inbox_chunks(
        config.inbox_dir,
        phone_clock_offset_ms=config.phone_clock_offset_ms,
    )
    summary.chunks_discovered = len(all_chunks)
    if not all_chunks:
        purge_expired_archive(config)
        return summary

    # Filter out chunks already committed cleanly (excludes 'failed' so transient failures retry)
    pending: list[AudioChunkMeta] = []
    for chunk in all_chunks:
        chunk_key = chunk.path.name
        if store.has_chunk(chunk_key):
            summary.chunks_skipped_already_done += 1
            if _handle_post_commit_audio(chunk.path, config, store, chunk_key, keep_audio):
                summary.raw_audio_deleted += 1
            continue
        pending.append(chunk)

    if not pending:
        purge_expired_archive(config)
        return summary

    # Pre-check SNR & isolate decode errors BEFORE deduplication so broken files never claim windows
    snr_by_path: dict[Path, float] = {}
    valid_pending: list[AudioChunkMeta] = []

    for chunk in pending:
        try:
            pcm = load_audio_mono_16k(chunk.path, sample_rate=config.sample_rate)
            snr_by_path[chunk.path] = estimate_snr_db(pcm, sample_rate=config.sample_rate) if pcm.size > 0 else 0.0
            valid_pending.append(chunk)
        except Exception as exc:
            logger.error("Decode failed for %s: %s", chunk.path.name, exc)
            store.record_chunk_and_utterances(
                chunk_key=chunk.path.name,
                filename=chunk.path.name,
                source=chunk.source,
                start_ms=chunk.start_ms,
                end_ms=chunk.end_ms,
                duration_sec=chunk.duration_sec,
                snr_db=0.0,
                status="failed",
                superseded_by=None,
                max_speaker_sim=None,
                utterances=[],
            )
            summary.chunks_failed += 1
            # Fail-safe: leave failed chunk intact in inbox for retry

    if not valid_pending:
        purge_expired_archive(config)
        return summary

    # Seed cross-batch deduplication with already-committed windows from SQLite
    min_start = min(c.start_ms for c in valid_pending)
    max_end = max(c.end_ms for c in valid_pending)
    preclaimed = store.get_committed_windows(min_start, max_end)

    decisions: list[ChunkDedupDecision] = deduplicate_chunks(
        valid_pending,
        snr_fn=lambda c: snr_by_path.get(c.path, 0.0),
        overlap_ratio_threshold=config.dedup_overlap_ratio,
        mac_snr_bonus_db=config.dedup_mac_snr_bonus_db,
        min_uncovered_ms=config.dedup_min_uncovered_ms,
        same_device_overlap_threshold=config.dedup_same_device_ratio,
        preclaimed_windows=preclaimed,
    )

    keep_decisions = [d for d in decisions if d.keep]
    drop_decisions = [d for d in decisions if not d.keep]

    # Lazy-init heavy models only if at least one chunk survived deduplication
    if keep_decisions:
        if vad is None:
            vad = SileroVAD.from_models_dir(
                config.models_dir,
                sample_rate=config.sample_rate,
                threshold=config.vad_threshold,
                min_silence_duration=config.vad_min_silence_sec,
                min_speech_duration=config.vad_min_speech_sec,
                max_speech_duration=config.vad_max_chunk_sec,
            )
        if profile is not None and embedder is None:
            embedder = WeSpeakerEmbedder.from_models_dir(config.models_dir)
        if not audio_only and transcriber is None:
            transcriber = create_transcriber(config)

    max_reel_samples = int(max_reel_minutes * 60 * config.sample_rate)
    reels_by_date: dict[str, list[tuple[int, int, str, float, str, np.ndarray]]] = {}
    reel_samples_by_date: dict[str, int] = {}
    failed_chunk_keys: set[str] = set()
    # Track chunks whose raw audio cleanup waits until daily reels are written safely
    deferred_cleanup: list[tuple[Path, str, list[str]]] = []

    # Step A: Process all winning (keep=True) chunks FIRST
    for dec in keep_decisions:
        chunk = dec.chunk
        chunk_key = chunk.path.name

        try:
            pcm_full = load_audio_mono_16k(chunk.path, sample_rate=config.sample_rate)
            if pcm_full.size == 0:
                store.record_chunk_and_utterances(
                    chunk_key=chunk_key,
                    filename=chunk.path.name,
                    source=chunk.source,
                    start_ms=chunk.start_ms,
                    end_ms=chunk.end_ms,
                    duration_sec=chunk.duration_sec,
                    snr_db=dec.snr_db,
                    status="rejected_no_speech",
                    superseded_by=dec.superseded_by,
                    max_speaker_sim=None,
                    utterances=[],
                )
                summary.chunks_rejected_no_speech += 1
                if _handle_post_commit_audio(chunk.path, config, store, chunk_key, keep_audio):
                    summary.raw_audio_deleted += 1
                continue

            utterances: list[UtteranceRecord] = []
            max_sim_seen: float | None = None
            had_any_speech = False
            had_verified_user_span = False
            chunk_reel_dates: list[str] = []
            threshold = (
                config.phone_similarity_threshold
                if chunk.source == "phone"
                else config.mac_similarity_threshold
            )

            for iv_start_ms, iv_end_ms in dec.active_intervals:
                iv_audio, iv_base_ms = _slice_audio_by_utc_interval(
                    pcm_full, chunk, iv_start_ms, iv_end_ms, config.sample_rate
                )
                if iv_audio.size < int(config.vad_min_speech_sec * config.sample_rate):
                    continue

                assert vad is not None
                vad_segments: list[SpeechSegment] = vad.segment_audio(iv_audio)
                if not vad_segments:
                    continue
                had_any_speech = True

                for seg in vad_segments:
                    seg_utc_start = iv_base_ms + seg.start_ms
                    if profile is not None and embedder is not None:
                        spans, seg_max_sim = verify_user_spans(
                            seg.samples,
                            profile=profile,
                            embedder=embedder,
                            threshold=threshold,
                            source=chunk.source,
                            sample_rate=config.sample_rate,
                            window_sec=config.sv_window_sec,
                            hop_sec=config.sv_hop_sec,
                            min_segment_sec=config.sv_min_segment_sec,
                        )
                        if max_sim_seen is None or seg_max_sim > max_sim_seen:
                            max_sim_seen = seg_max_sim
                    else:
                        spans = [
                            VerifiedSpan(
                                start_sample=0,
                                end_sample=seg.samples.size,
                                similarity=1.0,
                                samples=seg.samples,
                            )
                        ]
                        max_sim_seen = 1.0

                    if spans:
                        had_verified_user_span = True

                    for span in spans:
                        span_start_ms = seg_utc_start + int(
                            round((span.start_sample / config.sample_rate) * 1000)
                        )
                        span_end_ms = seg_utc_start + int(
                            round((span.end_sample / config.sample_rate) * 1000)
                        )
                        local_date = local_date_from_epoch_ms(span_start_ms, tz_name=config.timezone)

                        if audio_only:
                            metrics = analyze_utterance(
                                text="",
                                words=[],
                                audio=span.samples,
                                sample_rate=config.sample_rate,
                            )
                            utterances.append(
                                UtteranceRecord(
                                    chunk_key=chunk_key,
                                    source=chunk.source,
                                    start_ms=span_start_ms,
                                    end_ms=span_end_ms,
                                    local_date=local_date,
                                    duration_sec=metrics.duration_sec,
                                    speech_sec=metrics.speech_sec,
                                    speaker_similarity=round(span.similarity, 4),
                                    language=config.whisper_language or "en",
                                    text="[audio-only verified clip]",
                                    words_json="[]",
                                    word_count=0,
                                    wpm=0.0,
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
                                    avg_sentence_words=0.0,
                                    snr_db=metrics.snr_db,
                                    energy_dropoff_ratio=metrics.energy_dropoff_ratio,
                                )
                            )
                            if build_reels and reel_samples_by_date.get(local_date, 0) < max_reel_samples:
                                reels_by_date.setdefault(local_date, []).append(
                                    (span_start_ms, span_end_ms, chunk.source, span.similarity, "", span.samples)
                                )
                                reel_samples_by_date[local_date] = reel_samples_by_date.get(local_date, 0) + span.samples.size
                                chunk_reel_dates.append(local_date)
                            continue

                        assert transcriber is not None
                        tr = transcriber.transcribe(span.samples, sample_rate=config.sample_rate)
                        if not tr.text.strip():
                            continue

                        metrics = analyze_utterance(
                            text=tr.text,
                            words=tr.words,
                            audio=span.samples,
                            sample_rate=config.sample_rate,
                        )
                        words_payload = [
                            {
                                "word": w.word,
                                "start": round(w.start, 3),
                                "end": round(w.end, 3),
                                "prob": round(w.probability, 3),
                            }
                            for w in tr.words
                        ]
                        utterances.append(
                            UtteranceRecord(
                                chunk_key=chunk_key,
                                source=chunk.source,
                                start_ms=span_start_ms,
                                end_ms=span_end_ms,
                                local_date=local_date,
                                duration_sec=metrics.duration_sec,
                                speech_sec=metrics.speech_sec,
                                speaker_similarity=round(span.similarity, 4),
                                language=tr.language,
                                text=tr.text,
                                words_json=json.dumps(words_payload),
                                word_count=metrics.word_count,
                                wpm=metrics.wpm,
                                pause_count=metrics.pause_count,
                                long_pause_count=metrics.long_pause_count,
                                avg_pause_sec=metrics.avg_pause_sec,
                                filler_count=metrics.filler_count,
                                fillers_per_min=metrics.fillers_per_min,
                                filler_breakdown_json=json.dumps(metrics.filler_breakdown),
                                hedge_count=metrics.hedge_count,
                                hedges_per_min=metrics.hedges_per_min,
                                hedge_breakdown_json=json.dumps(metrics.hedge_breakdown),
                                repetition_count=metrics.repetition_count,
                                avg_sentence_words=metrics.avg_sentence_words,
                                snr_db=metrics.snr_db,
                                energy_dropoff_ratio=metrics.energy_dropoff_ratio,
                            )
                        )
                        if build_reels and reel_samples_by_date.get(local_date, 0) < max_reel_samples:
                            reels_by_date.setdefault(local_date, []).append(
                                (span_start_ms, span_end_ms, chunk.source, span.similarity, tr.text, span.samples)
                            )
                            reel_samples_by_date[local_date] = reel_samples_by_date.get(local_date, 0) + span.samples.size
                            chunk_reel_dates.append(local_date)

            if not had_any_speech:
                final_status = "rejected_no_speech"
                summary.chunks_rejected_no_speech += 1
            elif not had_verified_user_span and profile is not None:
                final_status = "rejected_other_speaker"
                summary.chunks_rejected_other_speaker += 1
            elif not utterances:
                final_status = "rejected_no_speech"
                summary.chunks_rejected_no_speech += 1
            else:
                final_status = dec.reason
                summary.chunks_processed += 1
                summary.utterances_created += len(utterances)

            store.record_chunk_and_utterances(
                chunk_key=chunk_key,
                filename=chunk.path.name,
                source=chunk.source,
                start_ms=chunk.start_ms,
                end_ms=chunk.end_ms,
                duration_sec=chunk.duration_sec,
                snr_db=dec.snr_db,
                status=final_status,
                superseded_by=dec.superseded_by,
                max_speaker_sim=round(max_sim_seen, 4) if max_sim_seen is not None else None,
                utterances=utterances,
                active_intervals=dec.active_intervals if utterances else [],
            )

            if chunk_reel_dates:
                deferred_cleanup.append((chunk.path, chunk_key, chunk_reel_dates))
            else:
                if _handle_post_commit_audio(chunk.path, config, store, chunk_key, keep_audio):
                    summary.raw_audio_deleted += 1

        except Exception as exc:
            logger.exception("Error processing chunk %s: %s", chunk_key, exc)
            failed_chunk_keys.add(chunk_key)
            summary.chunks_failed += 1
            # Fail-safe: leave raw audio intact in inbox so nothing is lost

    # Step B: Build/update daily verified multimodal audio reels BEFORE deleting contributing raw chunks
    failed_reel_dates: set[str] = set()
    if build_reels and reels_by_date:
        reels_dir = config.data_dir / "reels"
        for local_date, spans in sorted(reels_by_date.items()):
            try:
                reel = _append_to_daily_reel(
                    reels_dir,
                    local_date,
                    spans,
                    sample_rate=config.sample_rate,
                    max_reel_minutes=max_reel_minutes,
                )
                if reel is not None:
                    summary.reels_updated.append(str(reel))
            except Exception as exc:
                logger.exception("Failed updating daily reel for %s: %s", local_date, exc)
                failed_reel_dates.add(local_date)

    # Clean up contributing chunks whose reels succeeded; mark failed-reel chunks for retry
    for chunk_path, chunk_key, dates in deferred_cleanup:
        if any(d in failed_reel_dates for d in dates):
            store.mark_chunk_status(chunk_key, "failed")
            failed_chunk_keys.add(chunk_key)
            summary.chunks_failed += 1
            continue
        if _handle_post_commit_audio(chunk_path, config, store, chunk_key, keep_audio):
            summary.raw_audio_deleted += 1

    # Step C: Commit & clean up dropped-overlap chunks ONLY if ALL overlapping winners succeeded
    for dec in drop_decisions:
        chunk = dec.chunk
        chunk_key = chunk.path.name
        superseded_keys = dec.superseded_by_keys or ([dec.superseded_by] if dec.superseded_by else [])
        if any(k in failed_chunk_keys for k in superseded_keys):
            logger.warning(
                "Deferring drop of %s because an overlapping winning chunk failed this run",
                chunk_key,
            )
            continue

        store.record_chunk_and_utterances(
            chunk_key=chunk_key,
            filename=chunk.path.name,
            source=chunk.source,
            start_ms=chunk.start_ms,
            end_ms=chunk.end_ms,
            duration_sec=chunk.duration_sec,
            snr_db=dec.snr_db,
            status=dec.reason,
            superseded_by=dec.superseded_by,
            max_speaker_sim=None,
            utterances=[],
        )
        summary.chunks_dropped_overlap += 1
        if _handle_post_commit_audio(chunk.path, config, store, chunk_key, keep_audio):
            summary.raw_audio_deleted += 1

    purge_expired_archive(config)
    return summary
