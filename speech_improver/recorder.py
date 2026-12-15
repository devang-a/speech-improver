"""Lightweight always-on macOS VAD recorder daemon + enrollment recorder.

Resource design:
- Runs ONLY tiny Silero VAD (~2 MB ONNX) on 32ms (512-sample) mono 16kHz frames.
- Writes ZERO bytes during silence.
- Saves compact UTC-timestamped AAC/M4A chunks atomically (.tmp -> rename) on a
  dedicated background writer thread so ffmpeg never stalls audio frame capture.
- Tracks samples fed against wall-clock UTC and automatically flushes + re-anchors
  timestamps across macOS sleep/wake or queue drops (preventing UTC drift).
- Closes the macOS mic stream immediately when paused (orange mic indicator turns off).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from speech_improver.audio_io import format_chunk_filename, save_audio_atomic
from speech_improver.config import AppConfig
from speech_improver.vad import SileroVAD, SpeechSegment

logger = logging.getLogger(__name__)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def cleanup_stale_practice_pause(config: AppConfig) -> bool:
    """Remove a stale practice_pause lock if its owning app process exited unexpectedly.

    If that stale lock also set data/state/paused (`managed_paused_flag=True`),
    cleanly removes `paused` too so the passive daemon resumes.
    Returns True if a live practice session holds the lock.
    """
    flag = config.practice_pause_flag_path
    if not flag.exists():
        return False
    try:
        data = json.loads(flag.read_text(encoding="utf-8"))
        pid = int(data.get("pid", 0))
        managed = bool(data.get("managed_paused_flag", False))
    except Exception:
        pid = 0
        managed = False

    if pid > 0 and _pid_alive(pid):
        return True

    flag.unlink(missing_ok=True)
    if managed and config.pause_flag_path.exists():
        config.pause_flag_path.unlink(missing_ok=True)
    return False


def is_paused(config: AppConfig) -> bool:
    practice_active = cleanup_stale_practice_pause(config)
    return practice_active or config.pause_flag_path.exists()


def set_paused(config: AppConfig, paused: bool) -> None:
    config.ensure_dirs()
    if paused:
        config.pause_flag_path.write_text(f"{int(time.time())}\n", encoding="utf-8")
    else:
        config.pause_flag_path.unlink(missing_ok=True)


_BLOCKED_MIC_KEYWORDS = (
    "airpods",
    "bluetooth",
    "headset",
    "earbuds",
    "buds",
    "beats",
    "sony",
    "bose",
    "iphone",
    "continuity",
    "blackhole",
    "loopback",
    "zoom",
    "teams",
    "virtual",
)

_BUILTIN_MAC_MIC_KEYWORDS = (
    "macbook",
    "built-in",
    "internal microphone",
    "mac mini",
    "mac studio",
    "imac",
)


def find_builtin_mac_mic_device() -> int | None:
    """Strictly find the built-in MacBook/Mac microphone index in sounddevice.

    Fail-closed: never falls back to AirPods, Bluetooth headsets (Sony/CMF Buds/etc.),
    virtual loopback drivers (BlackHole/Zoom), or Continuity iPhone mics.
    """
    import sounddevice as sd

    devices = sd.query_devices()
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        name = str(dev.get("name", "")).lower()
        if any(bad in name for bad in _BLOCKED_MIC_KEYWORDS):
            continue
        if any(good in name for good in _BUILTIN_MAC_MIC_KEYWORDS):
            return idx
    return None


def record_enrollment_audio(
    seconds: float = 20.0,
    sample_rate: int = 16000,
    device: int | str | None = None,
) -> np.ndarray:
    """Record a fixed-duration mono 16kHz clip from the built-in Mac microphone (never AirPods)."""
    import sounddevice as sd

    selected_device = device if device is not None else find_builtin_mac_mic_device()
    if selected_device is None:
        raise RuntimeError(
            "Built-in Mac microphone not found (refusing to record from AirPods/Bluetooth)."
        )
    frames = int(round(seconds * sample_rate))
    buf = sd.rec(
        frames,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=selected_device,
    )
    sd.wait()
    return np.asarray(buf, dtype=np.float32).reshape(-1)


class MacVadRecorder:
    """Background VAD-gated speech chunk recorder for macOS."""

    FRAME_SAMPLES = SileroVAD.WINDOW_SIZE  # 512 samples = 32ms @ 16kHz
    IDLE_RESET_SEC = 20.0  # Reset internal VAD sample counter during prolonged silence
    WALL_DRIFT_RESET_MS = 1500  # Re-anchor stream_origin_ms if sleep/drops skew wall clock > 1.5s

    def __init__(
        self,
        config: AppConfig,
        device: int | str | None = None,
        audio_ext: str = ".m4a",
        source: str = "mac",
    ) -> None:
        self.config = config
        self.device = device
        self.audio_ext = audio_ext
        self.source = source
        self._stop_requested = False
        self._chunks_saved = 0

    def request_stop(self) -> None:
        self._stop_requested = True

    def _save_segment(self, seg: SpeechSegment, stream_origin_ms: int) -> Path | None:
        if seg.duration_sec < max(0.50, self.config.vad_min_speech_sec):
            return None
        start_ms = stream_origin_ms + seg.start_ms
        end_ms = stream_origin_ms + seg.end_ms
        if end_ms <= start_ms:
            end_ms = start_ms + int(round(seg.duration_sec * 1000))
        filename = format_chunk_filename(
            start_ms=start_ms,
            end_ms=end_ms,
            source=self.source,
            ext=self.audio_ext,
        )
        dest = self.config.inbox_dir / filename
        save_audio_atomic(seg.samples, dest, sample_rate=self.config.sample_rate)
        self._chunks_saved += 1
        logger.info(
            "Saved %s chunk %s (%.1fs)",
            self.source,
            dest.name,
            seg.duration_sec,
        )
        return dest

    def run(self, max_seconds: float | None = None) -> int:
        """Run the lightweight VAD capture loop until stopped or max_seconds elapses."""
        import sounddevice as sd

        self.config.ensure_dirs()
        vad = SileroVAD.from_models_dir(
            self.config.models_dir,
            sample_rate=self.config.sample_rate,
            threshold=self.config.vad_threshold,
            min_silence_duration=self.config.vad_min_silence_sec,
            min_speech_duration=self.config.vad_min_speech_sec,
            max_speech_duration=self.config.vad_max_chunk_sec,
        )

        # Install clean signal handlers when running on main thread
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        try:
            signal.signal(signal.SIGINT, lambda *_: self.request_stop())
            signal.signal(signal.SIGTERM, lambda *_: self.request_stop())
        except ValueError:
            pass  # Not on main thread (e.g., tests)

        started_monotonic = time.monotonic()
        logger.info("Mac VAD recorder started (inbox=%s)", self.config.inbox_dir)

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech-writer") as writer_pool:
            def _submit_save(seg: SpeechSegment, origin_ms: int) -> None:
                def _job() -> None:
                    try:
                        self._save_segment(seg, origin_ms)
                    except Exception as exc:
                        logger.error("Failed saving speech chunk: %s", exc)

                writer_pool.submit(_job)

            try:
                while not self._stop_requested:
                    if max_seconds is not None and (time.monotonic() - started_monotonic) >= max_seconds:
                        break

                    if is_paused(self.config):
                        time.sleep(0.35)
                        continue

                    audio_q: queue.Queue[tuple[np.ndarray, int]] = queue.Queue(maxsize=256)
                    overflow_warned = False

                    def _callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
                        nonlocal overflow_warned
                        if status and not overflow_warned:
                            logger.debug("Audio input status: %s", status)
                            overflow_warned = True
                        now_ms = int(round(time.time() * 1000))
                        try:
                            audio_q.put_nowait((indata[:, 0].copy(), now_ms))
                        except queue.Full:
                            pass

                    vad.reset()
                    stream_origin_ms: int | None = None
                    samples_fed = 0
                    last_speech_monotonic = time.monotonic()

                    try:
                        selected_device = (
                            self.device if self.device is not None else find_builtin_mac_mic_device()
                        )
                        if selected_device is None:
                            logger.warning(
                                "Built-in Mac microphone not found (refusing AirPods/Bluetooth); retrying in 2s..."
                            )
                            time.sleep(2.0)
                            continue
                        with sd.InputStream(
                            samplerate=self.config.sample_rate,
                            channels=1,
                            dtype="float32",
                            blocksize=self.FRAME_SAMPLES,
                            device=selected_device,
                            callback=_callback,
                        ):
                            while not self._stop_requested and not is_paused(self.config):
                                if max_seconds is not None and (time.monotonic() - started_monotonic) >= max_seconds:
                                    self._stop_requested = True
                                    break
                                try:
                                    frame, frame_end_ms = audio_q.get(timeout=0.25)
                                except queue.Empty:
                                    continue

                                frame_dur_ms = int(round((frame.size / self.config.sample_rate) * 1000))
                                frame_start_ms = frame_end_ms - frame_dur_ms

                                if stream_origin_ms is None:
                                    stream_origin_ms = frame_start_ms
                                    samples_fed = 0
                                else:
                                    expected_start_ms = stream_origin_ms + int(
                                        round((samples_fed / self.config.sample_rate) * 1000)
                                    )
                                    # Detect macOS sleep/wake or dropped audio frames (>1.5s drift)
                                    if abs(frame_start_ms - expected_start_ms) > self.WALL_DRIFT_RESET_MS:
                                        logger.debug(
                                            "Wall-clock jump detected (%dms); flushing & re-anchoring UTC clock",
                                            frame_start_ms - expected_start_ms,
                                        )
                                        for seg in vad.flush():
                                            _submit_save(seg, stream_origin_ms)
                                        vad.reset()
                                        stream_origin_ms = frame_start_ms
                                        samples_fed = 0
                                        last_speech_monotonic = time.monotonic()

                                segments = vad.accept_frame(frame)
                                samples_fed += int(frame.size)
                                if vad.is_speech_detected() or segments:
                                    last_speech_monotonic = time.monotonic()

                                for seg in segments:
                                    _submit_save(seg, stream_origin_ms)

                                # During long silence, reset VAD sample counter to prevent long-run drift
                                if (
                                    not vad.is_speech_detected()
                                    and (time.monotonic() - last_speech_monotonic) >= self.IDLE_RESET_SEC
                                ):
                                    vad.reset()
                                    stream_origin_ms = None
                                    samples_fed = 0
                                    last_speech_monotonic = time.monotonic()

                            # Flush any in-progress speech when pausing or stopping
                            if stream_origin_ms is not None:
                                for seg in vad.flush():
                                    _submit_save(seg, stream_origin_ms)
                            vad.reset()

                    except Exception as exc:
                        if self._stop_requested:
                            break
                        logger.warning("Audio input stream interrupted (%s); retrying in 2s...", exc)
                        time.sleep(2.0)

            finally:
                try:
                    signal.signal(signal.SIGINT, prev_sigint)
                    signal.signal(signal.SIGTERM, prev_sigterm)
                except ValueError:
                    pass

        logger.info("Mac VAD recorder stopped (%d chunks saved)", self._chunks_saved)
        return self._chunks_saved
