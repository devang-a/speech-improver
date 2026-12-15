"""Silero VAD wrapper via sherpa-onnx for offline segmentation and live capture."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from speech_improver.models import SILERO_VAD_SPEC, ensure_model


@dataclass(frozen=True)
class SpeechSegment:
    """A single speech span inside an audio buffer (sample offsets & float32 PCM)."""

    start_sample: int
    end_sample: int
    samples: np.ndarray
    sample_rate: int = 16000

    @property
    def start_ms(self) -> int:
        return int(round((self.start_sample / self.sample_rate) * 1000))

    @property
    def end_ms(self) -> int:
        return int(round((self.end_sample / self.sample_rate) * 1000))

    @property
    def duration_sec(self) -> float:
        return len(self.samples) / float(self.sample_rate)


class SileroVAD:
    """Lightweight Silero VAD using sherpa-onnx (runs in <1-2% CPU on 16kHz audio)."""

    WINDOW_SIZE = 512  # 32ms @ 16kHz (required by Silero VAD)

    def __init__(
        self,
        model_path: Path,
        sample_rate: int = 16000,
        threshold: float = 0.50,
        min_silence_duration: float = 0.70,
        min_speech_duration: float = 0.30,
        max_speech_duration: float = 30.0,
        buffer_size_in_seconds: float = 60.0,
    ) -> None:
        import sherpa_onnx

        self.sample_rate = sample_rate
        self.model_path = Path(model_path)
        silero_cfg = sherpa_onnx.SileroVadModelConfig(
            model=str(self.model_path),
            threshold=float(threshold),
            min_silence_duration=float(min_silence_duration),
            min_speech_duration=float(min_speech_duration),
            window_size=self.WINDOW_SIZE,
            max_speech_duration=float(max_speech_duration),
        )
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=silero_cfg,
            sample_rate=int(sample_rate),
            num_threads=1,
            provider="cpu",
            debug=False,
        )
        self._vad = sherpa_onnx.VoiceActivityDetector(
            vad_cfg,
            buffer_size_in_seconds=float(buffer_size_in_seconds),
        )

    @classmethod
    def from_models_dir(
        cls,
        models_dir: Path,
        sample_rate: int = 16000,
        threshold: float = 0.50,
        min_silence_duration: float = 0.70,
        min_speech_duration: float = 0.30,
        max_speech_duration: float = 30.0,
    ) -> "SileroVAD":
        path = ensure_model(models_dir, SILERO_VAD_SPEC)
        return cls(
            model_path=path,
            sample_rate=sample_rate,
            threshold=threshold,
            min_silence_duration=min_silence_duration,
            min_speech_duration=min_speech_duration,
            max_speech_duration=max_speech_duration,
            buffer_size_in_seconds=max(60.0, float(max_speech_duration) + 15.0),
        )

    def reset(self) -> None:
        self._vad.reset()

    def is_speech_detected(self) -> bool:
        return bool(self._vad.is_speech_detected())

    def accept_frame(self, frame: np.ndarray) -> list[SpeechSegment]:
        """Feed audio samples (any multiple of 512 or chunk) and pop completed segments."""
        arr = np.asarray(frame, dtype=np.float32)
        if arr.size == 0:
            return []
        self._vad.accept_waveform(arr)
        return self._drain_segments()

    def flush(self) -> list[SpeechSegment]:
        """Flush buffered speech at end-of-stream and return remaining segments."""
        self._vad.flush()
        return self._drain_segments()

    def _drain_segments(self) -> list[SpeechSegment]:
        segments: list[SpeechSegment] = []
        while not self._vad.empty():
            seg = self._vad.front
            samples = np.asarray(seg.samples, dtype=np.float32)
            start = int(seg.start)
            end = start + int(samples.size)
            self._vad.pop()
            if samples.size > 0:
                segments.append(
                    SpeechSegment(
                        start_sample=start,
                        end_sample=end,
                        samples=samples,
                        sample_rate=self.sample_rate,
                    )
                )
        return segments

    def segment_audio(self, audio: np.ndarray) -> list[SpeechSegment]:
        """Run offline Silero VAD across a full 16kHz float32 buffer."""
        self.reset()
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return []

        segments: list[SpeechSegment] = []
        win = self.WINDOW_SIZE
        # Pad tail with zeros so final partial frame is evaluated cleanly
        rem = arr.size % win
        if rem != 0:
            padded = np.concatenate([arr, np.zeros(win - rem, dtype=np.float32)])
        else:
            padded = arr

        for i in range(0, padded.size, win):
            self._vad.accept_waveform(padded[i : i + win])
            segments.extend(self._drain_segments())

        segments.extend(self.flush())
        self.reset()

        # Clamp sample bounds to original audio length
        clamped: list[SpeechSegment] = []
        orig_len = int(arr.size)
        for seg in segments:
            s = max(0, min(orig_len, seg.start_sample))
            e = max(s, min(orig_len, seg.end_sample))
            if e > s:
                clamped.append(
                    SpeechSegment(
                        start_sample=s,
                        end_sample=e,
                        samples=arr[s:e].copy(),
                        sample_rate=self.sample_rate,
                    )
                )
        return clamped
