"""Verbatim local Apple Silicon ASR backends that preserve filler words.

Supported backends:
- `parakeet` (DEFAULT): NVIDIA Parakeet-TDT-0.6b-v3 via `parakeet-mlx` on Apple Silicon
  Metal GPU. Benchmarked ~3x faster than Whisper-turbo with higher accuracy, zero
  silence hallucinations, and full verbatim filler preservation (um/uh/like/basically/you know).
- `whisper` (optional fallback): `mlx-whisper` with a disfluency-preserving `initial_prompt`.

HARD INVARIANT:
  Never strip filler words (`um`, `uh`, `ah`, `like`, `you know`, `basically`, etc.)
  and never run text-polishing post-processors over raw speech transcripts.
"""

from __future__ import annotations

import math
import re
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from speech_improver.config import AppConfig, DEFAULT_VERBATIM_PROMPT

# Classic Whisper silence hallucinations (only rejected when the whole transcript
# matches one of these boilerplate artifacts verbatim).
_KNOWN_HALLUCINATIONS = {
    "thank you.",
    "thank you",
    "thanks for watching.",
    "thanks for watching!",
    "thank you for watching.",
    "thank you for watching!",
    "subscribe",
    "please subscribe.",
    "you",
    "bye.",
    "bye",
    "mbc news",
    "subtitles by the amara.org community",
}

_PUNCT_ONLY_RE = re.compile(r"^[\s.,!?;:\-—'\"()]+$")


@dataclass(frozen=True)
class WordToken:
    word: str
    start: float
    end: float
    probability: float = 1.0


@dataclass(frozen=True)
class TranscriptResult:
    text: str  # Exact raw verbatim transcript (fillers preserved!)
    language: str
    words: list[WordToken] = field(default_factory=list)
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0


class TranscriberBackend(Protocol):
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        ...


def is_likely_hallucination(text: str, no_speech_prob: float = 0.0) -> bool:
    """Detect common Whisper non-speech hallucinations without touching real speech."""
    cleaned = re.sub(r"\s+", " ", text.strip()).lower()
    if not cleaned:
        return True
    if cleaned in {
        "thanks for watching.",
        "thanks for watching!",
        "thank you for watching.",
        "thank you for watching!",
        "subtitles by the amara.org community",
        "mbc news",
    }:
        return True
    if no_speech_prob >= 0.72 and cleaned in _KNOWN_HALLUCINATIONS:
        return True
    return False


def _safe_ts(val: object, fallback: float = 0.0) -> float:
    try:
        f = float(val)  # type: ignore[arg-type]
        return f if math.isfinite(f) else fallback
    except (TypeError, ValueError):
        return fallback


def merge_subword_tokens(raw_tokens: list[tuple[str, object, object]]) -> list[WordToken]:
    """Merge SentencePiece subword tokens (e.g. ' bas', 'ic', 'ally', ',') into WordTokens."""
    merged: list[WordToken] = []
    cur_text = ""
    cur_start = 0.0
    cur_end = 0.0
    last_end = 0.0

    for tok_text, raw_start, raw_end in raw_tokens:
        if not tok_text:
            continue
        stripped = tok_text.strip()
        if not stripped:
            continue

        start = max(0.0, _safe_ts(raw_start, last_end))
        end = max(start, _safe_ts(raw_end, start))

        is_punct_only = bool(_PUNCT_ONLY_RE.match(stripped))
        if not cur_text and is_punct_only:
            # Skip standalone leading punctuation artifacts so they don't skew WPM/pauses
            continue

        is_new_word = tok_text[0].isspace() and not is_punct_only
        if not cur_text:
            cur_text = stripped
            cur_start = start
            cur_end = end
        elif is_new_word:
            merged.append(WordToken(word=cur_text, start=cur_start, end=cur_end))
            last_end = cur_end
            cur_text = stripped
            cur_start = max(last_end, start)
            cur_end = max(cur_start, end)
        else:
            # Continuation subword or trailing punctuation attaches to current word
            cur_text += stripped
            cur_end = max(cur_end, end)

    if cur_text:
        merged.append(WordToken(word=cur_text, start=cur_start, end=cur_end))
    return merged


class ParakeetMlxTranscriber:
    """Apple Silicon Metal-accelerated NVIDIA Parakeet-TDT-v3 verbatim transcriber."""

    def __init__(
        self,
        model_repo: str = "mlx-community/parakeet-tdt-0.6b-v3",
        language: str = "en",
    ) -> None:
        self.model_repo = model_repo
        self.language = language
        self._model = None

    def _get_model(self):
        if self._model is None:
            from parakeet_mlx import from_pretrained

            self._model = from_pretrained(self.model_repo)
        return self._model

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return TranscriptResult(text="", language=self.language)
        if sample_rate != 16000:
            raise ValueError(f"Expected 16000 Hz audio for parakeet-mlx, got {sample_rate}")

        model = self._get_model()
        clean = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).reshape(-1)
        clipped = np.clip(clean, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = Path(tf.name)
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm16.tobytes())

            aligned = model.transcribe(str(tmp_path))
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        raw_text = str(getattr(aligned, "text", "") or "").strip()
        # Merge tokens per sentence so sentence boundaries never glue adjacent words together
        words: list[WordToken] = []
        for sent in getattr(aligned, "sentences", []) or []:
            sent_tokens: list[tuple[str, object, object]] = []
            for tok in getattr(sent, "tokens", []) or []:
                sent_tokens.append(
                    (
                        str(getattr(tok, "text", "")),
                        getattr(tok, "start", 0.0),
                        getattr(tok, "end", 0.0),
                    )
                )
            words.extend(merge_subword_tokens(sent_tokens))

        return TranscriptResult(
            text=raw_text,
            language=self.language,
            words=words,
            avg_logprob=0.0,
            no_speech_prob=0.0,
        )


class MlxWhisperTranscriber:
    """Apple Silicon Metal-accelerated verbatim Whisper transcriber (fallback backend)."""

    def __init__(
        self,
        model_repo: str = "mlx-community/whisper-large-v3-turbo",
        language: str | None = "en",
        verbatim_prompt: str = DEFAULT_VERBATIM_PROMPT,
    ) -> None:
        self.model_repo = model_repo
        self.language = language
        self.verbatim_prompt = verbatim_prompt

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        import mlx_whisper

        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return TranscriptResult(text="", language=self.language or "en")
        if sample_rate != 16000:
            raise ValueError(f"Expected 16000 Hz audio for mlx-whisper, got {sample_rate}")

        decode_opts: dict[str, object] = {}
        if self.language:
            decode_opts["language"] = self.language

        result = mlx_whisper.transcribe(
            arr,
            path_or_hf_repo=self.model_repo,
            initial_prompt=self.verbatim_prompt,
            word_timestamps=True,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.60,
            hallucination_silence_threshold=1.5,
            verbose=False,
            **decode_opts,
        )

        raw_text = str(result.get("text", "")).strip()
        detected_lang = str(result.get("language", self.language or "en"))
        segments = result.get("segments") or []

        words: list[WordToken] = []
        logprobs: list[float] = []
        no_speech_probs: list[float] = []

        for seg in segments:
            if not isinstance(seg, dict):
                continue
            if "avg_logprob" in seg:
                try:
                    logprobs.append(float(seg["avg_logprob"]))
                except (TypeError, ValueError):
                    pass
            if "no_speech_prob" in seg:
                try:
                    no_speech_probs.append(float(seg["no_speech_prob"]))
                except (TypeError, ValueError):
                    pass
            for w in seg.get("words") or []:
                if not isinstance(w, dict):
                    continue
                token = str(w.get("word", "")).strip()
                if not token:
                    continue
                words.append(
                    WordToken(
                        word=token,
                        start=float(w.get("start", 0.0)),
                        end=float(w.get("end", 0.0)),
                        probability=float(w.get("probability", 1.0)),
                    )
                )

        avg_lp = sum(logprobs) / len(logprobs) if logprobs else 0.0
        avg_nsp = sum(no_speech_probs) / len(no_speech_probs) if no_speech_probs else 0.0

        if is_likely_hallucination(raw_text, no_speech_prob=avg_nsp):
            return TranscriptResult(
                text="",
                language=detected_lang,
                words=[],
                avg_logprob=avg_lp,
                no_speech_prob=avg_nsp,
            )

        return TranscriptResult(
            text=raw_text,
            language=detected_lang,
            words=words,
            avg_logprob=avg_lp,
            no_speech_prob=avg_nsp,
        )


def create_transcriber(config: AppConfig) -> TranscriberBackend:
    """Instantiate the configured local verbatim ASR backend."""
    backend = (config.asr_backend or "parakeet").strip().lower()
    if backend == "parakeet":
        return ParakeetMlxTranscriber(
            model_repo=config.parakeet_model,
            language=config.whisper_language or "en",
        )
    if backend == "whisper":
        return MlxWhisperTranscriber(
            model_repo=config.whisper_model,
            language=config.whisper_language,
            verbatim_prompt=config.verbatim_prompt,
        )
    raise ValueError(f"Unknown asr_backend {config.asr_backend!r}; expected 'parakeet' or 'whisper'.")
