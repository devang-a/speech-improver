"""UTC-timestamped audio chunk I/O, ffmpeg conversion, and SNR estimation."""

from __future__ import annotations

import math
import re
import subprocess
import uuid
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SUPPORTED_AUDIO_EXTS = {".m4a", ".wav", ".ogg", ".opus", ".mp3", ".flac", ".aac", ".webm"}

# Primary filename format:
#   <start_epoch_ms>_<end_epoch_ms>_<source>[_<chunk_id>].<ext>
# Example:
#   1797301200000_1797301214500_mac_a1b2c3d4.m4a
_EPOCH_RE = re.compile(
    r"^(?P<start>\d{12,15})_(?P<end>\d{12,15})_(?P<source>[a-zA-Z0-9-]+)(?:_(?P<cid>[a-zA-Z0-9_-]+))?$"
)

# ISO-8601 fallback format:
#   2026-12-15T08-14-02.150Z_2026-12-15T08-14-18.400Z_phone.m4a
_ISO_RE = re.compile(
    r"^(?P<start>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:\.\d+)?Z)_"
    r"(?P<end>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:\.\d+)?Z)_"
    r"(?P<source>[a-zA-Z0-9-]+)(?:_(?P<cid>[a-zA-Z0-9_-]+))?$"
)


@dataclass(frozen=True)
class AudioChunkMeta:
    """Metadata parsed from a UTC-timestamped audio chunk file."""

    path: Path
    start_ms: int
    end_ms: int
    source: str  # "mac" | "phone" | other normalized lowercase label
    chunk_id: str

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    @property
    def duration_sec(self) -> float:
        return self.duration_ms / 1000.0


def format_chunk_filename(
    start_ms: int,
    end_ms: int,
    source: str,
    ext: str = ".m4a",
    chunk_id: str | None = None,
) -> str:
    """Build canonical UTC-timestamped chunk filename."""
    if start_ms < 0 or end_ms < start_ms:
        raise ValueError(f"Invalid chunk timestamps: start_ms={start_ms}, end_ms={end_ms}")
    clean_source = re.sub(r"[^a-z0-9-]", "", source.lower()) or "unknown"
    cid = chunk_id or uuid.uuid4().hex[:8]
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    return f"{int(start_ms)}_{int(end_ms)}_{clean_source}_{cid}{clean_ext}"


def _parse_iso_ms(token: str) -> int:
    # Convert 2026-12-15T08-14-02.150Z -> 2026-12-15T08:14:02.150+00:00
    date_part, time_part = token[:-1].split("T", 1)
    hh, mm, rest = time_part.split("-", 2)
    iso_str = f"{date_part}T{hh}:{mm}:{rest}+00:00"
    dt = datetime.fromisoformat(iso_str).astimezone(timezone.utc)
    return int(round(dt.timestamp() * 1000))


def parse_chunk_meta(path: Path, phone_clock_offset_ms: int = 0) -> AudioChunkMeta | None:
    """Parse UTC timestamp metadata from a chunk filename.

    Returns None if the file is a temporary file (`.tmp`) or not a supported audio format.
    Falls back to file mtime + probed duration if a legacy/manual audio file has no
    timestamped name.
    """
    if not path.is_file():
        return None
    if path.name.startswith(".") or path.suffix.lower() not in SUPPORTED_AUDIO_EXTS:
        return None

    stem = path.stem
    m = _EPOCH_RE.match(stem)
    if m:
        start_ms = int(m.group("start"))
        end_ms = int(m.group("end"))
        source = m.group("source").lower()
        cid = m.group("cid") or stem
    else:
        m_iso = _ISO_RE.match(stem)
        if m_iso:
            start_ms = _parse_iso_ms(m_iso.group("start"))
            end_ms = _parse_iso_ms(m_iso.group("end"))
            source = m_iso.group("source").lower()
            cid = m_iso.group("cid") or stem
        else:
            # Fallback for manually dropped audio files
            dur_ms = probe_duration_ms(path)
            end_ms = int(round(path.stat().st_mtime * 1000))
            start_ms = max(0, end_ms - dur_ms)
            lower = stem.lower()
            source = "phone" if "phone" in lower else "mac"
            cid = stem

    if end_ms < start_ms:
        start_ms, end_ms = end_ms, start_ms

    if source == "phone" and phone_clock_offset_ms:
        start_ms += phone_clock_offset_ms
        end_ms += phone_clock_offset_ms

    return AudioChunkMeta(
        path=path,
        start_ms=start_ms,
        end_ms=end_ms,
        source=source,
        chunk_id=cid,
    )


def discover_inbox_chunks(inbox_dir: Path, phone_clock_offset_ms: int = 0) -> list[AudioChunkMeta]:
    """List all valid, non-temporary audio chunks in inbox sorted by start_ms."""
    if not inbox_dir.exists():
        return []
    chunks: list[AudioChunkMeta] = []
    for p in sorted(inbox_dir.iterdir()):
        if p.name.endswith(".tmp") or p.name.endswith(".part"):
            continue
        meta = parse_chunk_meta(p, phone_clock_offset_ms=phone_clock_offset_ms)
        if meta is not None:
            chunks.append(meta)
    chunks.sort(key=lambda c: (c.start_ms, c.source != "mac", c.path.name))
    return chunks


def probe_duration_ms(path: Path) -> int:
    """Fast duration probe via wave (for .wav) or ffprobe."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0:
                    return int(round((frames / rate) * 1000))
        except Exception:
            pass
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        val = float(proc.stdout.strip())
        if math.isfinite(val) and val >= 0:
            return int(round(val * 1000))
    except Exception:
        pass
    return 0


def load_audio_mono_16k(path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode any supported audio file to mono float32 PCM in [-1.0, 1.0]."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                if wf.getnchannels() == 1 and wf.getframerate() == sample_rate and wf.getsampwidth() == 2:
                    raw = wf.readframes(wf.getnframes())
                    if not raw:
                        return np.zeros(0, dtype=np.float32)
                    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception:
            pass

    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding {path}: {err}")
    if not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return np.clip(audio, -1.0, 1.0)


def save_audio_atomic(
    audio: np.ndarray,
    dest_path: Path,
    sample_rate: int = 16000,
    bitrate: str = "24k",
) -> Path:
    """Write float32 mono PCM atomically (.tmp -> rename) as .m4a (AAC) or .wav."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)

    ext = dest_path.suffix.lower()
    tmp_path = dest_path.with_name(f".{dest_path.name}.tmp")

    try:
        if ext == ".wav":
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm16.tobytes())
        else:
            # Encode compact mono AAC inside M4A (or container inferred from extension)
            fmt_args = ["-f", "ipod"] if ext == ".m4a" else []
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "s16le",
                    "-ar",
                    str(sample_rate),
                    "-ac",
                    "1",
                    "-i",
                    "pipe:0",
                    "-c:a",
                    "aac",
                    "-b:a",
                    bitrate,
                    *fmt_args,
                    str(tmp_path),
                ],
                input=pcm16.tobytes(),
                capture_output=True,
                timeout=60,
                check=False,
            )
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg failed encoding {dest_path}: {err}")
        tmp_path.replace(dest_path)
        return dest_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def estimate_snr_db(audio: np.ndarray, sample_rate: int = 16000) -> float:
    """Estimate speech Signal-to-Noise Ratio (dB) using short-frame RMS percentiles.

    Higher dB = clearer speech over background/pocket rustle.
    Returns 0.0 for empty or near-silent audio.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size < max(160, int(sample_rate * 0.05)):
        return 0.0
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    frame_len = max(160, int(sample_rate * 0.025))  # 25ms frames
    hop = frame_len // 2
    n_frames = 1 + (arr.size - frame_len) // hop
    if n_frames <= 1:
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        return 0.0 if (not math.isfinite(rms) or rms < 1e-4) else 10.0

    # Strided view of overlapping frames
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = arr[idx]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

    signal_rms = float(np.percentile(frame_rms, 92))
    noise_rms = float(np.percentile(frame_rms, 15))

    if not math.isfinite(signal_rms) or not math.isfinite(noise_rms) or signal_rms < 1e-4:
        return 0.0

    noise_floor = max(noise_rms, 1e-5)
    snr = 20.0 * math.log10(signal_rms / noise_floor)
    if not math.isfinite(snr):
        return 0.0
    return float(max(0.0, min(60.0, snr)))
