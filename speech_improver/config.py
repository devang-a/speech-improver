"""Configuration and filesystem layout for Speech Improver."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Verbatim prompt explicitly nudges Whisper to keep filler words & hesitations
# instead of silently deleting them.
DEFAULT_VERBATIM_PROMPT = (
    "Umm, uh, ah, er, hmm, like, you know, I mean, so, basically, actually, "
    "right, kind of, sort of, literally, yeah."
)


@dataclass
class AppConfig:
    """All runtime paths and tunable thresholds."""

    root_dir: Path = field(default_factory=lambda: _default_root())
    sample_rate: int = 16000

    # Local ASR settings (verbatim — NEVER strips filler words)
    # Default: NVIDIA Parakeet TDT v3 on Apple Silicon MLX (higher accuracy + ~3x faster than Whisper)
    asr_backend: str = "parakeet"  # "parakeet" | "whisper"
    parakeet_model: str = "mlx-community/parakeet-tdt-0.6b-v3"
    whisper_model: str = "mlx-community/whisper-large-v3-turbo"
    whisper_language: str | None = "en"
    verbatim_prompt: str = DEFAULT_VERBATIM_PROMPT
    strip_fillers: bool = False  # Hard invariant: always False for coaching

    # Mac recorder behavior (24/7 uninterrupted by default; WeSpeaker filters non-owner voices)
    skip_when_mac_speaker_playing: bool = False

    # Voiceprint / speaker verification
    require_voiceprint: bool = True
    mac_similarity_threshold: float = 0.56
    phone_similarity_threshold: float = 0.48
    sv_window_sec: float = 4.0
    sv_hop_sec: float = 2.0
    sv_min_segment_sec: float = 0.8

    # VAD settings
    vad_threshold: float = 0.50
    vad_min_silence_sec: float = 0.90
    vad_min_speech_sec: float = 0.35
    vad_max_chunk_sec: float = 45.0
    vad_pre_buffer_sec: float = 0.50

    # Multi-device UTC deduplication (Mac vs Phone)
    dedup_overlap_ratio: float = 0.40
    dedup_mac_snr_bonus_db: float = 6.0
    dedup_min_uncovered_ms: int = 3000
    dedup_same_device_ratio: float = 0.75
    phone_clock_offset_ms: int = 0

    # Privacy & retention (0 = delete raw audio immediately after DB commit)
    retention_hours: float = 0.0

    # Phone sync paths (Nothing CMF Phone / Android 16)
    phone_remote_dir: str = "/sdcard/Documents/SpeechImprover/inbox"
    drivesync_dir: str | None = None
    delete_from_phone_after_sync: bool = True

    # Optional coaching LLM (works fully offline without any key)
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str | None = None

    # Parallel AI Coach routed via Antigravity CLI (`agy`) / Gemini 4 Neon + T3 Code MCP
    ai_coach_enabled: bool = True
    ai_coach_provider: str = "agy"  # "agy" | "ollama" | "off"
    ai_coach_model: str = "gemini-4-neon-medium"
    ai_coach_timeout_sec: int = 120

    # Local display timezone (for daily/weekly rollups)
    timezone: str = "Asia/Kolkata"

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)
        # Hard invariant: never strip filler words
        self.strip_fillers = False

    @property
    def data_dir(self) -> Path:
        return self.root_dir / "data"

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def archive_dir(self) -> Path:
        return self.data_dir / "archive"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def state_dir(self) -> Path:
        return self.data_dir / "state"

    @property
    def models_dir(self) -> Path:
        return self.root_dir / "models"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "speech_improver.db"

    @property
    def voiceprint_path(self) -> Path:
        return self.data_dir / "voiceprint.json"

    @property
    def pause_flag_path(self) -> Path:
        return self.state_dir / "paused"

    @property
    def practice_pause_flag_path(self) -> Path:
        return self.state_dir / "practice_pause"

    @property
    def daemon_status_path(self) -> Path:
        return self.state_dir / "daemon_status.json"

    @property
    def practice_audio_dir(self) -> Path:
        return self.data_dir / "practice_audio"

    @property
    def speaker_memory_path(self) -> Path:
        return self.data_dir / "speaker_memory.json"

    @property
    def config_file_path(self) -> Path:
        return self.data_dir / "config.json"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.inbox_dir,
            self.archive_dir,
            self.reports_dir,
            self.state_dir,
            self.models_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def to_json_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["root_dir"] = str(self.root_dir)
        return raw

    def save(self) -> Path:
        self.ensure_dirs()
        target = self.config_file_path
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_json_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def load(cls, root_dir: Path | None = None) -> "AppConfig":
        base = cls(root_dir=root_dir or _default_root())
        cfg_file = base.config_file_path
        if not cfg_file.exists():
            return base
        data = json.loads(cfg_file.read_text(encoding="utf-8"))
        valid_fields = set(cls.__dataclass_fields__.keys())
        kwargs: dict[str, Any] = {}
        for k, v in data.items():
            if k not in valid_fields:
                continue
            if k == "root_dir":
                kwargs[k] = Path(v)
            else:
                kwargs[k] = v
        # Explicit root_dir argument always takes precedence over file value
        if root_dir is not None:
            kwargs["root_dir"] = root_dir
        # Enforce hard invariant: never strip filler words
        kwargs["strip_fillers"] = False
        return cls(**kwargs)


def _default_root() -> Path:
    env = os.environ.get("SPEECH_IMPROVER_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_PROJECT_ROOT
