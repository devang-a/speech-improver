"""Download and verify local ONNX models (Silero VAD + WeSpeaker CAM++ LM)."""

from __future__ import annotations

import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    name: str
    filename: str
    url: str
    min_bytes: int
    description: str


SILERO_VAD_SPEC = ModelSpec(
    name="silero_vad",
    filename="silero_vad.onnx",
    url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    min_bytes=500_000,
    description="Silero VAD ONNX (~2 MB) for ultra-low-CPU speech detection",
)

WESPEAKER_CAMPP_SPEC = ModelSpec(
    name="wespeaker_campp_lm",
    filename="wespeaker_en_voxceleb_CAM++_LM.onnx",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-recongition-models/wespeaker_en_voxceleb_CAM%2B%2B_LM.onnx"
    ),
    min_bytes=15_000_000,
    description="WeSpeaker VoxCeleb English CAM++ LM (~29 MB) for personal voiceprint verification",
)

ALL_ONNX_MODELS = (SILERO_VAD_SPEC, WESPEAKER_CAMPP_SPEC)


def model_path(models_dir: Path, spec: ModelSpec) -> Path:
    return models_dir / spec.filename


def is_model_ready(models_dir: Path, spec: ModelSpec) -> bool:
    path = model_path(models_dir, spec)
    return path.is_file() and path.stat().st_size >= spec.min_bytes


def ensure_model(models_dir: Path, spec: ModelSpec, force: bool = False) -> Path:
    """Ensure an ONNX model exists locally, downloading atomically if missing."""
    models_dir.mkdir(parents=True, exist_ok=True)
    target = model_path(models_dir, spec)
    if not force and is_model_ready(models_dir, spec):
        return target

    tmp = target.with_suffix(target.suffix + ".download")
    req = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "speech-improver/0.1 (+local-first)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 256)
        size = tmp.stat().st_size
        if size < spec.min_bytes:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded {spec.filename} is unexpectedly small ({size} bytes < {spec.min_bytes})."
            )
        tmp.replace(target)
        return target
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def ensure_all_onnx_models(models_dir: Path, force: bool = False) -> dict[str, Path]:
    return {spec.name: ensure_model(models_dir, spec, force=force) for spec in ALL_ONNX_MODELS}
