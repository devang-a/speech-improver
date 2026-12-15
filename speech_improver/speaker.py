"""Personal voiceprint enrollment and speaker verification via WeSpeaker CAM++ LM.

Design goals:
- Lightweight ONNX runtime via sherpa-onnx (~29 MB model, zero PyTorch needed).
- Supports multi-sample enrollment across both Mac and Phone (pocket audio has
  different spectral coloration than a desk mic, so storing per-source centroids
  plus a bank of clean reference embeddings improves pocket recall without hurting
  rejection of other people).
- Sliding-window verification on long speech segments so if someone else starts
  speaking in the middle of a chunk, only your windows are kept.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np

from speech_improver.models import WESPEAKER_CAMPP_SPEC, ensure_model


class EmbeddingBackend(Protocol):
    """Protocol for computing L2-normalized speaker embeddings (easy to mock in tests)."""

    def embed(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        ...


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12 or not np.isfinite(norm):
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = l2_normalize(a)
    nb = l2_normalize(b)
    if na.size == 0 or na.size != nb.size:
        return 0.0
    score = float(np.dot(na, nb))
    if not np.isfinite(score):
        return 0.0
    return max(-1.0, min(1.0, score))


class WeSpeakerEmbedder:
    """ONNX WeSpeaker CAM++ LM speaker embedding extractor via sherpa-onnx."""

    def __init__(self, model_path: Path, num_threads: int = 2) -> None:
        import sherpa_onnx

        self.model_path = Path(model_path)
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self.model_path),
            num_threads=int(num_threads),
            debug=False,
            provider="cpu",
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.dim = int(self._extractor.dim)

    @classmethod
    def from_models_dir(cls, models_dir: Path, num_threads: int = 2) -> "WeSpeakerEmbedder":
        path = ensure_model(models_dir, WESPEAKER_CAMPP_SPEC)
        return cls(model_path=path, num_threads=num_threads)

    def embed(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return np.zeros(self.dim, dtype=np.float32)
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate=int(sample_rate), waveform=arr)
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            return np.zeros(self.dim, dtype=np.float32)
        raw = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        return l2_normalize(raw)


@dataclass
class VoiceprintProfile:
    """Enrolled personal voiceprint supporting Mac + optional Phone acoustic profiles."""

    owner: str
    model_name: str
    created_at_utc: str
    updated_at_utc: str
    global_centroid: list[float]
    source_centroids: dict[str, list[float]] = field(default_factory=dict)
    reference_embeddings: list[dict[str, object]] = field(default_factory=list)

    MAX_REFERENCES_PER_SOURCE = 12

    def score(self, embedding: np.ndarray, source: str = "mac") -> float:
        """Compute similarity score in [-1, 1] against the user's voiceprint.

        Combines global/source centroid similarity (robust against noise) with
        top-reference similarity (handles subtle vocal tone/mic variations).
        """
        emb = l2_normalize(embedding)
        if emb.size == 0 or float(np.linalg.norm(emb)) == 0.0:
            return 0.0

        src_key = source.lower()
        centroid_vec = np.asarray(
            self.source_centroids.get(src_key, self.global_centroid),
            dtype=np.float32,
        )
        centroid_sim = cosine_similarity(emb, centroid_vec)

        global_sim = cosine_similarity(emb, np.asarray(self.global_centroid, dtype=np.float32))
        best_centroid = max(centroid_sim, global_sim)

        if not self.reference_embeddings:
            return best_centroid

        ref_sims = [
            cosine_similarity(emb, np.asarray(item["vector"], dtype=np.float32))
            for item in self.reference_embeddings
            if isinstance(item.get("vector"), list)
        ]
        if not ref_sims:
            return best_centroid

        ref_sims.sort(reverse=True)
        top_k = ref_sims[: min(3, len(ref_sims))]
        top_ref_mean = sum(top_k) / len(top_k)

        return float(0.65 * best_centroid + 0.35 * top_ref_mean)

    def add_embeddings(self, embeddings: list[np.ndarray], source: str = "mac") -> None:
        """Add new enrollment embeddings (capped per source so adding phone never evicts mac)."""
        src_key = source.lower()
        now = datetime.now(timezone.utc).isoformat()
        for emb in embeddings:
            arr = np.asarray(emb, dtype=np.float32).reshape(-1)
            if arr.size == 0 or not np.all(np.isfinite(arr)):
                continue
            normed = l2_normalize(arr)
            if normed.size > 0 and float(np.linalg.norm(normed)) > 0.5:
                self.reference_embeddings.append(
                    {"source": src_key, "added_at_utc": now, "vector": normed.tolist()}
                )

        # Cap per source so appending phone samples never evicts mac references
        by_src: dict[str, list[dict[str, object]]] = {}
        for item in self.reference_embeddings:
            s = str(item.get("source", "mac")).lower()
            by_src.setdefault(s, []).append(item)
        trimmed: list[dict[str, object]] = []
        for items in by_src.values():
            trimmed.extend(items[-self.MAX_REFERENCES_PER_SOURCE :])
        self.reference_embeddings = trimmed

        self._recompute_centroids()
        self.updated_at_utc = now

    def _recompute_centroids(self) -> None:
        all_vecs = [
            np.asarray(item["vector"], dtype=np.float32)
            for item in self.reference_embeddings
            if isinstance(item.get("vector"), list)
        ]
        if all_vecs:
            self.global_centroid = l2_normalize(np.mean(all_vecs, axis=0)).tolist()

        by_src: dict[str, list[np.ndarray]] = {}
        for item in self.reference_embeddings:
            s = str(item.get("source", "mac")).lower()
            v = item.get("vector")
            if isinstance(v, list):
                by_src.setdefault(s, []).append(np.asarray(v, dtype=np.float32))
        self.source_centroids = {
            s: l2_normalize(np.mean(vecs, axis=0)).tolist() for s, vecs in by_src.items() if vecs
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "owner": self.owner,
            "model_name": self.model_name,
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
            "global_centroid": self.global_centroid,
            "source_centroids": self.source_centroids,
            "reference_embeddings": self.reference_embeddings,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "VoiceprintProfile":
        data = json.loads(path.read_text(encoding="utf-8"))
        centroid = list(data.get("global_centroid") or [])
        c_arr = np.asarray(centroid, dtype=np.float32)
        if c_arr.size == 0 or not np.all(np.isfinite(c_arr)) or float(np.linalg.norm(c_arr)) < 1e-6:
            raise ValueError(f"Corrupt or empty voiceprint centroid in {path}")
        return cls(
            owner=str(data.get("owner", "me")),
            model_name=str(data.get("model_name", "wespeaker_campp_lm")),
            created_at_utc=str(data.get("created_at_utc", "")),
            updated_at_utc=str(data.get("updated_at_utc", "")),
            global_centroid=centroid,
            source_centroids={k: list(v) for k, v in data.get("source_centroids", {}).items()},
            reference_embeddings=list(data.get("reference_embeddings", [])),
        )

    @classmethod
    def create_new(
        cls,
        embeddings: list[np.ndarray],
        source: str = "mac",
        owner: str = "me",
        model_name: str = "wespeaker_campp_lm",
    ) -> "VoiceprintProfile":
        valid: list[np.ndarray] = []
        for e in embeddings:
            arr = np.asarray(e, dtype=np.float32).reshape(-1)
            if arr.size == 0 or not np.all(np.isfinite(arr)):
                continue
            normed = l2_normalize(arr)
            if float(np.linalg.norm(normed)) > 0.5:
                valid.append(normed)
        if not valid:
            raise ValueError("Cannot create voiceprint from zero valid speech embeddings.")
        now = datetime.now(timezone.utc).isoformat()
        profile = cls(
            owner=owner,
            model_name=model_name,
            created_at_utc=now,
            updated_at_utc=now,
            global_centroid=[],
            source_centroids={},
            reference_embeddings=[],
        )
        profile.add_embeddings(valid, source=source)
        return profile


@dataclass(frozen=True)
class VerifiedSpan:
    """A time span inside an audio buffer verified to belong to the enrolled user."""

    start_sample: int
    end_sample: int
    similarity: float
    samples: np.ndarray


def extract_enrollment_embeddings(
    audio: np.ndarray,
    embedder: EmbeddingBackend,
    sample_rate: int = 16000,
    window_sec: float = 3.5,
    hop_sec: float = 2.0,
    min_window_sec: float = 1.2,
) -> list[np.ndarray]:
    """Slice clean enrollment audio into overlapping windows and extract embeddings."""
    arr = np.asarray(audio, dtype=np.float32)
    win = int(window_sec * sample_rate)
    hop = max(1, int(hop_sec * sample_rate))
    min_len = int(min_window_sec * sample_rate)

    if arr.size < min_len:
        return []
    if arr.size <= win:
        emb = embedder.embed(arr, sample_rate=sample_rate)
        return [emb] if float(np.linalg.norm(emb)) > 1e-6 else []

    out: list[np.ndarray] = []
    pos = 0
    while pos < arr.size:
        end = min(arr.size, pos + win)
        if end - pos >= min_len:
            emb = embedder.embed(arr[pos:end], sample_rate=sample_rate)
            if float(np.linalg.norm(emb)) > 1e-6:
                out.append(emb)
        if end >= arr.size:
            break
        pos += hop
    return out


def verify_user_spans(
    audio: np.ndarray,
    profile: VoiceprintProfile,
    embedder: EmbeddingBackend,
    threshold: float,
    source: str = "mac",
    sample_rate: int = 16000,
    window_sec: float = 4.0,
    hop_sec: float = 2.0,
    min_segment_sec: float = 0.8,
) -> tuple[list[VerifiedSpan], float]:
    """Verify whether an audio segment contains the enrolled speaker.

    - For short segments (<= window_sec * 1.4), scores the entire segment once.
    - For longer segments, scores overlapping windows so other speakers speaking
      before/after the user inside the same chunk are cleanly excluded.

    Returns (verified_spans, max_similarity_seen).
    """
    arr = np.asarray(audio, dtype=np.float32)
    min_len = int(min_segment_sec * sample_rate)
    if arr.size < min_len:
        return [], 0.0

    win = int(window_sec * sample_rate)
    hop = max(1, int(hop_sec * sample_rate))

    if arr.size <= int(win * 1.4):
        emb = embedder.embed(arr, sample_rate=sample_rate)
        sim = profile.score(emb, source=source)
        if sim >= threshold:
            return [VerifiedSpan(0, arr.size, sim, arr.copy())], sim
        return [], sim

    # Sliding window over longer multi-speaker segments
    passed: list[tuple[int, int, float]] = []
    max_sim = -1.0
    pos = 0
    while pos < arr.size:
        end = min(arr.size, pos + win)
        if end - pos < min_len:
            break
        emb = embedder.embed(arr[pos:end], sample_rate=sample_rate)
        sim = profile.score(emb, source=source)
        if sim > max_sim:
            max_sim = sim
        if sim >= threshold:
            passed.append((pos, end, sim))
        if end >= arr.size:
            break
        pos += hop

    if not passed:
        return [], max(0.0, max_sim)

    # Merge contiguous/overlapping verified windows into clean spans
    merged: list[VerifiedSpan] = []
    cur_s, cur_e, scores = passed[0][0], passed[0][1], [passed[0][2]]
    for s, e, sc in passed[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
            scores.append(sc)
        else:
            merged.append(
                VerifiedSpan(cur_s, cur_e, sum(scores) / len(scores), arr[cur_s:cur_e].copy())
            )
            cur_s, cur_e, scores = s, e, [sc]
    merged.append(
        VerifiedSpan(cur_s, cur_e, sum(scores) / len(scores), arr[cur_s:cur_e].copy())
    )
    return merged, max(0.0, max_sim)
