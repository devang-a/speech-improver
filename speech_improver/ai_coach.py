"""Gemini 4 Neon AI Coach + Longitudinal Speaker Memory (parallel to deterministic baseline).

Routes structured coaching and tailored drill generation through Google Antigravity CLI (`agy`)
targeting Gemini 4 Neon (`gemini-4-neon-medium` / `gemini-4-neon-high`) with strict JSON Schema
validation, while maintaining a persistent longitudinal speaker memory (`data/speaker_memory.json`)
that adapts over time as more speech is captured.

Hard invariants preserved:
- Verbatim transcripts are NEVER modified or stripped of filler words.
- Raw audio files are never uploaded without explicit user opt-in; default coaching uses
  verbatim transcripts + objective acoustic metrics + longitudinal speaker memory.
- All failures degrade cleanly back to the instant deterministic baseline.
"""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from speech_improver.coach import _aggregate_utterances
from speech_improver.config import AppConfig
from speech_improver.storage import SpeechStore

logger = logging.getLogger(__name__)

_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,80}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class AICoachError(RuntimeError):
    """Raised when the AI coaching backend is unavailable or returns invalid output."""


SESSION_COACH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score_label": {"type": "string"},
        "executive_summary": {"type": "string"},
        "diagnosis": {
            "type": "object",
            "properties": {
                "structure": {"type": "string"},
                "delivery": {"type": "string"},
                "clarity": {"type": "string"},
                "hidden_pattern": {"type": "string"},
            },
            "required": ["structure", "delivery", "clarity", "hidden_pattern"],
        },
        "wins": {"type": "array", "items": {"type": "string"}},
        "fixes": {"type": "array", "items": {"type": "string"}},
        "rewrites": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "before": {"type": "string"},
                    "after": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["before", "after", "why"],
            },
        },
        "next_drill_tip": {"type": "string"},
        "tailored_next_drill": {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "focus_key": {"type": "string"},
                "title": {"type": "string"},
                "goal": {"type": "string"},
                "target_minutes": {"type": "number"},
                "watchlist": {"type": "array", "items": {"type": "string"}},
                "cues": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"},
            },
            "required": ["category", "focus_key", "title", "goal", "target_minutes", "watchlist", "cues", "reason"],
        },
        "memory_updates": {
            "type": "object",
            "properties": {
                "new_patterns": {"type": "array", "items": {"type": "string"}},
                "new_strengths": {"type": "array", "items": {"type": "string"}},
                "topics_discussed": {"type": "array", "items": {"type": "string"}},
                "priority_habit": {"type": "string"},
            },
            "required": ["new_patterns", "new_strengths", "topics_discussed", "priority_habit"],
        },
    },
    "required": [
        "score_label",
        "executive_summary",
        "diagnosis",
        "wins",
        "fixes",
        "rewrites",
        "next_drill_tip",
        "tailored_next_drill",
        "memory_updates",
    ],
}

DRILL_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "drills": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "category": {"type": "string"},
                    "focus_key": {"type": "string"},
                    "title": {"type": "string"},
                    "goal": {"type": "string"},
                    "target_minutes": {"type": "number"},
                    "watchlist": {"type": "array", "items": {"type": "string"}},
                    "cues": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["id", "category", "focus_key", "title", "goal", "target_minutes", "watchlist", "cues", "reason"],
            },
        },
        "memory_summary": {"type": "string"},
    },
    "required": ["drills", "memory_summary"],
}


# ---------------------------------------------------------------------------
# Strict Normalization & Validation (prevents malformed JSON from breaking Swift UI)
# ---------------------------------------------------------------------------


def _str_list(val: Any, *, max_items: int = 12) -> list[str]:
    if not isinstance(val, list):
        return []
    out: list[str] = []
    for item in val:
        s = str(item).strip()
        if s:
            out.append(s)
        if len(out) >= max_items:
            break
    return out


def _safe_float(val: Any, default: float, *, low: float = 0.0, high: float = 1e6) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(low, min(high, f))


def normalize_ai_drill(raw: Any, fallback_id: str = "ai_drill") -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Each drill must be a JSON object.")
    title = str(raw.get("title") or "").strip()
    if not title:
        raise ValueError("Drill is missing required non-empty 'title'.")
    goal = str(raw.get("goal") or "").strip() or "Speak clearly, pause cleanly between ideas, and land endings firmly."
    watchlist = _str_list(raw.get("watchlist"), max_items=6)
    cues = _str_list(raw.get("cues"), max_items=5)
    if not cues:
        cues = [
            "Hold a 0.5s quiet beat between ideas.",
            "Land the final 3 words at full volume.",
            "State the thesis before the caveats.",
        ]
    return {
        "id": str(raw.get("id") or fallback_id).strip() or fallback_id,
        "category": str(raw.get("category") or "AI Tailored").strip() or "AI Tailored",
        "focus_key": str(raw.get("focus_key") or "ai_custom").strip() or "ai_custom",
        "title": title,
        "goal": goal,
        "target_minutes": round(_safe_float(raw.get("target_minutes"), 6.0, low=1.0, high=30.0), 1),
        "watchlist": watchlist or ["like", "basically", "kind of"],
        "cues": cues,
        "reason": str(raw.get("reason") or "Tailored by Gemini 4 Neon from your speech history.").strip(),
    }


def normalize_ai_drills(raw_drills: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_drills, list) or not raw_drills:
        raise ValueError("drills must be a non-empty JSON array.")
    return [normalize_ai_drill(item, fallback_id=f"ai_drill_{idx + 1}") for idx, item in enumerate(raw_drills[:8])]


def normalize_ai_coaching(raw: Any) -> dict[str, Any]:
    """Validate and normalize AI coaching JSON so Swift `Codable` decoding can never fail."""
    if not isinstance(raw, dict):
        raise ValueError("ai_coaching must be a JSON object.")

    exec_summary = str(raw.get("executive_summary") or "").strip()
    if not exec_summary:
        raise ValueError("ai_coaching must include a non-empty 'executive_summary'.")

    diag_raw = raw.get("diagnosis")
    diagnosis: dict[str, str] | None = None
    if isinstance(diag_raw, dict):
        diagnosis = {
            "structure": str(diag_raw.get("structure") or "").strip(),
            "delivery": str(diag_raw.get("delivery") or "").strip(),
            "clarity": str(diag_raw.get("clarity") or "").strip(),
            "hidden_pattern": str(diag_raw.get("hidden_pattern") or "").strip(),
        }

    rewrites_out: list[dict[str, str]] = []
    if isinstance(raw.get("rewrites"), list):
        for rw in raw["rewrites"][:4]:
            if not isinstance(rw, dict):
                continue
            after = str(rw.get("after") or "").strip()
            if not after:
                continue
            rewrites_out.append(
                {
                    "before": str(rw.get("before") or "").strip(),
                    "after": after,
                    "why": str(rw.get("why") or "Tightens clarity and removes verbal clutter.").strip(),
                }
            )

    tailored_drill: dict[str, Any] | None = None
    if isinstance(raw.get("tailored_next_drill"), dict) and str(raw["tailored_next_drill"].get("title") or "").strip():
        tailored_drill = normalize_ai_drill(raw["tailored_next_drill"], fallback_id="neon_next")

    mem_raw = raw.get("memory_updates")
    memory_updates = {
        "new_patterns": _str_list(mem_raw.get("new_patterns"), max_items=6) if isinstance(mem_raw, dict) else [],
        "new_strengths": _str_list(mem_raw.get("new_strengths"), max_items=6) if isinstance(mem_raw, dict) else [],
        "topics_discussed": _str_list(mem_raw.get("topics_discussed"), max_items=6) if isinstance(mem_raw, dict) else [],
        "priority_habit": str(mem_raw.get("priority_habit") or "").strip() if isinstance(mem_raw, dict) else "",
    }

    out: dict[str, Any] = {
        "score_label": str(raw.get("score_label") or "Reviewed").strip() or "Reviewed",
        "executive_summary": exec_summary,
        "diagnosis": diagnosis,
        "wins": _str_list(raw.get("wins"), max_items=5),
        "fixes": _str_list(raw.get("fixes"), max_items=5),
        "rewrites": rewrites_out,
        "next_drill_tip": str(raw.get("next_drill_tip") or "").strip(),
        "tailored_next_drill": tailored_drill,
        "memory_updates": memory_updates,
        "provider": str(raw.get("provider") or "gemini-4-neon"),
        "model": str(raw.get("model") or "gemini-4-neon"),
        "latency_sec": round(_safe_float(raw.get("latency_sec"), 0.0, low=0.0, high=3600.0), 3),
        "generated_at_utc": str(raw.get("generated_at_utc") or datetime.now(timezone.utc).isoformat()),
        "memory_sessions_used": max(0, int(_safe_float(raw.get("memory_sessions_used"), 0, low=0, high=100000))),
    }
    return out


# ---------------------------------------------------------------------------
# Longitudinal Speaker Memory (`data/speaker_memory.json`) — Flock-Safe Atomic RMW
# ---------------------------------------------------------------------------


def default_speaker_memory() -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at_utc": None,
        "sessions_analyzed": 0,
        "priority_habits": [],
        "recurring_patterns": [],
        "strengths": [],
        "recent_topics": [],
        "coaching_log": [],
    }


def _sanitize_memory(raw: Any) -> dict[str, Any]:
    base = default_speaker_memory()
    if not isinstance(raw, dict):
        return base
    base["version"] = 1
    base["updated_at_utc"] = str(raw["updated_at_utc"]) if isinstance(raw.get("updated_at_utc"), str) else None
    try:
        base["sessions_analyzed"] = max(0, int(raw.get("sessions_analyzed", 0)))
    except (TypeError, ValueError):
        base["sessions_analyzed"] = 0
    base["priority_habits"] = _str_list(raw.get("priority_habits"), max_items=4)
    base["recurring_patterns"] = _str_list(raw.get("recurring_patterns"), max_items=8)
    base["strengths"] = _str_list(raw.get("strengths"), max_items=6)
    base["recent_topics"] = _str_list(raw.get("recent_topics"), max_items=10)
    raw_log = raw.get("coaching_log")
    clean_log: list[dict[str, str]] = []
    if isinstance(raw_log, list):
        for entry in raw_log[:12]:
            if isinstance(entry, dict):
                clean_log.append(
                    {
                        "date": str(entry.get("date") or ""),
                        "source": str(entry.get("source") or ""),
                        "summary": str(entry.get("summary") or "")[:240],
                        "key_fix": str(entry.get("key_fix") or "")[:200],
                    }
                )
    base["coaching_log"] = clean_log
    return base


def load_speaker_memory(config: AppConfig) -> dict[str, Any]:
    path = config.speaker_memory_path
    if not path.exists():
        return default_speaker_memory()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return _sanitize_memory(raw)
    except Exception as exc:
        logger.warning("Could not parse speaker_memory.json, starting fresh: %s", exc)
        return default_speaker_memory()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def save_speaker_memory(config: AppConfig, memory: dict[str, Any]) -> Path:
    config.ensure_dirs()
    clean = _sanitize_memory(memory)
    clean["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json_atomic(config.speaker_memory_path, clean)
    return config.speaker_memory_path


def update_speaker_memory(
    config: AppConfig,
    mutator: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Perform a process-safe locked reload -> mutate -> atomic-replace on speaker_memory.json."""
    config.ensure_dirs()
    lock_path = config.state_dir / "speaker_memory.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            latest = load_speaker_memory(config)
            updated = _sanitize_memory(mutator(latest))
            updated["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            _write_json_atomic(config.speaker_memory_path, updated)
            return updated
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _merge_unique_capped(existing: list[str], incoming: list[str], limit: int) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for item in [*incoming, *existing]:
        clean = str(item).strip()
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            merged.append(clean)
        if len(merged) >= limit:
            break
    return merged


def merge_memory_updates(
    memory: dict[str, Any],
    updates: dict[str, Any],
    *,
    date_str: str,
    source: str,
    summary: str,
    key_fix: str,
    increment_sessions: bool = True,
) -> dict[str, Any]:
    out = _sanitize_memory(memory)
    log = list(out.get("coaching_log") or [])
    already_logged_source = any(entry.get("source") == source for entry in log)

    if increment_sessions and not already_logged_source:
        out["sessions_analyzed"] = int(out.get("sessions_analyzed", 0)) + 1

    out["recurring_patterns"] = _merge_unique_capped(
        list(out.get("recurring_patterns") or []),
        _str_list(updates.get("new_patterns"), max_items=6),
        limit=8,
    )
    out["strengths"] = _merge_unique_capped(
        list(out.get("strengths") or []),
        _str_list(updates.get("new_strengths"), max_items=6),
        limit=6,
    )
    out["recent_topics"] = _merge_unique_capped(
        list(out.get("recent_topics") or []),
        _str_list(updates.get("topics_discussed"), max_items=6),
        limit=10,
    )
    prio = str(updates.get("priority_habit") or "").strip()
    if prio:
        out["priority_habits"] = _merge_unique_capped(
            list(out.get("priority_habits") or []),
            [prio],
            limit=4,
        )
    # Replace prior log entry for the same source (re-coaching) rather than duplicating
    filtered_log = [e for e in log if e.get("source") != source]
    filtered_log.insert(
        0,
        {
            "date": date_str,
            "source": source,
            "summary": summary[:240],
            "key_fix": key_fix[:200],
        },
    )
    out["coaching_log"] = filtered_log[:12]
    return out


# ---------------------------------------------------------------------------
# Antigravity CLI (`agy`) -> Gemini 4 Neon Structured Invocation
# ---------------------------------------------------------------------------


def resolve_agy_binary() -> Path | None:
    found = shutil.which("agy")
    if found:
        return Path(found)
    candidate = Path.home() / ".local" / "bin" / "agy"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    return None


def is_ai_coach_ready(config: AppConfig) -> bool:
    return bool(
        config.ai_coach_enabled
        and str(config.ai_coach_provider or "").strip().lower() == "agy"
        and resolve_agy_binary() is not None
    )


def _assert_ai_coach_enabled(config: AppConfig) -> None:
    if not config.ai_coach_enabled or str(config.ai_coach_provider or "").strip().lower() != "agy":
        raise AICoachError(
            f"AI coach is disabled in config (enabled={config.ai_coach_enabled}, provider={config.ai_coach_provider!r})."
        )


def invoke_gemini_neon(
    prompt: str,
    schema: dict[str, Any],
    *,
    model: str = "gemini-4-neon-medium",
    timeout_sec: int = 120,
    agy_bin: Path | None = None,
) -> dict[str, Any]:
    """Run a single non-interactive structured JSON request against Gemini 4 Neon via `agy`.

    Executes inside a clean empty temporary directory with slash commands disabled so the
    agent responds directly with validated JSON and performs zero filesystem/tool side effects.
    """
    clean_model = str(model or "").strip()
    if not _MODEL_NAME_RE.match(clean_model):
        raise AICoachError(f"Invalid AI coach model identifier: {model!r}")

    exe = agy_bin or resolve_agy_binary()
    if exe is None:
        raise AICoachError(
            "Antigravity CLI (`agy`) not found on PATH or ~/.local/bin/agy. "
            "Install/enable `agy` to route AI coaching through Gemini 4 Neon."
        )

    schema_str = json.dumps(schema, separators=(",", ":"))
    cmd = [
        str(exe),
        "-p",
        prompt,
        "--model",
        clean_model,
        "--output-format",
        "json",
        "--json-schema",
        schema_str,
        "--disable-slash-commands",
        "--print-timeout",
        f"{int(timeout_sec)}s",
    ]

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="speech-improver-neon-") as tmp_cwd:
        env = os.environ.copy()
        env["PATH"] = f"{Path.home() / '.local/bin'}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:" + env.get("PATH", "")
        env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "1"
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmp_cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=max(15, int(timeout_sec) + 15),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise AICoachError(f"Gemini 4 Neon timed out after {timeout_sec}s") from exc
        except OSError as exc:
            raise AICoachError(f"Failed launching agy CLI: {exc}") from exc

    elapsed = round(time.perf_counter() - t0, 3)

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        last_line = next((ln.strip() for ln in reversed(err.splitlines()) if ln.strip()), "agy returned non-zero exit")
        raise AICoachError(f"Gemini 4 Neon call failed (rc={proc.returncode}): {last_line}")

    raw_out = (proc.stdout or "").strip()
    envelope: dict[str, Any] | None = None
    for candidate in (raw_out, *reversed(raw_out.splitlines())):
        c = candidate.strip()
        if not c.startswith("{"):
            continue
        try:
            parsed = json.loads(c)
            if isinstance(parsed, dict):
                envelope = parsed
                break
        except json.JSONDecodeError:
            continue

    if envelope is None:
        raise AICoachError("Could not parse JSON envelope from agy CLI output.")

    if str(envelope.get("status", "")).upper() not in ("", "SUCCESS"):
        raise AICoachError(f"Gemini 4 Neon returned status={envelope.get('status')!r}")

    structured = envelope.get("structured_output")
    if not isinstance(structured, dict):
        resp_text = str(envelope.get("response", "")).strip()
        try:
            parsed_resp = json.loads(resp_text)
        except Exception as exc:
            raise AICoachError("Gemini 4 Neon did not return valid structured_output JSON.") from exc
        if not isinstance(parsed_resp, dict):
            raise AICoachError("Gemini 4 Neon structured response was not a JSON object.")
        structured = parsed_resp

    missing_req = [k for k in (schema.get("required") or []) if k not in structured]
    if missing_req:
        raise AICoachError(f"Gemini 4 Neon response missing required keys: {missing_req}")

    return {
        "output": structured,
        "model": clean_model,
        "latency_sec": elapsed,
        "server_duration_sec": envelope.get("duration_seconds"),
        "usage": envelope.get("usage") or {},
        "conversation_id": envelope.get("conversation_id"),
    }


# ---------------------------------------------------------------------------
# Prompt Builders & Coaching Flows
# ---------------------------------------------------------------------------


def _build_session_coach_prompt(
    *,
    text: str,
    topic_title: str,
    topic_goal: str,
    metrics: dict[str, Any],
    deliberate_pause_count: int,
    watchlist: list[str],
    watchlist_hits: dict[str, int],
    memory: dict[str, Any],
    recency_priority: bool = False,
    avoid_repeat_rewrites: list[str] | None = None,
) -> str:
    mem_compact = {
        "sessions_analyzed_so_far": memory.get("sessions_analyzed", 0),
        "priority_habits": memory.get("priority_habits", []),
        "recurring_patterns": memory.get("recurring_patterns", []),
        "strengths": memory.get("strengths", []),
        "recent_topics": memory.get("recent_topics", []),
        "recent_log": (memory.get("coaching_log") or [])[:4],
    }
    avoid_clean = [" ".join(str(x).split())[:200] for x in (avoid_repeat_rewrites or []) if str(x).strip()][:3]
    avoid_block = ""
    if avoid_clean:
        avoid_block = (
            "\n## Previously Spotlighted Rewrites (DO NOT repeat these unless no newer improvable clip exists)\n"
            + "\n".join(f"- {json.dumps(item, ensure_ascii=False)}" for item in avoid_clean)
            + "\n"
        )
    if recency_priority:
        repeat_clause = (
            ", and must NOT repeat any previously spotlighted quote above."
            if avoid_clean
            else "."
        )
        rewrite_rule = (
            "5. `rewrites`: 1–2 concrete Before -> After rewrites that elevate the exact thought; `why` <= 12 words. "
            "CRITICAL: `rewrites[0]` (the primary SAID -> SHARPER card) MUST come from the `[LATEST CLIPS]` section "
            f"(preferring the newest batch over earlier clips from today){repeat_clause}"
        )
    else:
        rewrite_rule = "5. `rewrites`: 1–2 concrete Before -> After rewrites that elevate the exact thought; `why` <= 12 words."
    return (
        "You are an elite, candid executive communication & speech coach analyzing a real verbatim transcript.\n"
        "IMPORTANT: Do NOT call any tools. Respond ONLY with JSON matching the provided schema.\n"
        "Be sharp, specific, and concrete — reference exact phrases from the speaker's transcript. "
        "Never give generic textbook fluff. Rewrites must genuinely improve structure, precision, and punch "
        "(NOT merely delete filler words while leaving clunky phrasing).\n\n"
        f"## Longitudinal Speaker Memory (what you have learned about this speaker over time)\n"
        f"{json.dumps(mem_compact, indent=2)}\n\n"
        f"## Current Session Context\n"
        f"- Topic: {topic_title}\n"
        f"- Goal: {topic_goal or 'Speak clearly, structure ideas cleanly, and land endings with conviction.'}\n"
        f"- Watchlist words to avoid: {watchlist}\n"
        f"- Watchlist slips detected: {watchlist_hits}\n\n"
        f"## Objective Acoustic & Verbatim Metrics\n"
        f"- Duration: {metrics.get('duration_sec', 0)}s | Words: {metrics.get('word_count', 0)}\n"
        f"- Speaking pace: {metrics.get('wpm', 0)} WPM (ideal conversational clarity: 135-165 WPM)\n"
        f"- Fillers: {metrics.get('fillers_per_min', 0)}/min ({metrics.get('filler_count', 0)} total) -> {json.dumps(metrics.get('filler_breakdown', {}))}\n"
        f"- Hedges: {metrics.get('hedges_per_min', 0)}/min ({metrics.get('hedge_count', 0)} total) -> {json.dumps(metrics.get('hedge_breakdown', {}))}\n"
        f"- Deliberate clean pauses (>=0.4s): {deliberate_pause_count}\n"
        f"- Avg sentence length: {metrics.get('avg_sentence_words', 0)} words\n"
        f"- Ending vocal energy ratio: {metrics.get('energy_dropoff_ratio', 1.0)} (<0.68 = trailing off)\n"
        f"{avoid_block}\n"
        f"## Verbatim Transcript (fillers intentionally preserved)\n"
        f"\"{text[:5200]}\"\n\n"
        "Instructions (STRICT BREVITY — write like a razor-sharp editor, zero essays or filler preambles):\n"
        "1. `score_label`: 2–3 words max (e.g., 'Direct, Too Fast').\n"
        "2. `executive_summary`: ONE crisp sentence (<= 22 words). Never start with 'Baseline session' or meta-filler. If speaker memory has prior sessions, weave that comparison in naturally in <= 22 words.\n"
        "3. `diagnosis.{structure, delivery, clarity, hidden_pattern}`: ONE punchy sentence each (<= 18 words per field).\n"
        "4. `wins`: 2 concrete strengths (<= 10 words each). `fixes`: 2 highest-leverage fixes (<= 12 words each).\n"
        f"{rewrite_rule}\n"
        "6. `tailored_next_drill`: 5–7 min drill built from what the speaker actually talked about + top habit; title <= 10 words, goal <= 18 words, 3 cues <= 8 words each.\n"
        "7. `memory_updates`: concise tags (<= 8 words each) for longitudinal speaker memory."
    )


def coach_text_with_neon(
    config: AppConfig,
    *,
    text: str,
    topic_title: str,
    topic_goal: str = "",
    metrics: dict[str, Any],
    deliberate_pause_count: int = 0,
    watchlist: list[str] | None = None,
    watchlist_hits: dict[str, int] | None = None,
    memory: dict[str, Any] | None = None,
    recency_priority: bool = False,
    avoid_repeat_rewrites: list[str] | None = None,
    model_override: str | None = None,
    invoker: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Gemini 4 Neon structured coaching on a verbatim transcript + metrics."""
    if invoker is None:
        _assert_ai_coach_enabled(config)
    mem = _sanitize_memory(memory) if memory is not None else load_speaker_memory(config)
    prompt = _build_session_coach_prompt(
        text=text,
        topic_title=topic_title,
        topic_goal=topic_goal,
        metrics=metrics,
        deliberate_pause_count=deliberate_pause_count,
        watchlist=list(watchlist or []),
        watchlist_hits=dict(watchlist_hits or {}),
        memory=mem,
        recency_priority=recency_priority,
        avoid_repeat_rewrites=avoid_repeat_rewrites,
    )
    fn = invoker or invoke_gemini_neon
    res = fn(
        prompt,
        SESSION_COACH_SCHEMA,
        model=model_override or config.ai_coach_model,
        timeout_sec=config.ai_coach_timeout_sec,
    )
    merged_raw = dict(res["output"])
    merged_raw["provider"] = "gemini-4-neon"
    merged_raw["model"] = res.get("model") or model_override or config.ai_coach_model
    merged_raw["latency_sec"] = res.get("latency_sec", 0.0)
    merged_raw["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    merged_raw["memory_sessions_used"] = int(mem.get("sessions_analyzed", 0))
    return normalize_ai_coaching(merged_raw)


def coach_practice_session_with_neon(
    config: AppConfig,
    session_id: int,
    *,
    update_memory: bool = True,
    update_drills: bool = True,
    model_override: str | None = None,
    invoker: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Gemini 4 Neon coaching for an existing SQLite practice_session, save results & update memory."""
    store = SpeechStore(config.db_path)
    sess = store.get_practice_session(session_id)
    if sess is None:
        raise ValueError(f"Practice session #{session_id} not found.")

    mem = load_speaker_memory(config)
    metrics = {
        "duration_sec": sess["duration_sec"],
        "word_count": sess["word_count"],
        "wpm": sess["wpm"],
        "filler_count": sess["filler_count"],
        "fillers_per_min": sess["fillers_per_min"],
        "filler_breakdown": sess["filler_breakdown"],
        "hedge_count": sess["hedge_count"],
        "hedges_per_min": sess["hedges_per_min"],
        "hedge_breakdown": sess["hedge_breakdown"],
        "avg_sentence_words": sess["avg_sentence_words"],
        "energy_dropoff_ratio": sess["energy_dropoff_ratio"],
    }
    ai_coaching = coach_text_with_neon(
        config,
        text=str(sess["text"]),
        topic_title=str(sess["topic_title"]),
        topic_goal=str(sess["topic_goal"]),
        metrics=metrics,
        deliberate_pause_count=int(sess["deliberate_pause_count"]),
        watchlist=list(sess["watchlist"]),
        watchlist_hits=dict(sess["watchlist_hits"]),
        memory=mem,
        model_override=model_override,
        invoker=invoker,
    )

    store.update_practice_ai_coaching(session_id, ai_coaching)

    if update_memory:
        updates = ai_coaching.get("memory_updates") or {}
        fixes = ai_coaching.get("fixes") or []
        update_speaker_memory(
            config,
            lambda latest: merge_memory_updates(
                latest,
                updates,
                date_str=str(sess["local_date"]),
                source=f"practice#{session_id}",
                summary=str(ai_coaching.get("executive_summary") or ""),
                key_fix=str(fixes[0]) if fixes else "",
                increment_sessions=True,
            ),
        )

    if update_drills and isinstance(ai_coaching.get("tailored_next_drill"), dict):
        nd = normalize_ai_drill(ai_coaching["tailored_next_drill"], fallback_id=f"neon_after_{session_id}")
        nd["id"] = f"neon_after_{session_id}"
        existing_ai = store.get_active_ai_drills(limit=6)
        nd_title_low = nd["title"].strip().lower()
        deduped = [
            d for d in existing_ai
            if str(d.get("id")) != nd["id"] and str(d.get("title", "")).strip().lower() != nd_title_low
        ]
        combined = [nd] + deduped[:4]
        store.save_ai_drills(combined, source_model=str(ai_coaching.get("model") or config.ai_coach_model))

    updated = store.get_practice_session(session_id)
    assert updated is not None
    return updated


def coach_daily_passive_with_neon(
    config: AppConfig,
    target_date: str | None = None,
    *,
    update_memory: bool = True,
    update_drills: bool = True,
    model_override: str | None = None,
    invoker: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Gemini 4 Neon coaching over a day's verified passive utterances, save review & update memory."""
    if invoker is None:
        _assert_ai_coach_enabled(config)
    store = SpeechStore(config.db_path)
    today = datetime.now(timezone.utc).astimezone(ZoneInfo(config.timezone)).strftime("%Y-%m-%d")
    if target_date is not None:
        clean_td = str(target_date).strip()
        if not _ISO_DATE_RE.match(clean_td):
            raise ValueError(f"Invalid target_date {target_date!r}; expected YYYY-MM-DD.")
        date.fromisoformat(clean_td)
        day = clean_td
    else:
        day = today

    utts = [u for u in store.get_utterances(start_date=day, end_date=day) if int(u.get("word_count", 0)) > 0]
    if not utts and target_date is None:
        # Fall back to the latest day with transcribed verified utterances (scan wide enough past audio-only rows)
        latest = store.get_utterances(limit=200, newest_first=True)
        latest_transcribed = [u for u in latest if int(u.get("word_count", 0)) > 0]
        if latest_transcribed:
            day = str(latest_transcribed[0]["local_date"])
            utts = [u for u in store.get_utterances(start_date=day, end_date=day) if int(u.get("word_count", 0)) > 0]

    if not utts:
        raise ValueError(f"No verified passive utterances found for {day} to coach.")

    stats = _aggregate_utterances(utts)
    tz = ZoneInfo(config.timezone)

    # Read prior daily review (if any) so we prioritize newly arrived clips and never recycle
    # the exact same old SAID -> SHARPER quote across consecutive inbox runs.
    prev_review = store.get_daily_ai_review(day)
    prev_utt_count = int(prev_review.get("utterance_count", 0)) if prev_review else 0
    prev_rewrites: list[str] = []
    if prev_review and isinstance(prev_review.get("ai_coaching"), dict):
        for rw in prev_review["ai_coaching"].get("rewrites") or []:
            if isinstance(rw, dict):
                before_txt = str(rw.get("before", "")).strip()
                if before_txt:
                    prev_rewrites.append(before_txt)

    def _fmt_clip(u: dict[str, Any]) -> str:
        txt = " ".join(str(u.get("text", "")).split())
        src = " ".join(str(u.get("source") or "unknown").split()) or "unknown"
        start_ms = u.get("start_ms")
        if (
            not isinstance(start_ms, bool)
            and isinstance(start_ms, (int, float))
            and math.isfinite(float(start_ms))
            and float(start_ms) > 0
        ):
            try:
                hm = datetime.fromtimestamp(float(start_ms) / 1000.0, tz=timezone.utc).astimezone(tz).strftime("%H:%M")
                return f"- [{hm} {src}] {txt}"
            except (OverflowError, OSError, ValueError):
                pass
        return f"- [{src}] {txt}"

    # Budget backwards from newest utterances up to ~4600 chars / 25 clips so latest speech is never dropped
    selected_utts: list[dict[str, Any]] = []
    char_budget = 4600
    used_chars = 0
    for u in reversed(utts):
        txt = " ".join(str(u.get("text", "")).split())
        if not txt:
            continue
        formatted = _fmt_clip(u)
        line_len = len(formatted) + 1
        if selected_utts and used_chars + line_len > char_budget:
            break
        selected_utts.append(u)
        used_chars += line_len
        if len(selected_utts) >= 25:
            break
    selected_utts.reverse()
    if not selected_utts:
        raise ValueError(f"Verified utterances for {day} contained no transcript text to coach.")

    # Partition into [LATEST CLIPS] (newest inbox batch, expanded to >=65 words / 8 clips up to 15 clips & 2400 chars)
    # placed FIRST in the transcript, followed by [EARLIER TODAY] for background context only.
    new_arrivals = max(0, len(utts) - prev_utt_count)
    latest_rev: list[dict[str, Any]] = []
    latest_words = 0
    latest_chars = 0
    for u in reversed(selected_utts):
        formatted = _fmt_clip(u)
        line_len = len(formatted) + 1
        if latest_rev and (len(latest_rev) >= 15 or latest_chars + line_len > 2400):
            break
        latest_rev.append(u)
        latest_words += int(u.get("word_count", 0)) or len(str(u.get("text", "")).split())
        latest_chars += line_len
        if len(latest_rev) >= max(new_arrivals, 4) and (latest_words >= 65 or len(latest_rev) >= 8):
            break
    latest_utts = list(reversed(latest_rev))
    earlier_utts = selected_utts[: len(selected_utts) - len(latest_utts)]

    transcript_sections = [
        "[LATEST CLIPS — PRIORITIZE THESE FOR SAID -> SHARPER REWRITES]\n"
        + "\n".join(_fmt_clip(u) for u in latest_utts)
    ]
    if earlier_utts:
        transcript_sections.append(
            "[EARLIER TODAY — BACKGROUND CONTEXT ONLY, DO NOT REWRITE UNLESS LATEST CLIPS HAVE NOTHING TO IMPROVE]\n"
            + "\n".join(_fmt_clip(u) for u in earlier_utts)
        )
    combined_text = "\n\n".join(transcript_sections).strip()
    total_pauses = sum(int(u.get("pause_count", 0)) for u in utts)
    top_watchlist = [str(k) for k, _ in stats.get("top_fillers", [])[:2]] + [str(k) for k, _ in stats.get("top_hedges", [])[:1]]
    top_watchlist = top_watchlist[:3] or ["like", "basically", "um"]

    metrics = {
        "duration_sec": round(float(stats["total_minutes"]) * 60.0, 1),
        "word_count": int(stats["total_words"]),
        "wpm": float(stats["avg_wpm"]),
        "filler_count": int(stats["total_fillers"]),
        "fillers_per_min": float(stats["fillers_per_min"]),
        "filler_breakdown": dict(stats["top_fillers"]),
        "hedge_count": int(stats["total_hedges"]),
        "hedges_per_min": float(stats["hedges_per_min"]),
        "hedge_breakdown": dict(stats["top_hedges"]),
        "avg_sentence_words": float(stats["avg_sentence_words"]),
        "energy_dropoff_ratio": float(stats["avg_dropoff"]),
    }

    mem = load_speaker_memory(config)
    ai_coaching = coach_text_with_neon(
        config,
        text=combined_text,
        topic_title=f"Daily Passive Speech Review ({day} · {len(utts)} verified clips; {len(latest_utts)} latest)",
        topic_goal="Spot subconscious crutches, pacing spikes, opening softeners, and structure gaps — prioritizing the latest clips.",
        metrics=metrics,
        deliberate_pause_count=total_pauses,
        watchlist=top_watchlist,
        watchlist_hits={w: int(metrics["filler_breakdown"].get(w, 0) + metrics["hedge_breakdown"].get(w, 0)) for w in top_watchlist if (metrics["filler_breakdown"].get(w, 0) + metrics["hedge_breakdown"].get(w, 0)) > 0},
        memory=mem,
        recency_priority=True,
        avoid_repeat_rewrites=prev_rewrites,
        model_override=model_override,
        invoker=invoker,
    )

    store.save_daily_ai_review(day, len(utts), int(stats["total_words"]), ai_coaching)

    if update_memory:
        updates = ai_coaching.get("memory_updates") or {}
        fixes = ai_coaching.get("fixes") or []
        update_speaker_memory(
            config,
            lambda latest: merge_memory_updates(
                latest,
                updates,
                date_str=day,
                source=f"daily#{day}",
                summary=str(ai_coaching.get("executive_summary") or ""),
                key_fix=str(fixes[0]) if fixes else "",
                increment_sessions=True,
            ),
        )

    if update_drills and isinstance(ai_coaching.get("tailored_next_drill"), dict):
        nd = normalize_ai_drill(ai_coaching["tailored_next_drill"], fallback_id=f"neon_daily_{day}")
        nd["id"] = f"neon_daily_{day}"
        existing_ai = store.get_active_ai_drills(limit=6)
        nd_title_low = nd["title"].strip().lower()
        deduped = [
            d for d in existing_ai
            if str(d.get("id")) != nd["id"] and str(d.get("title", "")).strip().lower() != nd_title_low
        ]
        combined = [nd] + deduped[:4]
        store.save_ai_drills(combined, source_model=str(ai_coaching.get("model") or config.ai_coach_model))

    saved = store.get_daily_ai_review(day)
    assert saved is not None
    return saved


def refresh_ai_drills_with_neon(
    config: AppConfig,
    *,
    model_override: str | None = None,
    invoker: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate 4 tailored 5-8 min drills from the user's real recent speech & speaker memory."""
    if invoker is None:
        _assert_ai_coach_enabled(config)
    store = SpeechStore(config.db_path)
    today = datetime.now(timezone.utc).astimezone(ZoneInfo(config.timezone)).date()
    start_7d = (today - timedelta(days=6)).isoformat()
    utts = store.get_utterances(start_date=start_7d, end_date=today.isoformat())
    practices = store.get_practice_sessions(limit=5)
    stats = _aggregate_utterances(utts)
    mem = load_speaker_memory(config)
    focus = store.get_active_focus()

    sample_utts = [
        {
            "date": u["local_date"],
            "wpm": u["wpm"],
            "fillers": u["filler_breakdown"],
            "hedges": u["hedge_breakdown"],
            "dropoff": u["energy_dropoff_ratio"],
            "text": str(u["text"])[:320],
        }
        for u in utts[-12:]
        if int(u.get("word_count", 0)) >= 5
    ]
    sample_practice = [
        {
            "date": p["local_date"],
            "topic": p["topic_title"],
            "wpm": p["wpm"],
            "fillers_per_min": p["fillers_per_min"],
            "hedges_per_min": p["hedges_per_min"],
            "summary": (p.get("ai_coaching") or {}).get("executive_summary", ""),
        }
        for p in practices[:3]
    ]

    prompt = (
        "You are a sharp personal speaking coach designing 4 tailored 5-to-7 minute speaking drills.\n"
        "IMPORTANT: Do NOT call any tools. Respond ONLY with JSON matching the provided schema.\n"
        "Base the drills specifically on this speaker's REAL recent speech patterns, actual crutches, "
        "and themes they talk about — avoid generic corporate clichés.\n\n"
        f"## Longitudinal Speaker Memory\n{json.dumps(mem, indent=2)}\n\n"
        f"## 7-Day Speech Metrics\n{json.dumps(stats, indent=2)}\n\n"
        f"## Active Focus Habit\n{json.dumps(focus)}\n\n"
        f"## Recent Verbatim Utterances (last 7d)\n{json.dumps(sample_utts, indent=2)}\n\n"
        f"## Recent Practice Sessions\n{json.dumps(sample_practice, indent=2)}\n\n"
        "Produce 4 distinct drills (ids `neon_1`..`neon_4`), each with 3 crisp subconscious cues "
        "and a 3-item watchlist targeting their real crutches."
    )

    fn = invoker or invoke_gemini_neon
    res = fn(
        prompt,
        DRILL_BATCH_SCHEMA,
        model=model_override or config.ai_coach_model,
        timeout_sec=config.ai_coach_timeout_sec,
    )
    drills = normalize_ai_drills(res["output"].get("drills"))

    model_used = str(res.get("model") or model_override or config.ai_coach_model)
    store.save_ai_drills(drills, source_model=model_used)

    mem_summary = str(res["output"].get("memory_summary") or "").strip()
    if mem_summary:
        update_speaker_memory(
            config,
            lambda latest: merge_memory_updates(
                latest,
                {"new_patterns": [], "new_strengths": [], "topics_discussed": [], "priority_habit": ""},
                date_str=today.isoformat(),
                source="drills_refresh",
                summary=mem_summary,
                key_fix=str(drills[0].get("reason") or ""),
                increment_sessions=False,
            ),
        )

    return {
        "model": model_used,
        "latency_sec": res.get("latency_sec", 0.0),
        "drills": store.get_active_ai_drills(limit=8),
        "memory_summary": mem_summary,
    }


def run_parallel_coaching(
    deterministic_fn: Callable[[], dict[str, Any]],
    ai_fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Execute deterministic baseline and Gemini 4 Neon coaching concurrently and return both."""
    def _timed(fn: Callable[[], dict[str, Any]]) -> tuple[dict[str, Any] | None, float, str | None]:
        t0 = time.perf_counter()
        try:
            res = fn()
            return res, round(time.perf_counter() - t0, 4), None
        except Exception as exc:
            return None, round(time.perf_counter() - t0, 4), str(exc)

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="coach-parallel") as pool:
        f_det = pool.submit(_timed, deterministic_fn)
        f_ai = pool.submit(_timed, ai_fn)
        det_res, det_sec, det_err = f_det.result()
        ai_res, ai_sec, ai_err = f_ai.result()

    return {
        "deterministic": det_res,
        "deterministic_latency_sec": det_sec,
        "deterministic_error": det_err,
        "ai": ai_res,
        "ai_latency_sec": ai_sec,
        "ai_error": ai_err,
    }
