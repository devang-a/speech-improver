"""External MCP server for Speech Improver (stdio JSON-RPC 2.0, MCP 2024-11-05).

Designed to be registered in T3 Code via `t3_mcp_server_update` so Gemini 4 Neon (or any
T3 Code agent / scheduled task) can read Devang's verbatim speech history, practice drills,
and longitudinal speaker memory, AND push AI-tailored coaching & drills directly back into
Speech Improver's SQLite store.

Hard invariants preserved:
- Verbatim transcripts are never stripped of fillers.
- Zero secrets or raw audio paths/bytes are exposed over MCP.
"""

from __future__ import annotations

import json
import re
import sys
import traceback
from pathlib import Path
from typing import Any

from speech_improver.ai_coach import (
    coach_practice_session_with_neon,
    load_speaker_memory,
    merge_memory_updates,
    normalize_ai_coaching,
    normalize_ai_drills,
    refresh_ai_drills_with_neon,
    update_speaker_memory,
)
from speech_improver.config import AppConfig
from speech_improver.practice import build_studio_snapshot
from speech_improver.storage import SpeechStore

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "speech-improver", "version": "0.3.0"}
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_REDACTED_MCP_KEYS = {
    "audio_path",
    "words_json",
    "annotations_json",
    "watchlist_json",
    "filler_breakdown_json",
    "hedge_breakdown_json",
    "watchlist_hits_json",
    "coaching_json",
    "ai_coaching_json",
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "speech_studio_snapshot",
        "description": "Return the full live Speech Improver Studio snapshot: daemon status, today/7d KPIs, What You're Saying / What You're Not Saying ledgers, 7-day trend, tailored drills, recent practice sessions, and longitudinal speaker memory.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "speech_get_utterances",
        "description": "Fetch most recent verified verbatim utterances (fillers preserved) with prosody metrics for an optional local YYYY-MM-DD date range.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "Optional start date YYYY-MM-DD"},
                "end_date": {"type": "string", "description": "Optional end date YYYY-MM-DD"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 40},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "speech_get_practice_sessions",
        "description": "Fetch focused practice drill sessions (verbatim transcript, annotations, deterministic coaching, and Gemini 4 Neon AI coaching).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                "session_id": {"type": "integer", "description": "Optional specific session ID to fetch"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "speech_get_speaker_memory",
        "description": "Read the persistent longitudinal speaker memory profile (`data/speaker_memory.json`) capturing recurring habits, strengths, recent topics, and coaching history.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "speech_save_ai_coaching",
        "description": "Persist validated structured AI coaching analysis (from Gemini 4 Neon / T3 Code) onto a practice session and optionally update longitudinal speaker memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "integer", "description": "Practice session ID"},
                "ai_coaching": {
                    "type": "object",
                    "description": "Structured coaching JSON (score_label, executive_summary, diagnosis, wins, fixes, rewrites, next_drill_tip, memory_updates)",
                },
                "update_memory": {"type": "boolean", "default": True},
            },
            "required": ["session_id", "ai_coaching"],
            "additionalProperties": False,
        },
    },
    {
        "name": "speech_save_ai_drills",
        "description": "Save validated AI-tailored 5-8 minute speaking drills directly into SQLite so Speech Improver.app displays them immediately in the Practice Studio.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "drills": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of drill objects (id, category, focus_key, title, goal, target_minutes, watchlist, cues, reason)",
                },
                "source_model": {"type": "string", "default": "gemini-4-neon"},
            },
            "required": ["drills"],
            "additionalProperties": False,
        },
    },
    {
        "name": "speech_coach_session_ai",
        "description": "Run Gemini 4 Neon structured coaching directly on a practice session ID and persist results + speaker memory updates.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "integer"},
                "model": {"type": "string", "description": "Optional model override (default gemini-4-neon-medium)"},
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "speech_refresh_ai_drills",
        "description": "Have Gemini 4 Neon generate fresh personalized practice drills from recent verified speech and longitudinal speaker memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Optional model override"},
            },
            "additionalProperties": False,
        },
    },
]


def _sanitize_for_mcp(obj: Any) -> Any:
    """Strip local audio paths and redundant raw *_json blobs from MCP responses."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_mcp(v) for k, v in obj.items() if k not in _REDACTED_MCP_KEYS}
    if isinstance(obj, list):
        return [_sanitize_for_mcp(item) for item in obj]
    return obj


def _validate_opt_date(val: Any, field: str) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not _ISO_DATE_RE.match(s):
        raise ValueError(f"Invalid {field} {val!r}; expected YYYY-MM-DD.")
    return s


def dispatch_tool_call(config: AppConfig, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute one MCP tool call cleanly and return a JSON-serializable dict."""
    store = SpeechStore(config.db_path)

    if name == "speech_studio_snapshot":
        return _sanitize_for_mcp(build_studio_snapshot(config))

    if name == "speech_get_utterances":
        start_date = _validate_opt_date(arguments.get("start_date"), "start_date")
        end_date = _validate_opt_date(arguments.get("end_date"), "end_date")
        limit = max(1, min(200, int(arguments.get("limit", 40))))
        # Fetch most recent utterances (newest_first=True), then return chronological order
        utts = list(
            reversed(
                store.get_utterances(
                    start_date=start_date,
                    end_date=end_date,
                    limit=limit,
                    newest_first=True,
                )
            )
        )
        return {"count": len(utts), "utterances": _sanitize_for_mcp(utts)}

    if name == "speech_get_practice_sessions":
        if arguments.get("session_id") is not None:
            sess = store.get_practice_session(int(arguments["session_id"]))
            if sess is None:
                raise ValueError(f"Practice session #{arguments['session_id']} not found.")
            return {"session": _sanitize_for_mcp(sess)}
        limit = max(1, min(50, int(arguments.get("limit", 10))))
        sessions = store.get_practice_sessions(limit=limit)
        return {"count": len(sessions), "sessions": _sanitize_for_mcp(sessions)}

    if name == "speech_get_speaker_memory":
        return load_speaker_memory(config)

    if name == "speech_save_ai_coaching":
        sid = int(arguments["session_id"])
        normalized = normalize_ai_coaching(arguments.get("ai_coaching"))
        sess = store.get_practice_session(sid)
        if sess is None:
            raise ValueError(f"Practice session #{sid} not found.")
        ok = store.update_practice_ai_coaching(sid, normalized)
        if ok and bool(arguments.get("update_memory", True)):
            updates = normalized.get("memory_updates") or {}
            fixes = normalized.get("fixes") or []
            update_speaker_memory(
                config,
                lambda latest: merge_memory_updates(
                    latest,
                    updates,
                    date_str=str(sess["local_date"]),
                    source=f"mcp_practice#{sid}",
                    summary=str(normalized.get("executive_summary") or ""),
                    key_fix=str(fixes[0]) if fixes else "",
                    increment_sessions=True,
                ),
            )
        return {"saved": ok, "session_id": sid}

    if name == "speech_save_ai_drills":
        drills = normalize_ai_drills(arguments.get("drills"))
        model = str(arguments.get("source_model") or "gemini-4-neon").strip() or "gemini-4-neon"
        saved = store.save_ai_drills(drills, source_model=model)
        return {"saved": saved, "drills": store.get_active_ai_drills(limit=8)}

    if name == "speech_coach_session_ai":
        sid = int(arguments["session_id"])
        updated = coach_practice_session_with_neon(
            config,
            sid,
            model_override=arguments.get("model"),
        )
        return {"session": _sanitize_for_mcp(updated)}

    if name == "speech_refresh_ai_drills":
        return refresh_ai_drills_with_neon(config, model_override=arguments.get("model"))

    raise ValueError(f"Unknown tool: {name}")


def handle_jsonrpc_message(config: AppConfig, msg: Any) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 MCP request; returns None for notifications."""
    if not isinstance(msg, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
        }

    # Notifications omit the "id" member entirely (per JSON-RPC 2.0)
    if "id" not in msg:
        return None

    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") if "params" in msg else {}
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
        }

    try:
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments")
            if tool_args is None:
                tool_args = {}
            if not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: tool arguments must be an object"},
                }
            payload = dispatch_tool_call(config, tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)}],
                    "isError": False,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def run_stdio_server(root_dir: Path | None = None) -> int:
    """Serve newline-delimited JSON-RPC 2.0 MCP messages over stdin/stdout."""
    config = AppConfig.load(root_dir=root_dir)
    config.ensure_dirs()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        try:
            resp = handle_jsonrpc_message(config, msg)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            resp = None

        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False, allow_nan=False) + "\n")
            sys.stdout.flush()
    return 0


def main() -> int:
    home = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    return run_stdio_server(root_dir=home)


if __name__ == "__main__":
    raise SystemExit(main())
