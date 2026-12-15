"""Daily/weekly coaching digest, personal dataset export, multimodal bundle, and HTML dashboard."""

from __future__ import annotations

import html
import json
import re
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from speech_improver.config import AppConfig
from speech_improver.storage import SpeechStore

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_date(target_date: str | None, tz_name: str) -> str:
    if target_date is None:
        return _today_local(tz_name)
    if not _ISO_DATE_RE.match(target_date):
        raise ValueError(f"Invalid date format {target_date!r}; expected YYYY-MM-DD.")
    return target_date


def _today_local(tz_name: str) -> str:
    return datetime.now(timezone.utc).astimezone(ZoneInfo(tz_name)).strftime("%Y-%m-%d")


def _format_local_time(epoch_ms: int, tz_name: str) -> str:
    dt = datetime.fromtimestamp(epoch_ms / 1000.0, tz=timezone.utc).astimezone(ZoneInfo(tz_name))
    return dt.strftime("%H:%M:%S")


def _aggregate_utterances(utterances: list[dict[str, Any]]) -> dict[str, Any]:
    if not utterances:
        return {
            "utterance_count": 0,
            "total_words": 0,
            "total_minutes": 0.0,
            "speech_minutes": 0.0,
            "avg_wpm": 0.0,
            "total_fillers": 0,
            "fillers_per_min": 0.0,
            "top_fillers": [],
            "total_hedges": 0,
            "hedges_per_min": 0.0,
            "top_hedges": [],
            "total_repetitions": 0,
            "avg_sentence_words": 0.0,
            "trailing_off_pct": 0.0,
            "avg_dropoff": 1.0,
            "mac_count": 0,
            "phone_count": 0,
        }

    total_dur = sum(float(u["duration_sec"]) for u in utterances)
    total_speech = sum(float(u["speech_sec"]) for u in utterances)
    transcribed_dur = sum(float(u["duration_sec"]) for u in utterances if int(u["word_count"]) > 0)
    total_words = sum(int(u["word_count"]) for u in utterances)
    wpm_vals = [float(u["wpm"]) for u in utterances if int(u["word_count"]) > 0 and float(u["wpm"]) > 0]
    sent_vals = [float(u["avg_sentence_words"]) for u in utterances if int(u["word_count"]) > 0]
    dropoffs = [float(u["energy_dropoff_ratio"]) for u in utterances]

    fillers = Counter()
    hedges = Counter()
    for u in utterances:
        fillers.update(u.get("filler_breakdown") or {})
        hedges.update(u.get("hedge_breakdown") or {})

    total_fillers = sum(int(u["filler_count"]) for u in utterances)
    total_hedges = sum(int(u["hedge_count"]) for u in utterances)
    total_reps = sum(int(u["repetition_count"]) for u in utterances)
    transcribed_mins = max(transcribed_dur / 60.0, 1e-6)

    trailing_cnt = sum(1 for d in dropoffs if d < 0.68)

    return {
        "utterance_count": len(utterances),
        "total_words": total_words,
        "total_minutes": round(total_dur / 60.0, 2),
        "speech_minutes": round(total_speech / 60.0, 2),
        "avg_wpm": round(sum(wpm_vals) / len(wpm_vals), 1) if wpm_vals else 0.0,
        "total_fillers": total_fillers,
        "fillers_per_min": round(total_fillers / transcribed_mins, 2) if transcribed_dur > 0 else 0.0,
        "top_fillers": fillers.most_common(6),
        "total_hedges": total_hedges,
        "hedges_per_min": round(total_hedges / transcribed_mins, 2) if transcribed_dur > 0 else 0.0,
        "top_hedges": hedges.most_common(6),
        "total_repetitions": total_reps,
        "avg_sentence_words": round(sum(sent_vals) / len(sent_vals), 1) if sent_vals else 0.0,
        "trailing_off_pct": round((trailing_cnt / len(dropoffs)) * 100.0, 1),
        "avg_dropoff": round(sum(dropoffs) / len(dropoffs), 3),
        "mac_count": sum(1 for u in utterances if u["source"] == "mac"),
        "phone_count": sum(1 for u in utterances if u["source"] == "phone"),
    }


def _recommend_habit(stats: dict[str, Any]) -> tuple[str, str, str]:
    """Pick the highest-leverage single subconscious habit to focus on."""
    if stats["fillers_per_min"] >= 3.5:
        top = stats["top_fillers"][0][0] if stats["top_fillers"] else "filler words"
        return (
            "fillers_per_min",
            f"Replace '{top}' with a 0.5s silent pause",
            f"Cut fillers from {stats['fillers_per_min']:.1f}/min to under 2.5/min by pausing silently instead of saying '{top}'.",
        )
    if stats["hedges_per_min"] >= 2.0:
        top_h = stats["top_hedges"][0][0] if stats["top_hedges"] else "hedging"
        return (
            "hedges_per_min",
            f"Drop tentative framing ('{top_h}')",
            f"State your main point cleanly first; reduce hedges from {stats['hedges_per_min']:.1f}/min to under 1.2/min.",
        )
    if stats["avg_wpm"] >= 175.0:
        return (
            "wpm",
            "Slow down at thought transitions",
            f"Average pace is {stats['avg_wpm']:.0f} WPM — aim for 140-160 WPM with deliberate pauses between ideas.",
        )
    if stats["trailing_off_pct"] >= 30.0:
        return (
            "trailing_off",
            "Land the last 3 words with steady volume",
            f"{stats['trailing_off_pct']:.0f}% of utterances trailed off softly at the end — finish sentences with vocal conviction.",
        )
    if stats["avg_sentence_words"] >= 26.0:
        return (
            "conciseness",
            "Speak in shorter, punchier sentences",
            f"Average sentence length is {stats['avg_sentence_words']:.0f} words — break thoughts at 15-20 words.",
        )
    return (
        "clarity",
        "Maintain crisp pacing & deliberate pauses",
        "Baseline metrics look clean — focus on structuring longer explanations (Point -> Reason -> Example).",
    )


def _select_coachable_examples(utterances: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    """Pick the most informative utterances (high filler/hedge density or long rambling)."""
    scored: list[tuple[float, dict[str, Any]]] = []
    for u in utterances:
        wc = int(u["word_count"])
        if wc < 8:
            continue
        score = (
            float(u["fillers_per_min"]) * 1.4
            + float(u["hedges_per_min"]) * 1.8
            + (1.5 if float(u["energy_dropoff_ratio"]) < 0.65 else 0.0)
            + (1.5 if float(u["avg_sentence_words"]) >= 28 else 0.0)
        )
        scored.append((score, u))
    scored.sort(key=lambda pair: (-pair[0], -int(pair[1]["word_count"])))
    return [u for _, u in scored[:limit]]


def _try_ollama_critique(config: AppConfig, prompt: str) -> str | None:
    """Optionally call a local Ollama model if configured."""
    if not config.ollama_model:
        return None
    try:
        payload = json.dumps(
            {
                "model": config.ollama_model,
                "prompt": prompt,
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{config.ollama_url.rstrip('/')}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = str(data.get("response", "")).strip()
        return text or None
    except Exception:
        return None


def generate_daily_report(
    config: AppConfig,
    target_date: str | None = None,
    use_ollama: bool = True,
) -> Path:
    """Generate a crisp daily Markdown speech coaching report."""
    config.ensure_dirs()
    store = SpeechStore(config.db_path)
    day = _validate_date(target_date, config.timezone)
    utterances = store.get_utterances(start_date=day, end_date=day)
    stats = _aggregate_utterances(utterances)
    history = store.get_daily_summary(days=14)
    audit = store.get_audit_counts()
    focus = store.get_active_focus()
    rec_key, rec_title, rec_desc = _recommend_habit(stats)
    examples = _select_coachable_examples(utterances, limit=5)

    reel_path = config.data_dir / "reels" / f"{day}_me.m4a"
    lines: list[str] = [
        f"# Daily Speech Coaching — {day}",
        "",
        "## Snapshot",
        f"- **Verified speaking time:** {stats['total_minutes']} min ({stats['utterance_count']} utterances, {stats['total_words']} words)",
        f"- **Sources:** Mac `{stats['mac_count']}` · Phone `{stats['phone_count']}` · Deduped overlaps (all-time): `{audit.get('dropped_overlap', 0)}`",
        f"- **Pace:** `{stats['avg_wpm']} WPM` · Avg sentence length: `{stats['avg_sentence_words']} words`",
        f"- **Fillers:** `{stats['fillers_per_min']}/min` ({stats['total_fillers']} total) — "
        + (", ".join(f"`{k}`×{v}" for k, v in stats["top_fillers"]) if stats["top_fillers"] else "none detected"),
        f"- **Hedging:** `{stats['hedges_per_min']}/min` ({stats['total_hedges']} total) — "
        + (", ".join(f"`{k}`×{v}" for k, v in stats["top_hedges"]) if stats["top_hedges"] else "none detected"),
        f"- **Stutters/restarts:** `{stats['total_repetitions']}` · **Trailing-off endings:** `{stats['trailing_off_pct']}%` (avg tail/head energy `{stats['avg_dropoff']}`)",
    ]
    if reel_path.exists():
        lines.append(f"- **Multimodal Audio Reel (your voice only):** `{reel_path}`")

    lines.extend(["", "## 1-Habit Focus"])
    if focus:
        lines.append(f"- **Active weekly focus:** {focus['title']} *(since {focus['started_date']})*")
        lines.append(f"  - {focus['target_description']}")
    lines.append(f"- **Today's top leverage habit:** **{rec_title}** — {rec_desc}")

    if examples:
        lines.extend(["", "## High-Leverage Moments to Sharpen"])
        for u in examples:
            t_str = _format_local_time(int(u["start_ms"]), config.timezone)
            tags: list[str] = []
            if u["filler_count"]:
                tags.append(f"fillers={u['filler_count']}")
            if u["hedge_count"]:
                tags.append(f"hedges={u['hedge_count']}")
            if float(u["energy_dropoff_ratio"]) < 0.68:
                tags.append("trailed-off")
            if float(u["wpm"]) >= 175:
                tags.append(f"fast {u['wpm']}wpm")
            tag_str = ", ".join(tags) if tags else f"{u['wpm']}wpm"
            lines.append(f"- **[{t_str} · {u['source']} · {tag_str}]** \"{u['text']}\"")

    if len(history) >= 2:
        lines.extend(["", "## Recent Daily Trend", "", "| Date | Min | WPM | Fillers/min | Hedges/min | Drop-off |", "|---|---:|---:|---:|---:|---:|"])
        for row in history[-7:]:
            lines.append(
                f"| {row['local_date']} | {row['total_minutes']} | {row['avg_wpm']} | "
                f"{row['fillers_per_min']} | {row['hedges_per_min']} | {row['avg_dropoff']} |"
            )

    if use_ollama and config.ollama_model and examples:
        llm_prompt = _build_coaching_prompt(day, stats, examples, history, has_audio_reel=False)
        critique = _try_ollama_critique(config, llm_prompt)
        if critique:
            lines.extend(["", "## AI Coach Notes (Local Ollama)", "", critique])

    out_path = config.reports_dir / f"daily-{day}.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _build_coaching_prompt(
    day: str,
    stats: dict[str, Any],
    examples: list[dict[str, Any]],
    history: list[dict[str, Any]],
    has_audio_reel: bool,
) -> str:
    audio_block = (
        "You are also given the speaker's verified voice-only audio reel for today. "
        "Listen carefully to prosody: pacing shifts, awkward vs. confident pauses, uptalk/rising "
        "inflection on statements, trailing-off volume, breath rushes, and vocal clarity. "
        "Combine what you HEAR in the audio with the longitudinal stats below.\n\n"
        if has_audio_reel
        else ""
    )
    ex_lines = "\n".join(
        f"- ({u['source']}, {u['wpm']} WPM, fillers={u['filler_count']}, hedges={u['hedge_count']}): \"{u['text']}\""
        for u in examples
    )
    hist_lines = "\n".join(
        f"- {h['local_date']}: {h['total_minutes']}m, {h['avg_wpm']} WPM, fillers={h['fillers_per_min']}/m, hedges={h['hedges_per_min']}/m"
        for h in history[-14:]
    )
    return (
        f"You are a sharp, candid personal communication coach reviewing {day}.\n"
        f"{audio_block}"
        f"Today's objective metrics:\n{json.dumps(stats, indent=2)}\n\n"
        f"Recent multi-day trajectory:\n{hist_lines or '(first day)'}\n\n"
        f"Representative verbatim utterances (fillers intentionally preserved):\n{ex_lines or '(none)'}\n\n"
        "Respond tightly with:\n"
        "1. Top 3 recurring subconscious patterns (both wording AND delivery/pauses).\n"
        "2. 3 concrete Before -> After rewrites from today's real moments.\n"
        "3. One 5-minute drill or subconscious cue to practice tomorrow.\n"
        "4. One genuine strength to keep doing.\n"
    )


def export_multimodal_bundle(
    config: AppConfig,
    target_date: str | None = None,
    history_days: int = 30,
) -> dict[str, Path | None]:
    """Export a ready-to-feed multimodal package for Gemini / any multimodal LLM.

    Produces:
    - `data/datasets/speech_dataset.jsonl` (structured longitudinal utterance dataset)
    - `data/datasets/profile_summary.json` (compact multi-week trend & habits summary)
    - `data/datasets/multimodal_prompt_<date>.md` (prompt referencing today's verified audio reel + past profile)
    - Points to `data/reels/<date>_me.m4a` (compact verified audio reel containing ONLY the user's voice)
    """
    config.ensure_dirs()
    store = SpeechStore(config.db_path)
    day = _validate_date(target_date, config.timezone)

    datasets_dir = config.data_dir / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Longitudinal JSONL dataset (all utterances, compact structured records)
    all_utts = store.get_utterances()
    jsonl_path = datasets_dir / "speech_dataset.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for u in all_utts:
            record = {
                "date": u["local_date"],
                "utc_start_ms": u["start_ms"],
                "utc_end_ms": u["end_ms"],
                "source": u["source"],
                "duration_sec": u["duration_sec"],
                "wpm": u["wpm"],
                "pause_count": u["pause_count"],
                "long_pause_count": u["long_pause_count"],
                "fillers_per_min": u["fillers_per_min"],
                "filler_breakdown": u["filler_breakdown"],
                "hedges_per_min": u["hedges_per_min"],
                "hedge_breakdown": u["hedge_breakdown"],
                "repetition_count": u["repetition_count"],
                "avg_sentence_words": u["avg_sentence_words"],
                "energy_dropoff_ratio": u["energy_dropoff_ratio"],
                "text": u["text"],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 2. Compact historical profile JSON
    day_utts = store.get_utterances(start_date=day, end_date=day)
    day_stats = _aggregate_utterances(day_utts)
    history = store.get_daily_summary(days=history_days)
    all_stats = _aggregate_utterances(all_utts)
    focus = store.get_active_focus()

    profile_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_date": day,
        "active_focus": focus,
        "today": day_stats,
        "all_time": all_stats,
        "daily_trend": history,
    }
    profile_path = datasets_dir / "profile_summary.json"
    profile_path.write_text(json.dumps(profile_payload, indent=2) + "\n", encoding="utf-8")

    # 3. Multimodal coaching prompt paired with today's audio reel
    reel_path = config.data_dir / "reels" / f"{day}_me.m4a"
    reel_exists = reel_path.exists()
    examples = _select_coachable_examples(day_utts, limit=8)
    prompt_text = _build_coaching_prompt(day, day_stats, examples, history, has_audio_reel=reel_exists)
    if reel_exists:
        prompt_text = f"Audio Reel File: {reel_path}\nLongitudinal Profile: {profile_path}\nDataset JSONL: {jsonl_path}\n\n" + prompt_text

    prompt_path = datasets_dir / f"multimodal_prompt_{day}.md"
    prompt_path.write_text(prompt_text, encoding="utf-8")

    return {
        "audio_reel": reel_path if reel_exists else None,
        "dataset_jsonl": jsonl_path,
        "profile_json": profile_path,
        "prompt_md": prompt_path,
    }


def _svg_line_chart(
    dates: list[str],
    values: list[float],
    title: str,
    color: str,
    unit: str = "",
) -> str:
    w, h = 420, 160
    pad_l, pad_r, pad_t, pad_b = 42, 16, 26, 26
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    if not values:
        return (
            f'<svg viewBox="0 0 {w} {h}" class="chart">'
            f'<text x="14" y="20" class="chart-title">{html.escape(title)}</text>'
            f'<text x="{w//2}" y="{h//2}" text-anchor="middle" class="muted">No data yet</text></svg>'
        )

    vmin = min(values)
    vmax = max(values)
    if vmax == vmin:
        vmin = max(0.0, vmin - 1.0)
        vmax = vmax + 1.0

    pts: list[tuple[float, float]] = []
    n = len(values)
    for i, val in enumerate(values):
        x = pad_l + (pw * i / max(1, n - 1)) if n > 1 else pad_l + pw / 2.0
        y = pad_t + ph - ((val - vmin) / (vmax - vmin)) * ph
        pts.append((x, y))

    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"><title>{html.escape(d)}: {v}{unit}</title></circle>'
        for (x, y), d, v in zip(pts, dates, values)
    )
    first_lbl = dates[0][-5:] if dates else ""
    last_lbl = dates[-1][-5:] if dates else ""
    return (
        f'<svg viewBox="0 0 {w} {h}" class="chart">'
        f'<text x="{pad_l}" y="17" class="chart-title">{html.escape(title)}</text>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="currentColor" stroke-opacity="0.2"/>'
        f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="currentColor" stroke-opacity="0.2"/>'
        f'<text x="{pad_l-6}" y="{pad_t+4}" text-anchor="end" class="axis">{vmax:.1f}</text>'
        f'<text x="{pad_l-6}" y="{pad_t+ph}" text-anchor="end" class="axis">{vmin:.1f}</text>'
        f'<text x="{pad_l}" y="{h-6}" class="axis">{html.escape(first_lbl)}</text>'
        f'<text x="{pad_l+pw}" y="{h-6}" text-anchor="end" class="axis">{html.escape(last_lbl)}</text>'
        f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{polyline}"/>'
        f"{dots}</svg>"
    )


def generate_html_dashboard(config: AppConfig, days: int = 30) -> Path:
    """Render a self-contained local HTML dashboard with inline SVG trend charts."""
    config.ensure_dirs()
    store = SpeechStore(config.db_path)
    history = store.get_daily_summary(days=days)
    all_utts = store.get_utterances()
    recent_utts = all_utts[-25:][::-1]
    all_stats = _aggregate_utterances(all_utts)
    focus = store.get_active_focus()
    audit = store.get_audit_counts()

    dates = [r["local_date"] for r in history]
    fillers_series = [float(r["fillers_per_min"]) for r in history]
    hedges_series = [float(r["hedges_per_min"]) for r in history]
    wpm_series = [float(r["avg_wpm"]) for r in history]
    dropoff_series = [float(r["avg_dropoff"]) for r in history]

    charts_html = "".join(
        [
            _svg_line_chart(dates, fillers_series, "Fillers / min (lower is crisper)", "#f97316", "/min"),
            _svg_line_chart(dates, hedges_series, "Hedges / min (lower is more decisive)", "#a855f7", "/min"),
            _svg_line_chart(dates, wpm_series, "Speaking Pace (WPM, sweet spot 135-165)", "#3b82f6", " WPM"),
            _svg_line_chart(dates, dropoff_series, "Ending Energy Ratio (>0.75 = strong finish)", "#10b981", ""),
        ]
    )

    top_fillers_html = "".join(
        f"<li><span>{html.escape(k)}</span><strong>{v}</strong></li>"
        for k, v in all_stats["top_fillers"]
    ) or "<li class='muted'>No fillers recorded yet</li>"

    top_hedges_html = "".join(
        f"<li><span>{html.escape(k)}</span><strong>{v}</strong></li>"
        for k, v in all_stats["top_hedges"]
    ) or "<li class='muted'>No hedges recorded yet</li>"

    rows_html = []
    for u in recent_utts:
        t_str = _format_local_time(int(u["start_ms"]), config.timezone)
        rows_html.append(
            "<tr>"
            f"<td class='mono'>{html.escape(u['local_date'])} {t_str}</td>"
            f"<td><span class='badge {html.escape(u['source'])}'>{html.escape(u['source'])}</span></td>"
            f"<td class='num'>{u['wpm']}</td>"
            f"<td class='num'>{u['filler_count']}</td>"
            f"<td class='num'>{u['hedge_count']}</td>"
            f"<td>{html.escape(u['text'])}</td>"
            "</tr>"
        )
    table_body = "".join(rows_html) or "<tr><td colspan='6' class='muted'>No verified utterances yet. Run `speech-improver enroll`, record, and run `speech-improver process`.</td></tr>"

    focus_banner = (
        f"<div class='focus'><strong>Active Weekly Focus:</strong> {html.escape(focus['title'])} "
        f"<span class='muted'>— {html.escape(focus['target_description'])}</span></div>"
        if focus
        else ""
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Speech Improver — Local Dashboard</title>
<style>
  :root {{ color-scheme: dark light; --bg: #0f1115; --card: #171a21; --fg: #e5e7eb; --muted: #9ca3af; --border: #262b36; }}
  @media (prefers-color-scheme: light) {{ :root {{ --bg: #f8fafc; --card: #ffffff; --fg: #111827; --muted: #6b7280; --border: #e5e7eb; }} }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 24px; line-height: 1.45; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 18px; }}
  .focus {{ background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.35); padding: 12px 14px; border-radius: 10px; margin-bottom: 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }}
  .chart {{ width: 100%; height: auto; display: block; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 6px; box-sizing: border-box; }}
  .chart-title {{ font-size: 12px; font-weight: 600; fill: currentColor; }}
  .axis {{ font-size: 10px; fill: var(--muted); }}
  .muted {{ color: var(--muted); }}
  ul.rank {{ list-style: none; padding: 0; margin: 8px 0 0; }}
  ul.rank li {{ display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid var(--border); font-size: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; white-space: nowrap; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .badge.mac {{ background: rgba(59,130,246,0.18); color: #60a5fa; }}
  .badge.phone {{ background: rgba(16,185,129,0.18); color: #34d399; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Speech Improver</h1>
  <div class="sub">Local-first verbatim speech coaching · Updated {datetime.now(timezone.utc).astimezone(ZoneInfo(config.timezone)).strftime('%Y-%m-%d %H:%M %Z')} · Deduped overlaps: {audit.get('dropped_overlap', 0)} · Other-speaker chunks filtered: {audit.get('rejected_other_speaker', 0)}</div>
  {focus_banner}
  <div class="kpis">
    <div class="kpi"><div class="lbl">Verified Speech</div><div class="val">{all_stats['total_minutes']} min</div></div>
    <div class="kpi"><div class="lbl">Avg Pace</div><div class="val">{all_stats['avg_wpm']} WPM</div></div>
    <div class="kpi"><div class="lbl">Fillers / min</div><div class="val">{all_stats['fillers_per_min']}</div></div>
    <div class="kpi"><div class="lbl">Hedges / min</div><div class="val">{all_stats['hedges_per_min']}</div></div>
    <div class="kpi"><div class="lbl">Trailing-Off Ends</div><div class="val">{all_stats['trailing_off_pct']}%</div></div>
  </div>
  <div class="grid">{charts_html}</div>
  <div class="grid">
    <div class="card"><strong>Top Verbal Crutches</strong><ul class="rank">{top_fillers_html}</ul></div>
    <div class="card"><strong>Top Hedging Phrases</strong><ul class="rank">{top_hedges_html}</ul></div>
  </div>
  <div class="card">
    <strong>Recent Verified Utterances (Raw Verbatim)</strong>
    <table>
      <thead><tr><th>Time</th><th>Mic</th><th class="num">WPM</th><th class="num">Fillers</th><th class="num">Hedges</th><th>Transcript</th></tr></thead>
      <tbody>{table_body}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
    out_path = config.reports_dir / "dashboard.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path
