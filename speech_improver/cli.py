"""Command-line interface for Speech Improver."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from speech_improver.ai_coach import (
    coach_daily_passive_with_neon,
    coach_practice_session_with_neon,
    is_ai_coach_ready,
    refresh_ai_drills_with_neon,
)
from speech_improver.audio_io import discover_inbox_chunks, load_audio_mono_16k
from speech_improver.benchmark import run_benchmark
from speech_improver.coach import (
    export_multimodal_bundle,
    generate_daily_report,
    generate_html_dashboard,
)
from speech_improver.config import AppConfig, DEFAULT_PROJECT_ROOT
from speech_improver.models import ALL_ONNX_MODELS, ensure_all_onnx_models, is_model_ready
from speech_improver.pipeline import run_batch_pipeline
from speech_improver.practice import (
    analyze_practice_audio,
    build_studio_snapshot,
    export_practice_gemini_prompt,
    get_live_daemon_status,
)
from speech_improver.recorder import (
    MacVadRecorder,
    cleanup_stale_practice_pause,
    is_paused,
    record_enrollment_audio,
    set_paused,
)
from speech_improver.speaker import (
    VoiceprintProfile,
    WeSpeakerEmbedder,
    extract_enrollment_embeddings,
)
from speech_improver.storage import SpeechStore
from speech_improver.sync import sync_from_adb, sync_from_folder
from speech_improver.vad import SileroVAD


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def _cmd_setup(config: AppConfig, args: argparse.Namespace) -> int:
    config.ensure_dirs()
    if not config.config_file_path.exists() or args.force_config:
        config.save()
        print(f"Saved config: {config.config_file_path}")
    print("Downloading/verifying lightweight local ONNX models (Silero VAD + WeSpeaker CAM++ LM)...")
    paths = ensure_all_onnx_models(config.models_dir, force=args.force_models)
    for name, p in paths.items():
        size_mb = p.stat().st_size / 1e6
        print(f"  [ok] {name}: {p} ({size_mb:.1f} MB)")
    print("\nSetup complete. Next step: run `speech-improver enroll` to register your voiceprint.")
    return 0


def _parse_device_arg(raw: str | int | None) -> int | str | None:
    if raw is None or isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if s.isdigit():
        return int(s)
    return s


def _cmd_enroll(config: AppConfig, args: argparse.Namespace) -> int:
    config.ensure_dirs()
    ensure_all_onnx_models(config.models_dir)
    vad = SileroVAD.from_models_dir(config.models_dir, sample_rate=config.sample_rate)
    embedder = WeSpeakerEmbedder.from_models_dir(config.models_dir)

    if args.file:
        audio_path = Path(args.file).expanduser().resolve()
        if not audio_path.exists():
            print(f"Error: audio file not found: {audio_path}", file=sys.stderr)
            return 1
        print(f"Loading enrollment audio from {audio_path}...")
        raw = load_audio_mono_16k(audio_path, sample_rate=config.sample_rate)
    else:
        secs = float(args.seconds)
        print(
            f"Recording {secs:.0f}s from your Mac mic — speak naturally in your normal voice\n"
            "(e.g., explain what you're working on today, at normal desk distance)..."
        )
        raw = record_enrollment_audio(
            seconds=secs,
            sample_rate=config.sample_rate,
            device=_parse_device_arg(args.device),
        )

    segments = vad.segment_audio(raw)
    if not segments:
        print("Error: no speech detected in enrollment audio. Check your mic and try again.", file=sys.stderr)
        return 1

    import numpy as np

    voiced = np.concatenate([s.samples for s in segments])
    voiced_sec = voiced.size / float(config.sample_rate)
    if voiced_sec < 3.0:
        print(
            f"Error: only {voiced_sec:.1f}s of speech detected (need at least 3s). Speak a bit longer.",
            file=sys.stderr,
        )
        return 1

    embeddings = extract_enrollment_embeddings(voiced, embedder, sample_rate=config.sample_rate)
    if not embeddings:
        print("Error: could not extract valid speaker embeddings.", file=sys.stderr)
        return 1

    if config.voiceprint_path.exists() and args.append:
        profile = VoiceprintProfile.load(config.voiceprint_path)
        profile.add_embeddings(embeddings, source=args.source)
        action = "Updated"
    else:
        profile = VoiceprintProfile.create_new(
            embeddings,
            source=args.source,
            owner=args.owner,
        )
        action = "Created"

    profile.save(config.voiceprint_path)
    print(
        f"{action} voiceprint at {config.voiceprint_path}\n"
        f"  Voiced audio used: {voiced_sec:.1f}s | Embeddings added: {len(embeddings)} "
        f"| Total refs: {len(profile.reference_embeddings)} | Sources: {list(profile.source_centroids.keys())}"
    )
    return 0


def _resolve_native_recorder(config: AppConfig) -> tuple[Path | None, bool]:
    """Return (native_binary_path, coreml_vad_ready) checking both config.root_dir and project root."""
    coreml_vad = (
        Path.home()
        / "Library/Application Support/FluidAudio/Models/silero-vad-coreml/silero-vad-unified-256ms-v6.0.0.mlmodelc"
    )
    for base in (config.root_dir, DEFAULT_PROJECT_ROOT):
        cand = base / "bin" / "speech-recorder-mac"
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand, coreml_vad.is_dir()
    return None, coreml_vad.is_dir()


def _cmd_record(config: AppConfig, args: argparse.Namespace) -> int:
    native_bin, coreml_ready = _resolve_native_recorder(config)
    if not args.python and args.device is None and args.ext == ".m4a" and native_bin is not None and coreml_ready:
        import subprocess

        cmd = [
            str(native_bin),
            "--home",
            str(config.root_dir),
            "--source",
            args.source,
            "--threshold",
            str(config.vad_threshold),
        ]
        if args.max_seconds is not None:
            cmd.extend(["--max-seconds", str(args.max_seconds)])
        if not config.skip_when_mac_speaker_playing:
            cmd.append("--allow-during-speaker-audio")
        return int(subprocess.run(cmd, check=False).returncode)

    ensure_all_onnx_models(config.models_dir)
    rec = MacVadRecorder(
        config=config,
        device=_parse_device_arg(args.device),
        audio_ext=args.ext,
        source=args.source,
    )
    saved = rec.run(max_seconds=args.max_seconds)
    print(f"Recorder exited cleanly ({saved} chunks saved to {config.inbox_dir}).")
    return 0


def _cmd_pause(config: AppConfig, _args: argparse.Namespace) -> int:
    set_paused(config, True)
    print("Recording PAUSED (macOS mic will close immediately).")
    return 0


def _cmd_resume(config: AppConfig, _args: argparse.Namespace) -> int:
    set_paused(config, False)
    print("Recording RESUMED.")
    return 0


def _cmd_sync_phone(config: AppConfig, args: argparse.Namespace) -> int:
    delete_remote = False if args.keep_remote else None
    if args.folder:
        res = sync_from_folder(config, Path(args.folder), delete_source=delete_remote)
    elif config.drivesync_dir and not args.adb:
        res = sync_from_folder(config, Path(config.drivesync_dir), delete_source=delete_remote)
    else:
        res = sync_from_adb(config, serial=args.serial, delete_remote=delete_remote)

    print(
        f"Phone sync ({res.method}): pulled={res.pulled}, skipped={res.skipped}, "
        f"deleted_remote={res.deleted_remote}"
    )
    for err in res.errors:
        print(f"  [warn] {err}", file=sys.stderr)
    return 0 if not res.errors or res.pulled > 0 else 1


def _cmd_process(config: AppConfig, args: argparse.Namespace) -> int:
    if args.backend:
        config.asr_backend = args.backend
    if args.sync_phone:
        # Respect configured drivesync_dir unless ADB is the fallback; non-fatal if phone offline
        _cmd_sync_phone(
            config,
            argparse.Namespace(folder=None, adb=False, serial=None, keep_remote=False),
        )
    summary = run_batch_pipeline(
        config,
        allow_unenrolled=args.allow_unenrolled,
        keep_audio=args.keep_audio,
        audio_only=args.audio_only,
        build_reels=not args.no_reels,
    )
    print(json.dumps(summary.__dict__, indent=2))
    if args.report:
        rep = generate_daily_report(config)
        dash = generate_html_dashboard(config)
        print(f"Report:    {rep}")
        print(f"Dashboard: {dash}")
    if args.ai_coach and not args.audio_only and summary.utterances_created > 0 and is_ai_coach_ready(config):
        try:
            review = coach_daily_passive_with_neon(config)
            print(
                f"AI Coach:  Gemini 4 Neon reviewed {review['local_date']} "
                f"({review['utterance_count']} clips) -> {review['ai_coaching'].get('score_label', 'Reviewed')}"
            )
        except Exception as exc:
            print(f"AI Coach:  skipped ({exc})", file=sys.stderr)
    return 0 if summary.chunks_failed == 0 else 1


def _cmd_report(config: AppConfig, args: argparse.Namespace) -> int:
    rep = generate_daily_report(
        config,
        target_date=args.date,
        use_ollama=not args.no_ollama,
    )
    print(rep.read_text(encoding="utf-8"))
    print(f"Saved report: {rep}")
    return 0


def _cmd_export_multimodal(config: AppConfig, args: argparse.Namespace) -> int:
    bundle = export_multimodal_bundle(
        config,
        target_date=args.date,
        history_days=args.days,
    )
    print("Multimodal coaching bundle ready:")
    for k, v in bundle.items():
        print(f"  {k:15s}: {v or '(none for this date)'}")
    return 0


def _cmd_dashboard(config: AppConfig, args: argparse.Namespace) -> int:
    dash = generate_html_dashboard(config, days=args.days)
    print(f"Dashboard written to: {dash}")
    if args.open:
        import subprocess

        subprocess.run(["open", str(dash)], check=False)
    return 0


def _cmd_focus(config: AppConfig, args: argparse.Namespace) -> int:
    config.ensure_dirs()
    store = SpeechStore(config.db_path)
    if args.title:
        today = datetime.now(timezone.utc).astimezone(ZoneInfo(config.timezone)).strftime("%Y-%m-%d")
        hid = store.set_focus_habit(
            habit_key=args.key,
            title=args.title,
            target_description=args.target or args.title,
            started_date=today,
        )
        print(f"Set active weekly focus #{hid}: {args.title}")
    else:
        cur = store.get_active_focus()
        if not cur:
            print("No active weekly focus set. Use `speech-improver focus --title \"...\"`.")
        else:
            print(json.dumps(cur, indent=2))
    return 0


def _cmd_status(config: AppConfig, _args: argparse.Namespace) -> int:
    config.ensure_dirs()
    store = SpeechStore(config.db_path)
    inbox = discover_inbox_chunks(config.inbox_dir, phone_clock_offset_ms=config.phone_clock_offset_ms)
    models_status = {spec.name: is_model_ready(config.models_dir, spec) for spec in ALL_ONNX_MODELS}
    vp_info: dict[str, object] | None = None
    if config.voiceprint_path.exists():
        vp = VoiceprintProfile.load(config.voiceprint_path)
        vp_info = {
            "owner": vp.owner,
            "sources": list(vp.source_centroids.keys()),
            "references": len(vp.reference_embeddings),
            "updated_at_utc": vp.updated_at_utc,
        }
    reels = sorted((config.data_dir / "reels").glob("*_me.m4a")) if (config.data_dir / "reels").exists() else []
    native_bin, coreml_ready = _resolve_native_recorder(config)
    payload = {
        "root_dir": str(config.root_dir),
        "paused": is_paused(config),
        "native_swift_recorder_ready": bool(native_bin is not None and coreml_ready),
        "skip_when_mac_speaker_playing": config.skip_when_mac_speaker_playing,
        "asr_backend": config.asr_backend,
        "asr_model": config.parakeet_model if config.asr_backend == "parakeet" else config.whisper_model,
        "strip_fillers": config.strip_fillers,
        "models_ready": models_status,
        "voiceprint": vp_info,
        "inbox_pending_chunks": len(inbox),
        "audit_counts": store.get_audit_counts(),
        "daily_summary_recent": store.get_daily_summary(days=5),
        "audio_reels": [str(r) for r in reels[-5:]],
        "active_focus": store.get_active_focus(),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_practice_analyze(config: AppConfig, args: argparse.Namespace) -> int:
    if args.backend:
        config.asr_backend = args.backend
    watchlist = [w.strip() for w in (args.watchlist or "").split(",") if w.strip()]
    session = analyze_practice_audio(
        config,
        Path(args.audio_path),
        topic_title=args.topic,
        topic_goal=args.goal,
        target_minutes=float(args.target_minutes),
        watchlist=watchlist,
        started_at_ms=args.started_at_ms,
        ended_at_ms=args.ended_at_ms,
        keep_audio=bool(args.keep_audio),
        delete_source=True if args.delete_source else None,
    )
    if args.json:
        print(json.dumps(session, indent=2))
    else:
        print(
            f"Practice Session #{session['id']} ({session['coaching'].get('score_label', 'Analyzed')})\n"
            f"  Topic:   {session['topic_title']}\n"
            f"  Metrics: {session['wpm']} WPM | {session['fillers_per_min']} fillers/min | "
            f"{session['hedges_per_min']} hedges/min | {session['deliberate_pause_count']} clean pauses | "
            f"ending energy {session['energy_dropoff_ratio']}\n"
            f"  Verbatim: \"{session['text']}\""
        )
    return 0


def _cmd_practice_export(config: AppConfig, args: argparse.Namespace) -> int:
    res = export_practice_gemini_prompt(config, int(args.session_id))
    print(json.dumps(res, indent=2))
    return 0


def _cmd_api(config: AppConfig, args: argparse.Namespace) -> int:
    action = args.action
    if action == "dashboard":
        print(json.dumps(build_studio_snapshot(config), ensure_ascii=False))
        return 0
    if action == "toggle-pause":
        cleanup_stale_practice_pause(config)
        currently_paused = config.pause_flag_path.exists()
        set_paused(config, not currently_paused)
        print(json.dumps({"daemon": get_live_daemon_status(config)}, ensure_ascii=False))
        return 0
    if action == "coach-practice":
        if args.session_id is None:
            print(json.dumps({"error": "--session-id is required for coach-practice"}), file=sys.stderr)
            return 1
        updated = coach_practice_session_with_neon(
            config,
            int(args.session_id),
            model_override=args.model,
        )
        print(
            json.dumps(
                {
                    "session": updated,
                    "snapshot": build_studio_snapshot(config),
                },
                ensure_ascii=False,
            )
        )
        return 0
    if action == "coach-daily":
        review = coach_daily_passive_with_neon(
            config,
            target_date=args.date,
            model_override=args.model,
        )
        print(
            json.dumps(
                {
                    "review": review,
                    "snapshot": build_studio_snapshot(config),
                },
                ensure_ascii=False,
            )
        )
        return 0
    if action == "refresh-ai-drills":
        res = refresh_ai_drills_with_neon(config, model_override=args.model)
        print(
            json.dumps(
                {
                    "result": res,
                    "snapshot": build_studio_snapshot(config),
                },
                ensure_ascii=False,
            )
        )
        return 0
    if action == "process-now":
        summary = run_batch_pipeline(
            config,
            allow_unenrolled=False,
            keep_audio=False,
            audio_only=False,
            build_reels=True,
        )
        rep = generate_daily_report(config)
        dash = generate_html_dashboard(config)
        print(
            json.dumps(
                {
                    "summary": summary.__dict__,
                    "report": str(rep),
                    "dashboard": str(dash),
                    "snapshot": build_studio_snapshot(config),
                },
                ensure_ascii=False,
            )
        )
        return 0 if summary.chunks_failed == 0 else 1
    if action == "sync-phone":
        if config.drivesync_dir:
            res = sync_from_folder(config, Path(config.drivesync_dir))
        else:
            res = sync_from_adb(config)
        print(
            json.dumps(
                {
                    "method": res.method,
                    "pulled": res.pulled,
                    "skipped": res.skipped,
                    "deleted_remote": res.deleted_remote,
                    "errors": res.errors,
                    "snapshot": build_studio_snapshot(config),
                },
                ensure_ascii=False,
            )
        )
        return 0 if not res.errors or res.pulled > 0 else 1
    print(json.dumps({"error": f"Unknown api action: {action}"}), file=sys.stderr)
    return 1


def _cmd_benchmark(config: AppConfig, args: argparse.Namespace) -> int:
    summary = run_benchmark(config, model=args.model)
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        da = summary["deterministic_avg"]
        ga = summary["gemini_neon_avg"]
        print(
            f"Benchmark complete ({summary['cases_total']} cases, AI succeeded {summary['ai_succeeded']}/{summary['cases_total']})\n"
            f"  Deterministic : overall={da['overall']} | rewrite={da['rewrite_quality']} | "
            f"diagnosis={da['diagnosis_depth']} | drill={da['drill_personalization']} | latency={da['latency_sec']:.4f}s\n"
            f"  Gemini 4 Neon : overall={ga['overall']} | rewrite={ga['rewrite_quality']} | "
            f"diagnosis={ga['diagnosis_depth']} | drill={ga['drill_personalization']} | "
            f"memory={ga['memory_adaptation']} | latency={ga['latency_sec']:.2f}s\n"
            f"  Report MD     : {summary.get('report_md')}\n"
            f"  Report JSON   : {summary.get('report_json')}"
        )
    return 0 if summary["ai_succeeded"] > 0 else 1


def _cmd_mcp(config: AppConfig, _args: argparse.Namespace) -> int:
    from speech_improver.mcp_server import run_stdio_server

    return run_stdio_server(root_dir=config.root_dir)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="speech-improver",
        description="Lightweight local-first Mac + Android speech capture, verification, and coaching.",
    )
    p.add_argument("--home", type=Path, default=None, help="Override project root directory")
    p.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    s_setup = sub.add_parser("setup", help="Initialize dirs/config and download local ONNX models")
    s_setup.add_argument("--force-models", action="store_true", help="Re-download ONNX models")
    s_setup.add_argument("--force-config", action="store_true", help="Overwrite data/config.json")
    s_setup.set_defaults(func=_cmd_setup)

    s_enroll = sub.add_parser("enroll", help="Enroll your personal voiceprint (Mac or Phone audio)")
    s_enroll.add_argument("--file", type=str, default=None, help="Enroll from an existing audio file")
    s_enroll.add_argument("--seconds", type=float, default=20.0, help="Mic recording duration (seconds)")
    s_enroll.add_argument("--source", type=str, default="mac", help="Source mic label (mac or phone)")
    s_enroll.add_argument("--owner", type=str, default="me", help="Voiceprint owner label")
    s_enroll.add_argument("--append", action="store_true", help="Append to existing voiceprint (e.g., add phone sample)")
    s_enroll.add_argument("--device", default=None, help="Optional sounddevice input device index/name")
    s_enroll.set_defaults(func=_cmd_enroll)

    s_rec = sub.add_parser("record", help="Run lightweight always-on Mac Silero VAD recorder (native Swift by default)")
    s_rec.add_argument("--python", action="store_true", help="Force Python fallback recorder instead of native Swift binary")
    s_rec.add_argument("--device", default=None, help="Optional sounddevice input device index/name (forces Python recorder)")
    s_rec.add_argument("--ext", default=".m4a", choices=[".m4a", ".wav"], help="Chunk audio format")
    s_rec.add_argument("--source", default="mac", help="Source tag in chunk filenames")
    s_rec.add_argument("--max-seconds", type=float, default=None, help="Optional duration limit (for testing)")
    s_rec.set_defaults(func=_cmd_record)

    s_pause = sub.add_parser("pause", help="Pause Mac recording immediately (releases mic)")
    s_pause.set_defaults(func=_cmd_pause)

    s_resume = sub.add_parser("resume", help="Resume Mac recording")
    s_resume.set_defaults(func=_cmd_resume)

    s_sync = sub.add_parser("sync-phone", help="Pull timestamped chunks from Android phone (ADB or folder)")
    s_sync.add_argument("--folder", type=str, default=None, help="Ingest from a local DriveSync/Syncthing folder")
    s_sync.add_argument("--adb", action="store_true", help="Force ADB pull even if drivesync_dir is configured")
    s_sync.add_argument("--serial", type=str, default=None, help="Specific ADB device serial")
    s_sync.add_argument("--keep-remote", action="store_true", help="Do not delete chunks from phone after pull")
    s_sync.set_defaults(func=_cmd_sync_phone)

    s_proc = sub.add_parser("process", help="Deduplicate, voiceprint-filter, transcribe verbatim, and build reels")
    s_proc.add_argument("--backend", choices=["parakeet", "whisper"], default=None, help="Override ASR backend")
    s_proc.add_argument("--sync-phone", action="store_true", help="Sync phone via ADB before processing")
    s_proc.add_argument("--allow-unenrolled", action="store_true", help="Allow processing without a voiceprint (solo testing)")
    s_proc.add_argument("--keep-audio", action="store_true", help="Archive raw inbox chunks instead of deleting")
    s_proc.add_argument("--audio-only", action="store_true", help="Skip local Whisper ASR; build voice-only reel + audio prosody only")
    s_proc.add_argument("--no-reels", action="store_true", help="Skip building daily verified multimodal audio reels")
    s_proc.add_argument("--report", action="store_true", help="Also regenerate daily report & HTML dashboard")
    s_proc.add_argument("--ai-coach", action="store_true", help="Also run Gemini 4 Neon daily coaching & update speaker memory")
    s_proc.set_defaults(func=_cmd_process)

    s_rep = sub.add_parser("report", help="Generate and print daily coaching report")
    s_rep.add_argument("--date", type=str, default=None, help="Target date YYYY-MM-DD (default today)")
    s_rep.add_argument("--no-ollama", action="store_true", help="Skip optional local Ollama LLM call")
    s_rep.set_defaults(func=_cmd_report)

    s_mm = sub.add_parser("export-multimodal", help="Export verified audio reel + longitudinal JSONL dataset + prompt for Gemini")
    s_mm.add_argument("--date", type=str, default=None, help="Target date YYYY-MM-DD (default today)")
    s_mm.add_argument("--days", type=int, default=30, help="Days of longitudinal history to include")
    s_mm.set_defaults(func=_cmd_export_multimodal)

    s_dash = sub.add_parser("dashboard", help="Build local HTML trend dashboard")
    s_dash.add_argument("--days", type=int, default=30, help="Days of history to plot")
    s_dash.add_argument("--open", action="store_true", help="Open dashboard in default browser")
    s_dash.set_defaults(func=_cmd_dashboard)

    s_focus = sub.add_parser("focus", help="View or set active 1-Habit weekly focus")
    s_focus.add_argument("--key", default="custom", help="Metric key (fillers_per_min, hedges_per_min, wpm, trailing_off, custom)")
    s_focus.add_argument("--title", default=None, help="Short focus habit title")
    s_focus.add_argument("--target", default=None, help="Concrete weekly target description")
    s_focus.set_defaults(func=_cmd_focus)

    s_stat = sub.add_parser("status", help="Show recorder, voiceprint, inbox, and DB status")
    s_stat.set_defaults(func=_cmd_status)

    s_pa = sub.add_parser("practice-analyze", help="Analyze a focused practice recording verbatim and save scorecard")
    s_pa.add_argument("audio_path", type=str, help="Path to recorded practice audio (.m4a or .wav)")
    s_pa.add_argument("--topic", type=str, default="Focused Speaking Drill", help="Practice prompt title")
    s_pa.add_argument("--goal", type=str, default="", help="Practice prompt goal")
    s_pa.add_argument("--target-minutes", type=float, default=6.0, help="Target drill duration in minutes")
    s_pa.add_argument("--watchlist", type=str, default="", help="Comma-separated watchlist words to avoid")
    s_pa.add_argument("--started-at-ms", type=int, default=None, help="UTC start epoch ms")
    s_pa.add_argument("--ended-at-ms", type=int, default=None, help="UTC end epoch ms")
    s_pa.add_argument("--backend", choices=["parakeet", "whisper"], default=None, help="Override ASR backend")
    s_pa.add_argument("--keep-audio", action="store_true", help="Archive practice audio instead of deleting")
    s_pa.add_argument("--delete-source", action="store_true", help="Delete source audio file after DB commit even if outside data/")
    s_pa.add_argument("--json", action="store_true", help="Emit full JSON session payload")
    s_pa.set_defaults(func=_cmd_practice_analyze)

    s_pe = sub.add_parser("practice-export", help="Export a Gemini coaching prompt for a practice session")
    s_pe.add_argument("session_id", type=int, help="Practice session ID")
    s_pe.set_defaults(func=_cmd_practice_export)

    s_api = sub.add_parser("api", help="JSON bridge for the standalone macOS Studio app")
    s_api.add_argument(
        "action",
        choices=["dashboard", "toggle-pause", "process-now", "sync-phone", "coach-practice", "coach-daily", "refresh-ai-drills"],
        help="Studio API action",
    )
    s_api.add_argument("--session-id", type=int, default=None, help="Practice session ID (for coach-practice)")
    s_api.add_argument("--date", type=str, default=None, help="Optional YYYY-MM-DD date (for coach-daily)")
    s_api.add_argument("--model", type=str, default=None, help="Optional Gemini 4 Neon model override")
    s_api.set_defaults(func=_cmd_api)

    s_bench = sub.add_parser("benchmark", help="Run parallel Deterministic vs. Gemini 4 Neon coaching benchmark")
    s_bench.add_argument("--model", type=str, default=None, help="Gemini 4 Neon model (default gemini-4-neon-medium)")
    s_bench.add_argument("--json", action="store_true", help="Print full benchmark JSON")
    s_bench.set_defaults(func=_cmd_benchmark)

    s_mcp = sub.add_parser("mcp", help="Run Speech Improver stdio MCP server (for T3 Code)")
    s_mcp.set_defaults(func=_cmd_mcp)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    config = AppConfig.load(root_dir=args.home)
    return int(args.func(config, args))


if __name__ == "__main__":
    raise SystemExit(main())
