"""Tests for CLI commands, sync safety, recorder pause/resume, and hallucination guard."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from speech_improver.cli import main as cli_main
from speech_improver.config import AppConfig
from speech_improver.recorder import MacVadRecorder, find_builtin_mac_mic_device, is_paused, set_paused
from speech_improver.sync import sync_from_adb
from speech_improver.transcriber import (
    MlxWhisperTranscriber,
    ParakeetMlxTranscriber,
    create_transcriber,
    is_likely_hallucination,
    merge_subword_tokens,
)
from speech_improver.vad import SpeechSegment


def test_pause_resume_and_status_cli(tmp_path: Path, capsys) -> None:
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()

    assert is_paused(cfg) is False
    assert cli_main(["--home", str(tmp_path), "pause"]) == 0
    assert is_paused(cfg) is True

    assert cli_main(["--home", str(tmp_path), "resume"]) == 0
    assert is_paused(cfg) is False

    assert cli_main(["--home", str(tmp_path), "focus", "--key", "fillers_per_min", "--title", "Pause instead of like", "--target", "< 2/min"]) == 0
    assert cli_main(["--home", str(tmp_path), "status"]) == 0
    out = capsys.readouterr().out
    assert "Pause instead of like" in out
    assert '"strip_fillers": false' in out


def test_recorder_save_segment_writes_atomic_utc_file(tmp_path: Path) -> None:
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    rec = MacVadRecorder(config=cfg, audio_ext=".wav", source="mac")

    # Too short (<0.5s) is skipped
    short = SpeechSegment(0, 4000, np.ones(4000, dtype=np.float32) * 0.1, 16000)
    assert rec._save_segment(short, stream_origin_ms=1797301200000) is None

    # Valid 1.2s segment is saved atomically with UTC timestamps
    valid = SpeechSegment(16000, 35200, np.ones(19200, dtype=np.float32) * 0.1, 16000)
    saved = rec._save_segment(valid, stream_origin_ms=1797301200000)
    assert saved is not None and saved.exists()
    assert saved.name.startswith("1797301201000_1797301202200_mac_")


def test_hallucination_guard_keeps_real_short_utterances() -> None:
    assert is_likely_hallucination("Thanks for watching.", no_speech_prob=0.1) is True
    assert is_likely_hallucination("Thank you.", no_speech_prob=0.85) is True
    # Real polite "Thank you." with confident speech probability is KEPT
    assert is_likely_hallucination("Thank you.", no_speech_prob=0.15) is False
    assert is_likely_hallucination("Um, yeah, I basically agree.", no_speech_prob=0.2) is False


def test_sync_from_adb_blocks_path_traversal_and_tmp_files(tmp_path: Path) -> None:
    cfg = AppConfig(root_dir=tmp_path)
    cfg.ensure_dirs()

    def fake_run(cmd, *args, **kwargs):
        proc = MagicMock()
        proc.returncode = 0
        proc.stderr = ""
        if cmd[1:] == ["devices"]:
            proc.stdout = "List of devices attached\nANDROIDTEST001\tdevice\n"
        elif "ls -1" in " ".join(cmd):
            proc.stdout = (
                "../evil.m4a\n"
                ".pending-123.m4a\n"
                "1797301200000_1797301205000_phone_ok.m4a.tmp\n"
                "1797301200000_1797301205000_phone_ok.m4a\n"
            )
        elif "pull" in cmd:
            dest = Path(cmd[-1])
            dest.write_bytes(b"valid-m4a-payload")
            proc.stdout = "1 file pulled"
        else:
            proc.stdout = ""
        return proc

    with patch("speech_improver.sync._find_adb", return_value="/opt/homebrew/bin/adb"), patch(
        "speech_improver.sync.subprocess.run", side_effect=fake_run
    ):
        res = sync_from_adb(cfg, delete_remote=True)

    assert res.pulled == 1
    assert res.deleted_remote == 1
    assert (cfg.inbox_dir / "1797301200000_1797301205000_phone_ok.m4a").exists()
    assert not (tmp_path / "evil.m4a").exists()


def test_find_builtin_mac_mic_strictly_excludes_airpods_and_iphone() -> None:
    fake_devices = [
        {"name": "Devang's AirPods Pro", "max_input_channels": 1},
        {"name": "iPhone Microphone", "max_input_channels": 1},
        {"name": "MacBook Air Speakers", "max_input_channels": 0},
        {"name": "MacBook Air Microphone", "max_input_channels": 1},
    ]
    with patch("sounddevice.query_devices", return_value=fake_devices):
        assert find_builtin_mac_mic_device() == 3

    only_airpods = [
        {"name": "Devang's AirPods Pro", "max_input_channels": 1},
        {"name": "Sony WH-1000XM5", "max_input_channels": 1},
        {"name": "BlackHole 2ch", "max_input_channels": 2},
    ]
    with patch("sounddevice.query_devices", return_value=only_airpods):
        assert find_builtin_mac_mic_device() is None


def test_merge_subword_tokens_and_transcriber_factory(tmp_path: Path) -> None:
    raw = [
        ("...", 0.0, 0.05),  # Leading punctuation-only artifact skipped
        (" Um", 0.05, 0.24),
        (",", 0.24, 0.30),
        (" I", 0.50, 0.65),
        (" bas", 0.70, 0.85),
        ("ic", 0.85, 0.95),
        ("ally", 0.95, 1.15),
        (" agree", None, 1.60),  # None timestamp handled safely
        (".", 1.60, 1.65),
    ]
    words = merge_subword_tokens(raw)
    assert [w.word for w in words] == ["Um,", "I", "basically", "agree."]
    assert words[2].start == 0.70
    assert words[2].end == 1.15
    assert words[3].start >= words[2].end

    cfg_p = AppConfig(root_dir=tmp_path, asr_backend="parakeet")
    assert isinstance(create_transcriber(cfg_p), ParakeetMlxTranscriber)

    cfg_w = AppConfig(root_dir=tmp_path, asr_backend="whisper")
    assert isinstance(create_transcriber(cfg_w), MlxWhisperTranscriber)


