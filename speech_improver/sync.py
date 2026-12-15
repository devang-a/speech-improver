"""Android CMF Phone chunk sync (ADB over Wi-Fi/USB + optional DriveSync folder).

Safely pulls UTC-timestamped audio chunks from the phone into `data/inbox/`,
strictly sanitizes & shell-quotes remote paths, verifies non-zero size locally
before removing the remote file, and never touches active `.tmp`/`.pending` files.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from speech_improver.audio_io import SUPPORTED_AUDIO_EXTS
from speech_improver.config import AppConfig

logger = logging.getLogger(__name__)

# Strict allowlist for remote filenames on Android (no spaces, quotes, wildcards, or shell metacharacters)
_SAFE_REMOTE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass
class SyncResult:
    method: str
    pulled: int = 0
    skipped: int = 0
    deleted_remote: int = 0
    errors: list[str] = field(default_factory=list)


def _find_adb() -> str | None:
    return shutil.which("adb") or ("/opt/homebrew/bin/adb" if Path("/opt/homebrew/bin/adb").exists() else None)


def _try_phone_ctl_connect() -> None:
    """Use Devang's ~/.local/bin/phone-ctl auto-discovery if installed and no device attached."""
    phone_ctl = Path.home() / ".local" / "bin" / "phone-ctl"
    if phone_ctl.exists() and os.access(phone_ctl, os.X_OK):
        try:
            subprocess.run([str(phone_ctl), "connect"], capture_output=True, timeout=15, check=False)
        except Exception:
            pass


def _list_adb_devices(adb: str) -> list[str]:
    proc = subprocess.run([adb, "devices"], capture_output=True, text=True, timeout=10, check=False)
    serials: list[str] = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            serials.append(parts[0])
    return serials


def sync_from_adb(
    config: AppConfig,
    serial: str | None = None,
    delete_remote: bool | None = None,
) -> SyncResult:
    """Pull completed audio chunks from Android phone over USB or Wi-Fi ADB."""
    res = SyncResult(method="adb")
    config.ensure_dirs()
    adb = _find_adb()
    if not adb:
        res.errors.append("adb not found on PATH (install with `brew install android-platform-tools`).")
        return res

    devices = _list_adb_devices(adb)
    if not devices:
        _try_phone_ctl_connect()
        devices = _list_adb_devices(adb)

    if not devices:
        res.errors.append(
            "No Android device connected via USB or Wireless ADB. "
            "Connect your Nothing CMF Phone or enable Wireless Debugging."
        )
        return res

    target_serial = serial or devices[0]
    adb_cmd = [adb, "-s", target_serial]
    remote_dir = config.phone_remote_dir.rstrip("/")
    should_delete = config.delete_from_phone_after_sync if delete_remote is None else delete_remote

    # List remote files safely with POSIX shell quoting
    quoted_dir = shlex.quote(remote_dir)
    ls_proc = subprocess.run(
        [*adb_cmd, "shell", f"if [ -d {quoted_dir} ]; then ls -1 -- {quoted_dir}; fi"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if ls_proc.returncode != 0:
        res.errors.append(f"Failed listing remote dir {remote_dir}: {ls_proc.stderr.strip()}")
        return res

    filenames = [line.strip() for line in ls_proc.stdout.splitlines() if line.strip()]
    for name in filenames:
        if name.startswith(".") or name.endswith(".tmp") or name.endswith(".part"):
            res.skipped += 1
            continue
        # Reject path traversal, spaces, wildcards, or any shell metacharacters
        if not _SAFE_REMOTE_FILENAME_RE.match(name):
            logger.warning("Skipping unsafe remote filename on phone: %r", name)
            res.skipped += 1
            continue
        if Path(name).suffix.lower() not in SUPPORTED_AUDIO_EXTS:
            res.skipped += 1
            continue

        remote_path = f"{remote_dir}/{name}"
        local_dest = config.inbox_dir / name
        local_tmp = config.inbox_dir / f".{name}.tmp"

        if local_dest.exists() and local_dest.stat().st_size > 0:
            res.skipped += 1
            continue

        pull_proc = subprocess.run(
            [*adb_cmd, "pull", remote_path, str(local_tmp)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if pull_proc.returncode != 0 or not local_tmp.exists() or local_tmp.stat().st_size == 0:
            local_tmp.unlink(missing_ok=True)
            res.errors.append(f"Failed pulling {name}: {pull_proc.stderr.strip()}")
            continue

        local_tmp.replace(local_dest)
        res.pulled += 1

        if should_delete:
            rm_proc = subprocess.run(
                [*adb_cmd, "shell", f"rm -f -- {shlex.quote(remote_path)}"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if rm_proc.returncode == 0:
                res.deleted_remote += 1
            else:
                res.errors.append(f"Pulled {name} but failed deleting remote copy: {rm_proc.stderr.strip()}")

    return res


def sync_from_folder(
    config: AppConfig,
    source_dir: Path,
    delete_source: bool | None = None,
) -> SyncResult:
    """Ingest phone audio chunks from a local DriveSync / Syncthing folder."""
    res = SyncResult(method="folder")
    config.ensure_dirs()
    src = Path(source_dir).expanduser()
    if not src.is_dir():
        res.errors.append(f"Sync folder does not exist: {src}")
        return res

    should_delete = config.delete_from_phone_after_sync if delete_source is None else delete_source

    for p in sorted(src.iterdir()):
        if not p.is_file():
            continue
        if p.name.startswith(".") or p.name.endswith(".tmp") or p.name.endswith(".part"):
            res.skipped += 1
            continue
        if p.suffix.lower() not in SUPPORTED_AUDIO_EXTS:
            res.skipped += 1
            continue

        dest = config.inbox_dir / p.name
        tmp = config.inbox_dir / f".{p.name}.tmp"
        if dest.exists() and dest.stat().st_size > 0:
            res.skipped += 1
            continue

        try:
            shutil.copy2(p, tmp)
            if tmp.stat().st_size == 0:
                tmp.unlink(missing_ok=True)
                res.errors.append(f"Empty file skipped: {p.name}")
                continue
            tmp.replace(dest)
            res.pulled += 1
            if should_delete:
                p.unlink(missing_ok=True)
                res.deleted_remote += 1
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            res.errors.append(f"Failed copying {p.name}: {exc}")

    return res
