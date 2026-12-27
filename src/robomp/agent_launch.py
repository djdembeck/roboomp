"""How omp starts on a checkout whose contents a stranger wrote."""

from __future__ import annotations

import functools
import os
import shutil
import stat
import subprocess
from pathlib import Path

from robomp.config import Settings

UNTRUSTED_PROJECT_FLAG = "--untrusted-project"
_OMP_HELP_TIMEOUT = 30.0


@functools.lru_cache(maxsize=8)
def _supports_untrusted_project(exe: str) -> bool:
    proc = subprocess.run(
        [exe, "--help"],
        capture_output=True,
        text=True,
        timeout=_OMP_HELP_TIMEOUT,
        check=False,
        env={key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ},
        cwd="/",
    )
    if proc.returncode != 0:
        output = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"{exe} --help exited {proc.returncode}: {output[:200]}")
    return UNTRUSTED_PROJECT_FLAG in proc.stdout


def require_untrusted_project_support(command: str, *, path: str | None = None) -> str:
    """Return the absolute path of `command` if that omp can ignore project configuration, else raise.

    The answer is cached per executable for the life of the process.
    """
    exe = shutil.which(command, path=path)
    if exe is None:
        raise RuntimeError(f"cannot review pull requests: {command!r} not found on PATH")
    exe = os.path.abspath(exe)
    try:
        supported = _supports_untrusted_project(exe)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"cannot review pull requests: {exe} --help failed: {exc}") from exc
    if not supported:
        raise RuntimeError(
            f"cannot review pull requests: {exe} does not support {UNTRUSTED_PROJECT_FLAG}, so a contributor's "
            "checkout could configure the agent; upgrade omp and restart robomp"
        )
    return exe


def trusted_launch_dir(settings: Settings) -> Path:
    """An empty directory slots can enter but not write, to start omp in.

    Bun and omp read `.env` and `bunfig.toml` from the directory they start in,
    before they look at any flag.
    """
    path = (settings.workspace_root.parent / "empty-cwd").absolute()
    try:
        path.mkdir(mode=0o755)
    except FileExistsError:
        pass
    else:
        path.chmod(0o755)
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o022 or any(path.iterdir()):
        raise RuntimeError(f"{path} must be an empty directory only the orchestrator's user can write")
    return path


__all__ = ["UNTRUSTED_PROJECT_FLAG", "require_untrusted_project_support", "trusted_launch_dir"]
