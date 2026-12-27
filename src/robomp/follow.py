"""Fill a repo's compile cache from its default branch (`robomp cache follow`).

Builds each new default-branch commit with the environment agents build with, so
a compiler cache such as kache already holds what a fresh checkout needs. What it
writes is trusted by every later run, contributors' pull requests included. It
therefore runs apart from the agents: in a container of its own, as a user no
slot has, with its own `/data` holding the same cache paths. Agents mount only
the resulting store, and cannot write to it.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

from robomp.repo_config import RepoProfile
from robomp.sandbox import Workspace, _prepare_slot_runtime_env

log = logging.getLogger(__name__)

_FETCH_TIMEOUT = 600.0
_COMMAND_TIMEOUT = 3600.0


def _follow_env(profile: RepoProfile, workspace: Workspace, toolchains_root: Path) -> dict[str, str]:
    assert profile.workspace.follow is not None
    home = workspace.root / "home"
    home.mkdir(parents=True, exist_ok=True)
    return {
        **os.environ,
        "HOME": str(home),
        "GIT_TERMINAL_PROMPT": "0",
        **_prepare_slot_runtime_env(
            workspace,
            None,
            workspace_config=profile.workspace,
            toolchains=profile.toolchains,
            toolchains_root=toolchains_root,
        ),
        **profile.workspace.follow.env,
    }


def _check_out(repo_dir: Path, url: str) -> str:
    """Put the default branch's newest commit in `repo_dir` and return its SHA. Ignored files stay."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            timeout=_FETCH_TIMEOUT,
        ).stdout.strip()

    if not (repo_dir / ".git").is_dir():
        repo_dir.mkdir(parents=True, exist_ok=True)
        git("init", "--quiet")
    git("fetch", "--quiet", "--depth=1", url, "HEAD")
    git("checkout", "--quiet", "--force", "--detach", "FETCH_HEAD")
    git("clean", "--quiet", "-ffd")
    return git("rev-parse", "HEAD")


def _build(profile: RepoProfile, workspace: Workspace, toolchains_root: Path, sha: str) -> bool:
    """Run every `follow` command; whether all succeeded."""
    follow = profile.workspace.follow
    assert follow is not None
    # From empty build directories every unit goes through the compile cache,
    # which marks what is still in use before the cache evicts by age.
    for cache in profile.workspace.shared_caches:
        if cache.per_slot and cache.env not in follow.env:
            shutil.rmtree(cache.path, ignore_errors=True)
    env = _follow_env(profile, workspace, toolchains_root)
    ok = True
    for command in follow.commands:
        started = time.monotonic()
        try:
            proc = subprocess.run(
                ["bash", "-c", command],
                cwd=workspace.repo_dir,
                env=env,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=_COMMAND_TIMEOUT,
            )
            passed, output = proc.returncode == 0, proc.stdout
        except subprocess.TimeoutExpired:
            passed, output = False, f"timed out after {_COMMAND_TIMEOUT:.0f}s"
        ok = ok and passed
        extra = {"sha": sha, "command": command, "seconds": round(time.monotonic() - started, 1)}
        lines = output.rstrip().splitlines()
        if passed:
            log.info("follow command ok", extra={**extra, "output": lines[-1] if lines else ""})
        else:
            log.warning("follow command failed", extra={**extra, "output": "\n".join(lines[-40:])})
    return ok


def follow_repo(
    repo: str,
    profile: RepoProfile,
    *,
    url: str,
    root: Path,
    toolchains_root: Path,
    every: float,
    once: bool = False,
) -> bool:
    """Build the default branch in `root` whenever it has a new commit, checking every `every` seconds.

    Returns only with `once`: whether the checkout and every command succeeded.
    A commit that fails to build is not tried again; the next one is.
    """
    workspace = Workspace(
        root=root,
        repo_dir=root / "repo",
        session_dir=root / "session",
        context_dir=root / "context",
        artifacts_dir=root / "artifacts",
        branch="HEAD",
        repo_full_name=repo,
        issue_number="follow",
        profile=profile,
    )
    built = ""
    while True:
        started = time.monotonic()
        ok = False
        try:
            sha = _check_out(workspace.repo_dir, url)
            if sha != built:
                ok = _build(profile, workspace, toolchains_root, sha)
                built = sha
        except (OSError, subprocess.SubprocessError):
            log.exception("follow round failed", extra={"repo": repo})
        if once:
            return ok
        time.sleep(max(0.0, every - (time.monotonic() - started)))
