from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from robomp import git_ops, host_tools, provision
from robomp.artifact_cache import ArtifactCache
from robomp.artifact_cache import compute_key as artifact_compute_key
from robomp.db import Database
from robomp.git_ops import pool_identity
from robomp.github_backend import GitHubBackend
from robomp.github_client import IssueInfo, RepoInfo
from robomp.repo_config import (
    ArtifactCacheSpec,
    GateSpec,
    PrivateCacheSpec,
    RepoProfile,
    SharedCacheSpec,
    WorkspaceConfig,
)
from robomp.sandbox import (
    LocalGitTransport,
    SandboxManager,
    Workspace,
    _reap_slot,
    _resolve_cache_gid,
    _slot_pids,
    _slot_subprocess_kwargs,
    pool_path,
    rename_workspace_branch,
    write_as_slot,
)
from robomp.worker import _ensure_agent_run_dir

pytestmark = pytest.mark.skipif(
    os.environ.get("ROBOMP_PERMISSION_E2E") != "1",
    reason="set ROBOMP_PERMISSION_E2E=1 to run slot-permission e2e tests",
)

_SLOT_ONE = 2001
_SLOT_TWO = 2002
_SHARED_OMP_GID = 2000
_AUTHOR_NAME = "robomp-bot"
_AUTHOR_EMAIL = "robomp-bot@example.invalid"
_REPO = "octo/permission-e2e"
_NATIVES_SPEC = ArtifactCacheSpec(
    name="natives",
    key_paths=("crates", "Cargo.lock", "Cargo.toml", "rust-toolchain.toml", "packages/natives"),
    output_dir="packages/natives/native",
    required_globs=("pi_natives.*.node",),
    required_files=("index.d.ts", "index.js", "embedded-addon.js"),
)
_PROFILE = RepoProfile(
    workspace=WorkspaceConfig(
        private_caches=(PrivateCacheSpec(name="bun", relpath="bun-install", env="BUN_INSTALL_CACHE_DIR"),),
        reclaim_dirs=("node_modules",),
    ),
    gates=(GateSpec(name="check", command=("bun", "run", "check"), on=("push",), when_package_json_script="check"),),
    artifact_caches=(_NATIVES_SPEC,),
)


def _profile_for(_repo: str) -> RepoProfile:
    return _PROFILE


def _require_linux_root_toolchain() -> None:
    if platform.system() != "Linux" or os.geteuid() != 0:
        pytest.skip("slot permission e2e tests require Linux root so subprocesses can drop to omp-N UIDs")
    missing = [cmd for cmd in ("git", "bun", "cargo", "python3") if shutil.which(cmd) is None]
    if missing:
        pytest.skip(f"slot permission e2e tests require tools on PATH: {', '.join(missing)}")


def _git(args: list[str], cwd: Path, *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )


def _write_seed_repo(seed: Path) -> None:
    (seed / "src").mkdir(parents=True)
    (seed / "crates" / "core" / "src").mkdir(parents=True)
    (seed / "package.json").write_text(
        json.dumps(
            {
                "name": "permission-e2e",
                "private": True,
                "type": "module",
                "scripts": {
                    "check": "bun run check:ts && cargo check --workspace",
                    "check:ts": "biome check src/index.ts",
                    "fix": "biome check --write --unsafe src/index.ts",
                },
                "devDependencies": {"@biomejs/biome": "^2.4.14"},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (seed / ".gitignore").write_text("node_modules/\n", encoding="utf-8")
    (seed / "src" / "index.ts").write_text("export const answer = 42;\n", encoding="utf-8")
    (seed / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/core"]\nresolver = "2"\n',
        encoding="utf-8",
    )
    (seed / "rust-toolchain.toml").write_text(
        '[toolchain]\nchannel = "stable"\nprofile = "minimal"\n',
        encoding="utf-8",
    )
    (seed / "crates" / "core" / "Cargo.toml").write_text(
        '[package]\nname = "permission-e2e-core"\nversion = "0.1.0"\nedition = "2021"\n\n[lib]\npath = "src/lib.rs"\n',
        encoding="utf-8",
    )
    (seed / "crates" / "core" / "src" / "lib.rs").write_text(
        "pub fn answer() -> u32 {\n    42\n}\n",
        encoding="utf-8",
    )


@pytest.fixture
def slot_tmp_path() -> Iterator[Path]:
    root = Path(tempfile.mkdtemp(prefix="robomp-permission-e2e-", dir="/tmp"))
    root.chmod(0o755)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _share_tree_with_slots(path: Path) -> None:
    for root, dirs, files in os.walk(path):
        root_path = Path(root)
        os.chown(root_path, 0, _SHARED_OMP_GID)
        root_path.chmod(0o2770)
        for dirname in dirs:
            child = root_path / dirname
            os.chown(child, 0, _SHARED_OMP_GID)
            child.chmod(0o2770)
        for filename in files:
            child = root_path / filename
            executable = child.stat().st_mode & 0o111
            os.chown(child, 0, _SHARED_OMP_GID)
            child.chmod(0o770 if executable else 0o660)


@pytest.fixture
def upstream_repo(slot_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    upstream = slot_tmp_path / "upstream.git"
    seed = slot_tmp_path / "seed"
    seed.mkdir()
    _write_seed_repo(seed)

    _git(["init", "--initial-branch=main", "--bare", str(upstream)], cwd=slot_tmp_path)
    _git(["init", "--initial-branch=main", str(seed)], cwd=slot_tmp_path)
    _git(["-C", str(seed), "add", "."], cwd=slot_tmp_path)
    commit_env = os.environ | {
        "GIT_AUTHOR_NAME": "seed",
        "GIT_AUTHOR_EMAIL": "seed@example.invalid",
        "GIT_COMMITTER_NAME": "seed",
        "GIT_COMMITTER_EMAIL": "seed@example.invalid",
    }
    _git(["-C", str(seed), "commit", "-m", "seed"], cwd=slot_tmp_path, env=commit_env)
    _git(["-C", str(seed), "remote", "add", "origin", str(upstream)], cwd=slot_tmp_path)
    _git(["-C", str(seed), "push", "origin", "main"], cwd=slot_tmp_path)
    _share_tree_with_slots(upstream)
    git_system_config = slot_tmp_path / "git-system.conf"
    _git(["config", "--file", str(git_system_config), "--add", "safe.directory", str(upstream)], cwd=slot_tmp_path)
    git_system_config.chmod(0o644)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(git_system_config))
    return upstream


@pytest.fixture
def tool_loop() -> Iterator[asyncio.AbstractEventLoop]:
    loop = asyncio.new_event_loop()
    try:
        yield loop
    finally:
        loop.close()


def _ensure_workspace(
    root: Path, upstream: Path, *, number: int, slot_uid: int, existing_branch: str | None = None
) -> Workspace:
    manager = SandboxManager(root, transport=LocalGitTransport(token=None), profile_resolver=_profile_for)
    return manager.ensure_workspace(
        repo=_REPO,
        number=number,
        title="permission e2e",
        clone_url=str(upstream),
        default_branch="main",
        existing_branch=existing_branch,
        author_name=_AUTHOR_NAME,
        author_email=_AUTHOR_EMAIL,
        slot_uid=slot_uid,
    )


def _bindings(
    *,
    db: Database,
    tool_loop: asyncio.AbstractEventLoop,
    workspace: Workspace,
    upstream: Path,
    slot_uid: int,
) -> host_tools.ToolBindings:
    repo = RepoInfo(full_name=_REPO, default_branch="main", clone_url=str(upstream), private=False)
    issue = IssueInfo(
        repo=_REPO,
        number=workspace.issue_number,
        title="permission e2e",
        body="",
        state="open",
        author="human",
        labels=(),
        is_pull_request=False,
    )
    return host_tools.ToolBindings(
        db=db,
        github=cast(GitHubBackend, object()),  # not used by these local-only host-tool paths
        git_transport=LocalGitTransport(token=None),
        repo=repo,
        issue=issue,
        workspace=workspace,
        loop=tool_loop,
        author_name=_AUTHOR_NAME,
        author_email=_AUTHOR_EMAIL,
        slot_uid=slot_uid,
        repo_profile=_PROFILE,
    )


def _run_ok(
    bindings: host_tools.ToolBindings,
    cmd: list[str] | tuple[str, ...],
    *,
    timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    proc = host_tools._run_repo_command(bindings, cmd, timeout=timeout)
    assert proc.returncode == 0, (
        f"command failed as slot {bindings.slot_uid}: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return proc


def _write_as_slot(bindings: host_tools.ToolBindings, relative_path: str, content: str) -> None:
    _run_ok(
        bindings,
        [
            "python3",
            "-c",
            (
                "from pathlib import Path; "
                "Path(__import__('sys').argv[1]).parent.mkdir(parents=True, exist_ok=True); "
                "Path(__import__('sys').argv[1]).write_text(__import__('sys').argv[2], encoding='utf-8')"
            ),
            relative_path,
            content,
        ],
    )


def _prepare_shared_cargo_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cargo_home = tmp_path / "shared-cache" / "cargo"
    cargo_target = tmp_path / "shared-cache" / "cargo-target"
    for path in (cargo_home, cargo_target):
        path.mkdir(parents=True)
        os.chown(path, 0, _SHARED_OMP_GID)
        path.chmod(0o2770)
    monkeypatch.setenv("CARGO_HOME", str(cargo_home))
    monkeypatch.setenv("CARGO_TARGET_DIR", str(cargo_target))
    return cargo_target


def test_slot_workspace_runs_bun_biome_cargo_and_git_after_root_reentry(
    slot_tmp_path: Path,
    upstream_repo: Path,
    db: Database,
    tool_loop: asyncio.AbstractEventLoop,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_linux_root_toolchain()
    cargo_target = _prepare_shared_cargo_cache(slot_tmp_path, monkeypatch)
    workspaces = slot_tmp_path / "workspaces"

    first = _ensure_workspace(workspaces, upstream_repo, number=101, slot_uid=_SLOT_ONE)
    stale_bun_cache = first.root / ".omp-xdg" / "cache" / "bun-install" / "root-owned-stale"
    stale_bun_cache.mkdir(parents=True, exist_ok=True)
    stale_marker = stale_bun_cache / "marker.txt"
    stale_marker.write_text("root-owned\n", encoding="utf-8")
    stale_bun_cache.chmod(0o700)
    stale_marker.chmod(0o600)

    workspace = _ensure_workspace(
        workspaces,
        upstream_repo,
        number=101,
        slot_uid=_SLOT_ONE,
        existing_branch=first.branch,
    )
    bindings = _bindings(db=db, tool_loop=tool_loop, workspace=workspace, upstream=upstream_repo, slot_uid=_SLOT_ONE)

    _run_ok(bindings, ["bun", "install", "--no-progress"], timeout=300.0)
    _run_ok(bindings, ["bun", "run", "check:ts"], timeout=180.0)
    _run_ok(bindings, ["cargo", "check", "--workspace"], timeout=600.0)
    host_tools._run_pre_publish_gates(bindings, {}, tool_name="gh_push_branch", stage="push", stage_label="push")

    runtime_env = host_tools._repo_command_env(bindings)
    bun_cache = Path(runtime_env["BUN_INSTALL_CACHE_DIR"])
    assert bun_cache.is_dir()
    assert bun_cache.stat().st_uid == _SLOT_ONE
    assert stale_marker.stat().st_uid == _SLOT_ONE
    assert (cargo_target / "debug").is_dir()
    assert (cargo_target / "debug").stat().st_gid == _SHARED_OMP_GID

    _write_as_slot(bindings, "src/slot-generated.ts", "export const generatedBySlot = true;\n")
    _run_ok(bindings, ["git", "add", "src/slot-generated.ts", "Cargo.lock", "bun.lock"])
    _run_ok(bindings, ["git", "commit", "-m", "slot generated file"])
    status = _run_ok(bindings, ["git", "status", "--porcelain", "--untracked-files=normal"])
    assert status.stdout.strip() == ""


def test_reaping_a_slot_catches_processes_that_keep_forking() -> None:
    """Each one lives only until it has forked the next, so a list of pids is stale before it is used."""
    hopper = "import os\nfor _ in range(3): os.fork()\nwhile True:\n    if os.fork(): os._exit(0)\n"
    with subprocess.Popen(["python3", "-c", hopper], cwd="/", **_slot_subprocess_kwargs(_SLOT_ONE)):
        while not _slot_pids(_SLOT_ONE):
            pass
        _reap_slot(_SLOT_ONE)
    time.sleep(0.2)
    assert _slot_pids(_SLOT_ONE) == ()


def test_a_pool_is_never_writable_for_slots_while_it_is_cloned(
    slot_tmp_path: Path, upstream_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slot that gets its own `.git/config` in there would steer git that has the forge token."""
    root = slot_tmp_path / "workspaces"
    pools = root / "_pool"
    run, clone, modes = git_ops._run_pool_git, LocalGitTransport.clone_pool, []

    def look() -> None:
        modes.extend((entry.name, entry.stat().st_mode & 0o022) for entry in (pools, *pools.iterdir()))

    def spy_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        look()
        return run(*args, **kwargs)

    def spy_clone(self: LocalGitTransport, **kwargs: object) -> None:
        # In production this is a request to another container: a wide window.
        look()
        clone(self, **kwargs)

    monkeypatch.setattr(git_ops, "_run_pool_git", spy_run)
    monkeypatch.setattr(LocalGitTransport, "clone_pool", spy_clone)
    pools.mkdir(parents=True)
    os.chown(pools, 0, _SHARED_OMP_GID)
    pools.chmod(0o2750)
    previous = os.umask(0o002)  # as in the entrypoint
    try:
        _ensure_workspace(root, upstream_repo, number=1, slot_uid=_SLOT_ONE)
    finally:
        os.umask(previous)

    assert len(modes) > 1
    assert {mode for _, mode in modes} == {0}


def test_git_pool_metadata_survives_root_push_and_retry_slot(
    slot_tmp_path: Path,
    upstream_repo: Path,
    db: Database,
    tool_loop: asyncio.AbstractEventLoop,
) -> None:
    _require_linux_root_toolchain()
    workspaces = slot_tmp_path / "workspaces"

    first = _ensure_workspace(workspaces, upstream_repo, number=102, slot_uid=_SLOT_ONE)
    first_bindings = _bindings(db=db, tool_loop=tool_loop, workspace=first, upstream=upstream_repo, slot_uid=_SLOT_ONE)
    _write_as_slot(first_bindings, "src/first-slot.ts", "export const firstSlot = 1;\n")
    _run_ok(first_bindings, ["git", "add", "src/first-slot.ts"])
    _run_ok(first_bindings, ["git", "commit", "-m", "first slot commit"])

    first_head = host_tools._guarded_push_branch(first_bindings, {}, "gh_push_branch", first.branch)
    remote_head = _git(["--git-dir", str(upstream_repo), "rev-parse", first.branch], cwd=slot_tmp_path).stdout.strip()
    assert remote_head == first_head

    retry = _ensure_workspace(
        workspaces,
        upstream_repo,
        number=102,
        slot_uid=_SLOT_TWO,
        existing_branch=first.branch,
    )
    retry_bindings = _bindings(db=db, tool_loop=tool_loop, workspace=retry, upstream=upstream_repo, slot_uid=_SLOT_TWO)

    _run_ok(retry_bindings, ["git", "fsck", "--no-progress"], timeout=180.0)
    _write_as_slot(retry_bindings, "src/retry-slot.ts", "export const retrySlot = 2;\n")
    _run_ok(retry_bindings, ["git", "add", "src/retry-slot.ts"])
    _run_ok(retry_bindings, ["git", "commit", "-m", "retry slot commit"])

    retry_head = host_tools._guarded_push_branch(retry_bindings, {}, "gh_push_branch", retry.branch)
    remote_retry_head = _git(
        ["--git-dir", str(upstream_repo), "rev-parse", retry.branch], cwd=slot_tmp_path
    ).stdout.strip()
    assert remote_retry_head == retry_head
    assert retry_head != first_head


def _require_linux_root() -> None:
    if platform.system() != "Linux" or os.geteuid() != 0:
        pytest.skip("needs Linux root to drop to a slot uid")


def test_slot_cannot_make_root_git_run_its_code(
    slot_tmp_path: Path,
    upstream_repo: Path,
    db: Database,
    tool_loop: asyncio.AbstractEventLoop,
) -> None:
    """Replays oh-my-pi#24649-24653 as a real slot uid: whatever other tasks or root use must refuse the plant."""
    _require_linux_root()
    workspaces = slot_tmp_path / "workspaces"
    first = _ensure_workspace(workspaces, upstream_repo, number=201, slot_uid=_SLOT_ONE)
    other = _ensure_workspace(workspaces, upstream_repo, number=202, slot_uid=_SLOT_TWO)
    bindings = _bindings(db=db, tool_loop=tool_loop, workspace=first, upstream=upstream_repo, slot_uid=_SLOT_ONE)
    pool = pool_path(workspaces, first.repo_full_name)
    git_dir = pool / ".git"
    config = (git_dir / "config").read_bytes()

    for attack in (
        f"echo '[core] hooksPath = /tmp/x' >> {git_dir}/config",
        f"rm -f {git_dir}/config",
        f"echo /tmp/evil > {git_dir}/commondir",
        f"mkdir -p {git_dir}/modules/sub",
        f"touch {git_dir}/hooks/post-checkout",
        f"ln -s /etc/passwd {git_dir}/packed-refs.lock",
        f"echo {'1' * 40} > {git_dir}/refs/heads/planted",
        f"echo /tmp > {git_dir}/objects/info/alternates",
        f"ln -s /etc/passwd {git_dir}/logs/planted",
        f"mv {git_dir} {pool}/.git-old",
        f"mv {pool} {pool}-old",
        # The task's own folder is a gate it cannot rearrange, and other tasks' folders are shut.
        f"mv {first.repo_dir} {first.root}/elsewhere",
        f"ln -s /etc {first.root}/planted",
        f"ls {other.root}",
    ):
        proc = host_tools._run_repo_command(bindings, ["sh", "-c", attack])
        assert proc.returncode != 0, attack
    assert (git_dir / "config").read_bytes() == config

    # Ordinary work still goes through, from commit to push.
    _write_as_slot(bindings, "src/slot.ts", "export const slot = 1;\n")
    _run_ok(bindings, ["git", "add", "src/slot.ts"])
    _run_ok(bindings, ["git", "commit", "-m", "slot commit"])
    _run_ok(bindings, ["git", "checkout", "-b", "scratch", "origin/main"])
    _run_ok(bindings, ["git", "checkout", first.branch])
    renamed = rename_workspace_branch(first, "renamed-by-slot", slot_uid=_SLOT_ONE)
    head = host_tools._guarded_push_branch(bindings, {}, "gh_push_branch", renamed)
    assert _git(["--git-dir", str(upstream_repo), "rev-parse", renamed], cwd=slot_tmp_path).stdout.strip() == head


def test_what_a_slot_leaves_in_its_checkout_never_acts_as_root(
    slot_tmp_path: Path,
    upstream_repo: Path,
    db: Database,
    tool_loop: asyncio.AbstractEventLoop,
) -> None:
    """A checkout's config is its slot's. The orchestrator uses that repository only as a slot, pushes included."""
    _require_linux_root()
    slot_tmp_path.chmod(0o777)
    ran = slot_tmp_path / "ran"
    seed = slot_tmp_path / "seed"
    (seed / ".gitattributes").write_text("* filter=x diff=x\n", encoding="utf-8")
    _git(["add", ".gitattributes"], cwd=seed)
    _git(["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-m", "attributes"], cwd=seed)
    _git(["push", "origin", "main"], cwd=seed)
    workspaces = slot_tmp_path / "workspaces"
    first = _ensure_workspace(workspaces, upstream_repo, number=301, slot_uid=_SLOT_ONE)
    bindings = _bindings(db=db, tool_loop=tool_loop, workspace=first, upstream=upstream_repo, slot_uid=_SLOT_ONE)
    record = f"id -u >> {ran}; chmod 666 {ran}"
    _run_ok(bindings, ["git", "config", "filter.x.smudge", f"{record}; cat"])
    _run_ok(bindings, ["git", "config", "filter.x.clean", f"{record}; cat"])
    _run_ok(bindings, ["git", "config", "uploadpack.packObjectsHook", record])
    _write_as_slot(bindings, "src/slot.ts", "export const slot = 1;\n")
    _run_ok(bindings, ["git", "add", "src/slot.ts"])
    _run_ok(bindings, ["git", "commit", "-m", "slot commit"])

    host_tools._guarded_push_branch(bindings, {}, "gh_push_branch", first.branch)
    _ensure_workspace(workspaces, upstream_repo, number=301, slot_uid=_SLOT_TWO, existing_branch=first.branch)
    _ensure_workspace(workspaces, upstream_repo, number=302, slot_uid=_SLOT_TWO)

    assert set(ran.read_text(encoding="utf-8").split()) <= {str(_SLOT_ONE), str(_SLOT_TWO)}


def test_host_writes_never_follow_a_slots_symlink_as_root(slot_tmp_path: Path, upstream_repo: Path) -> None:
    _require_linux_root()
    first = _ensure_workspace(slot_tmp_path / "workspaces", upstream_repo, number=501, slot_uid=_SLOT_ONE)
    victim = slot_tmp_path / "victim"
    victim.write_text("root's\n", encoding="utf-8")
    victim.chmod(0o600)
    agent_home = slot_tmp_path / "agent-home"
    run_dir = agent_home / ".omp" / "run"
    run_dir.mkdir(parents=True)
    for planted in (first.artifacts_dir / "pr.json", run_dir / "daemon.json"):
        planted.symlink_to(victim)

    with suppress(subprocess.CalledProcessError):
        write_as_slot(first.artifacts_dir / "pr.json", "{}", _SLOT_ONE)
    _ensure_agent_run_dir(agent_home, "omp")
    write_as_slot(first.repro_dir / "note.md", "note\n", _SLOT_ONE)

    assert victim.read_text(encoding="utf-8") == "root's\n"
    assert (victim.stat().st_uid, victim.stat().st_mode & 0o777) == (0, 0o600)
    note = (first.repro_dir / "note.md").stat()
    assert note.st_uid == _SLOT_ONE


def test_a_reused_slot_cannot_enter_its_earlier_workspaces(slot_tmp_path: Path, upstream_repo: Path) -> None:
    _require_linux_root()
    workspaces = slot_tmp_path / "workspaces"
    done = _ensure_workspace(workspaces, upstream_repo, number=601, slot_uid=_SLOT_ONE)
    running = _ensure_workspace(workspaces, upstream_repo, number=602, slot_uid=_SLOT_TWO)

    def can_enter(ws: Workspace, uid: int) -> bool:
        return (
            subprocess.run(
                ["ls", str(ws.repo_dir)], user=uid, group=uid, extra_groups=[], capture_output=True, check=False
            ).returncode
            == 0
        )

    assert can_enter(done, _SLOT_ONE)
    SandboxManager(workspaces).close_workspaces(_SLOT_ONE)
    assert not can_enter(done, _SLOT_ONE)
    assert can_enter(running, _SLOT_TWO)


def _as_slot(script: str, **identity: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["sh", "-c", script], cwd="/", capture_output=True, text=True, check=False, **identity)


def test_a_reaped_slot_leaves_nothing_in_shared_directories() -> None:
    _require_linux_root()
    name = f"robomp-e2e-{os.getpid()}"
    roots = [root for root in ("/tmp", "/var/tmp", "/dev/shm", "/run/lock", "/dev/mqueue") if Path(root).is_dir()]
    left = [Path(root) / name for root in roots]
    for path in left:
        assert _as_slot(f"touch {path}", **_slot_subprocess_kwargs(_SLOT_ONE)).returncode == 0, path
    with subprocess.Popen(["sleep", "60"], **_slot_subprocess_kwargs(_SLOT_ONE)) as straggler:
        _reap_slot(_SLOT_ONE)
        assert straggler.wait(timeout=5) == -signal.SIGKILL
    assert [path for path in left if path.exists()] == []


def test_contributor_pull_requests_cannot_reach_shared_caches(slot_tmp_path: Path, upstream_repo: Path) -> None:
    """Trusted runs execute the toolchains and build output in there."""
    _require_linux_root()
    shared, per_slot = slot_tmp_path / "cargo", slot_tmp_path / "target"
    specs = (
        SharedCacheSpec(name="cargo", path=str(shared), env="CARGO_HOME"),
        SharedCacheSpec(name="target", path=str(per_slot), env="CARGO_TARGET_DIR", per_slot=True),
    )
    config = WorkspaceConfig(shared_caches=specs)
    cache_gid = _resolve_cache_gid()
    for path in (shared, per_slot):
        path.mkdir()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(provision.grp, "getgrnam", lambda _name: SimpleNamespace(gr_gid=cache_gid))
        provision._share_with_slots(shared, "omp-cache")
        provision._provision_slot_dirs(specs[1], [_SLOT_ONE], "omp-cache")
    workspaces = slot_tmp_path / "workspaces"
    workspace = _ensure_workspace(workspaces, upstream_repo, number=701, slot_uid=_SLOT_ONE)

    def write(text: str, *targets: str) -> int:
        """Write to `targets` with the env and groups of a run on `workspace`."""
        bindings = _bindings(
            db=cast(Database, None),
            tool_loop=cast(asyncio.AbstractEventLoop, None),
            workspace=workspace,
            upstream=upstream_repo,
            slot_uid=_SLOT_ONE,
        )
        bindings = replace(bindings, repo_profile=_PROFILE.model_copy(update={"workspace": config}))
        script = " && ".join(f'echo {text} > "{target}/tool"' for target in targets)
        return host_tools._run_repo_command(bindings, ["sh", "-c", script]).returncode

    assert write("trusted", "$CARGO_HOME", "$CARGO_TARGET_DIR") == 0
    workspace.branch = "review/pr-701"
    assert write("private", "$CARGO_HOME", "$CARGO_TARGET_DIR") == 0
    # The same uid owns both files.
    for target in (shared, per_slot / f"slot-{_SLOT_ONE}"):
        assert write("evil", str(target)) != 0
        assert (target / "tool").read_text(encoding="utf-8") == "trusted\n"


def test_contributor_pull_requests_read_a_shared_cache_only_as_it_is(slot_tmp_path: Path, upstream_repo: Path) -> None:
    """`pr_check` decides per checkout; write access never follows from it."""
    _require_linux_root()
    shared = slot_tmp_path / "cargo"
    cache = SharedCacheSpec(
        name="cargo", path=str(shared), env="CARGO_HOME", pr_check='test "$(cat "$CARGO_HOME/tool")" = "$(cat wanted)"'
    )
    (shared / "bin").mkdir(parents=True)
    (shared / "tool").write_text("v1\n", encoding="utf-8")
    cache_gid = _resolve_cache_gid()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(provision.grp, "getgrnam", lambda _name: SimpleNamespace(gr_gid=cache_gid))
        provision._share_with_slots(shared, "omp-cache", readable=True)
    workspace = _ensure_workspace(slot_tmp_path / "workspaces", upstream_repo, number=702, slot_uid=_SLOT_ONE)
    workspace.branch = "review/pr-702"
    bindings = replace(
        _bindings(
            db=cast(Database, None),
            tool_loop=cast(asyncio.AbstractEventLoop, None),
            workspace=workspace,
            upstream=upstream_repo,
            slot_uid=_SLOT_ONE,
        ),
        repo_profile=_PROFILE.model_copy(update={"workspace": WorkspaceConfig(shared_caches=(cache,))}),
    )

    def run(script: str) -> str:
        return host_tools._run_repo_command(bindings, ["sh", "-c", script]).stdout.strip()

    def open_for(wanted: str) -> str:
        _write_as_slot(bindings, "wanted", wanted)
        host_tools.bootstrap_workspace(bindings)
        return run('echo "$CARGO_HOME"')

    assert open_for("v1\n") == str(shared)
    assert run('cat "$CARGO_HOME/tool"') == "v1"
    for change in ('echo evil > "$CARGO_HOME/tool"', 'touch "$CARGO_HOME/bin/new"', 'rm -f "$CARGO_HOME/tool"'):
        assert run(f"({change}) 2>/dev/null || echo refused") == "refused"
    # The next push asks for something the shared directory lacks.
    private = open_for("v2\n")
    assert Path(private).is_relative_to(workspace.root)
    assert run('touch "$CARGO_HOME/own" && echo written') == "written"


def test_an_oversized_slot_cache_is_emptied_for_its_slot(slot_tmp_path: Path) -> None:
    _require_linux_root()
    target = slot_tmp_path / "target"
    capped = SharedCacheSpec(name="target", path=str(target), env="CARGO_TARGET_DIR", per_slot=True, max_gb=0.001)
    uncapped = SharedCacheSpec(name="kache", path=str(slot_tmp_path / "kache"), env="KACHE_CACHE_DIR", per_slot=True)
    output: dict[tuple[str, int], Path] = {}
    for cache in (capped, uncapped):
        for uid, size in ((_SLOT_ONE, 2 << 20), (_SLOT_TWO, 1 << 10)):
            provision._provision_slot_dir(cache, uid)
            output[cache.name, uid] = Path(cache.slot_path(uid)) / "out"
            output[cache.name, uid].write_bytes(b"x" * size)

    for uid in (_SLOT_ONE, _SLOT_TWO):
        provision.trim_slot_caches((capped, uncapped), uid)

    assert [key for key, path in output.items() if not path.exists()] == [("target", _SLOT_ONE)]
    emptied = Path(capped.slot_path(_SLOT_ONE)).stat()
    assert (emptied.st_uid, emptied.st_mode & 0o777) == (_SLOT_ONE, 0o700)


def test_slot_cannot_reach_the_pool_user(slot_tmp_path: Path, upstream_repo: Path) -> None:
    """The pool's git carries the forge token in its environment."""
    _require_linux_root()
    workspaces = slot_tmp_path / "workspaces"
    first = _ensure_workspace(workspaces, upstream_repo, number=401, slot_uid=_SLOT_ONE)
    as_pool = pool_identity(pool_path(workspaces, first.repo_full_name))
    assert as_pool["user"] not in (0, _SLOT_ONE, _SLOT_TWO)
    with subprocess.Popen(["sleep", "30"], env={"TOKEN": "x", "PATH": os.environ["PATH"]}, **as_pool) as proc:
        try:
            for probe in (f"kill -0 {proc.pid}", f"cat /proc/{proc.pid}/environ"):
                denied = subprocess.run(
                    ["sh", "-c", probe],
                    user=_SLOT_ONE,
                    group=_SLOT_ONE,
                    extra_groups=[_SHARED_OMP_GID],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert denied.returncode != 0, probe
                assert denied.stdout == ""
        finally:
            proc.kill()


def _prepare_shared_artifact_cache(slot_tmp_path: Path) -> ArtifactCache:
    """Provision a root-only shared cache."""
    cache_root = slot_tmp_path / "cache" / "artifact-cache"
    cache_root.mkdir(parents=True)
    os.chown(cache_root, 0, 0)
    cache_root.chmod(0o700)
    return ArtifactCache(cache_root)


def _stage_built_natives(bindings: host_tools.ToolBindings, *, body: str = "ELFx") -> None:
    """Mirror what a napi build would leave in `packages/natives/native/`.

    Writes the four cached files AS THE SLOT so ownership matches a real
    post-build workspace; capture pulls these into the cache.
    """
    _write_as_slot(bindings, "packages/natives/native/pi_natives.linux-arm64.node", body)
    _write_as_slot(bindings, "packages/natives/native/index.d.ts", "export const X: number;\n")
    _write_as_slot(bindings, "packages/natives/native/index.js", "export const X = 1;\n")
    _write_as_slot(
        bindings,
        "packages/natives/native/embedded-addon.js",
        "export const embeddedAddon = null;\n",
    )


def test_artifact_cache_shares_artifacts_across_slot_workspaces(
    slot_tmp_path: Path,
    upstream_repo: Path,
    db: Database,
    tool_loop: asyncio.AbstractEventLoop,
) -> None:
    """Slots reuse cached artifacts without gaining access to the cache itself."""
    _require_linux_root_toolchain()
    workspaces = slot_tmp_path / "workspaces"
    artifact_cache = _prepare_shared_artifact_cache(slot_tmp_path)
    manager = SandboxManager(
        workspaces,
        transport=LocalGitTransport(token=None),
        artifact_cache=artifact_cache,
        profile_resolver=_profile_for,
    )

    # --- Workspace 1: stage built artifacts and capture them as the orchestrator. ---
    ws1 = manager.ensure_workspace(
        repo=_REPO,
        number=301,
        title="natives cache producer",
        clone_url=str(upstream_repo),
        default_branch="main",
        author_name=_AUTHOR_NAME,
        author_email=_AUTHOR_EMAIL,
        slot_uid=_SLOT_ONE,
    )
    bindings1 = _bindings(db=db, tool_loop=tool_loop, workspace=ws1, upstream=upstream_repo, slot_uid=_SLOT_ONE)
    _stage_built_natives(bindings1, body="ELFx-original")

    key = artifact_compute_key(ws1.repo_dir, _NATIVES_SPEC, target="linux-arm64")
    native_dir1 = ws1.repo_dir / "packages" / "natives" / "native"
    stored = artifact_cache.capture(
        _NATIVES_SPEC, _REPO, key, native_dir1, source_workspace=ws1.workspace_key, expected_uid=_SLOT_ONE
    )
    assert stored is not None
    cached_node = stored / "pi_natives.linux-arm64.node"
    cached_companion = stored / "index.d.ts"
    assert cached_node.stat().st_uid == 0
    assert cached_companion.stat().st_uid == 0

    # --- Workspace 2: a different slot UID gets auto-populated on ensure. ---
    ws2 = manager.ensure_workspace(
        repo=_REPO,
        number=302,
        title="natives cache consumer",
        clone_url=str(upstream_repo),
        default_branch="main",
        author_name=_AUTHOR_NAME,
        author_email=_AUTHOR_EMAIL,
        slot_uid=_SLOT_TWO,
    )
    bindings2 = _bindings(db=db, tool_loop=tool_loop, workspace=ws2, upstream=upstream_repo, slot_uid=_SLOT_TWO)
    native_dir2 = ws2.repo_dir / "packages" / "natives" / "native"
    ws2_node = native_dir2 / "pi_natives.linux-arm64.node"
    ws2_companion = native_dir2 / "index.d.ts"
    assert ws2_node.exists(), "auto-populate must copy the .node into ws2"
    assert ws2_companion.exists(), "auto-populate must copy companions into ws2"

    # Each populated artifact has an independent inode.
    assert ws2_node.stat().st_ino != cached_node.stat().st_ino
    # The companion is COPIED: independent inode.
    assert ws2_companion.stat().st_ino != cached_companion.stat().st_ino

    # Slot 2 can read the workspace copies but not the root-only cache.
    _run_ok(bindings2, ["test", "!", "-r", str(cached_node)])
    _run_ok(bindings2, ["test", "-r", "packages/natives/native/pi_natives.linux-arm64.node"])
    _run_ok(bindings2, ["test", "-r", "packages/natives/native/index.d.ts"])

    # --- Rebuild simulation: napi's installBinary does temp + rename. ---
    # Mirrors `fs.copyFile(src, tempPath); fs.rename(tempPath, dest)`.
    _run_ok(
        bindings2,
        [
            "python3",
            "-c",
            (
                "import os, sys; "
                "dest = sys.argv[1]; "
                "tmp = dest + '.tmp.rebuild'; "
                "open(tmp, 'wb').write(b'REBUILT'); "
                "os.rename(tmp, dest)"
            ),
            "packages/natives/native/pi_natives.linux-arm64.node",
        ],
    )
    # Workspace sees the rebuilt bytes; cache is untouched (new inode in ws).
    assert ws2_node.read_bytes() == b"REBUILT"
    assert cached_node.read_bytes() == b"ELFx-original"
    assert ws2_node.stat().st_ino != cached_node.stat().st_ino

    # --- Companion-rewrite simulation: gen-enums.ts open-truncate-writes. ---
    # Mirrors `await Bun.write(jsPath, js)` / Python `Path.write_text`.
    _write_as_slot(
        bindings2,
        "packages/natives/native/index.d.ts",
        "// regenerated by gen-enums\n",
    )
    assert ws2_companion.read_text() == "// regenerated by gen-enums\n"
    # Cache copy stays at its original content — copies absorbed the rewrite.
    assert cached_companion.read_text() == "export const X: number;\n"

    # --- Recapture from ws2 (different key now — but same key here since
    #     tree didn't change) is idempotent under the flock. ---
    again = artifact_cache.capture(
        _NATIVES_SPEC, _REPO, key, native_dir2, source_workspace=ws2.workspace_key, expected_uid=_SLOT_TWO
    )
    assert again is not None and again == stored, "second capture must reuse the same entry"
