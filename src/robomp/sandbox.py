"""Per-issue workspace lifecycle: clone pool + git worktrees.

The remote-facing git operations (clone, fetch, push) go through a pluggable
`GitTransport` so a deploy can keep the PAT entirely in a separate `gh-proxy`
container. The default `LocalGitTransport` runs git in-process with ephemeral
PAT injection via `--config-env` (see `robomp.git_ops`); the `ProxyGitTransport`
in `robomp.proxy_client` forwards the same set of operations over HMAC RPC.

Per-issue worktree add/remove stays local — those operations only touch the
shared on-disk pool clone, no remote authentication required.

Permission model
----------------
There are four ownership zones on disk; do not let them blur:

1. **Workspace tree** (`/data/workspaces/<key>/`, including `repo/`,
   `.omp-session/`, `context/`, `artifacts/`, `.omp-tmp/`, `.omp-xdg`):
   single-owner. Owned by the active slot UID/GID (`omp-N`) when slot
   isolation is enabled, otherwise by the orchestrator's own UID/GID. Modes
   stay `u=rwX,g=rwX,o=` (effectively `0770` dirs / `0660` files). The
   orchestrator (root) reads/writes via uid-0 bypass when it must, and drops
   to the slot for any subprocess that touches paths the agent will revisit.
   `ensure_workspace` + `_chown_workspace` are the single point of truth for
   this zone — no other helper sets ownership inside `ws_root`.
2. **Clone pool** (`/data/workspaces/_pool/<owner>__<repo>/`): genuinely
   multi-slot, so root never runs git in it. Its git runs as an unprivileged
   user whose uid is the slot group's gid (default `omp`, 2000). Everything
   git obeys (`config`, `commondir`, hooks) is root's and read-only for slots
   and that user; slots write only refs, logs, objects and worktree metadata.
   `_seal_pool` and `_share_git_metadata_with_slots` keep it that way.
3. **Shared tool caches** (`[[workspace.shared_caches]]` in `robomp.toml`):
   multi-slot. Owned by `root:<slot_group>` with setgid `02770`; provisioned
   by the deploy (e.g. `entrypoint.sh`). With `per_slot = true` each slot UID
   gets a private `slot-<uid>` subdirectory instead.
4. **Agent HOME template** (`/srv/agent-home`): read-only, `root:root`
   `0755/0644`.

Tool caches that chmod/utime their own root cannot be shared across slots;
declare those as `[[workspace.private_caches]]` so they live under the
workspace-private XDG cache (zone 1), or as `per_slot` shared caches when they
are too expensive to rebuild for every issue (Cargo's target directory).
"""

from __future__ import annotations

import errno
import grp
import hashlib
import logging
import os
import platform
import re
import secrets
import shutil
import signal
import stat
import subprocess
import threading
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from robomp.artifact_cache import ArtifactCache
from robomp.artifact_cache import compute_key as artifact_compute_key
from robomp.git_ops import (
    GitCommandError,
    PushResult,
    git_env,
    pool_identity,
    pool_run_kwargs,
    redact_credentials,
)
from robomp.git_ops import (
    clone as git_clone,
)
from robomp.git_ops import (
    fetch_pr_head as git_fetch_pr_head,
)
from robomp.git_ops import (
    fetch_prune as git_fetch_prune,
)
from robomp.git_ops import (
    fetch_ref as git_fetch_ref,
)
from robomp.git_ops import (
    push as git_push,
)
from robomp.git_ops import (
    push_release as git_push_release,
)
from robomp.provision import toolchain_path_entries
from robomp.repo_config import RepoProfile, ToolchainConfig, WorkspaceConfig

log = logging.getLogger(__name__)


@dataclass(slots=True)
class Workspace:
    """Resolved per-issue scratch space."""

    root: Path
    repo_dir: Path
    session_dir: Path
    context_dir: Path
    artifacts_dir: Path
    branch: str
    repo_full_name: str
    issue_number: int | str
    profile: RepoProfile | None = None

    @property
    def repro_dir(self) -> Path:
        return self.context_dir / "repro"

    @property
    def workspace_key(self) -> str:
        return workspace_key(self.repo_full_name, self.issue_number)

    @property
    def pool_dir(self) -> Path:
        """The shared clone this worktree belongs to."""
        return pool_path(self.root.parent, self.repo_full_name)


def _slug(text: str, *, length: int = 40) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not cleaned:
        cleaned = "issue"
    return cleaned[:length]


def _short_hex(seed: str | None = None) -> str:
    if seed:
        return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:8]
    return secrets.token_hex(4)


def workspace_key(repo: str, number: int | str) -> str:
    return f"{repo.replace('/', '__')}__{number}"


def pool_path(workspace_root: Path, repo: str) -> Path:
    """Where `repo`'s shared clone lives; the only place root runs git."""
    return workspace_root / "_pool" / repo.replace("/", "__")


def _safe_directory_env(repo_dir: Path) -> dict[str, str]:
    """Return a Git config env overlay whitelisting ``repo_dir`` as safe."""
    return {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_VALUE_0": str(repo_dir),
    }


def make_branch(*, issue_number: int, title: str, seed: str | None = None, prefix: str = "farm") -> str:
    return f"{prefix}/{_short_hex(seed or f'{issue_number}-{title}')}/{_slug(title or f'issue-{issue_number}')}"


_BRANCH_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def validate_branch_slug(slug: object) -> str:
    """Return ``slug`` if it is a valid kebab-case branch slug, else raise.

    Rules: 1-50 chars, only ``[a-z0-9-]``, no leading/trailing hyphen, no
    double hyphen. Raises ``ValueError`` otherwise.
    """
    if not isinstance(slug, str) or not _BRANCH_SLUG_RE.fullmatch(slug) or len(slug) > 50:
        raise ValueError(
            f"invalid branch slug {slug!r}: expected kebab-case [a-z0-9-], 1-50 chars, no leading/trailing/double hyphen"
        )
    return slug


def rename_workspace_branch(
    workspace: Workspace,
    new_slug: str,
    *,
    pr_number: int | None = None,
    slot_uid: int | None = None,
    branch_prefix: str = "farm",
) -> str:
    """Rename the workspace's local branch to ``<branch_prefix>/<hex>/<new_slug>``.

    The 8-hex disambiguator stays untouched; only the trailing slug after
    the second `/` changes. Moves the ref in the pool and the worktree's
    ``HEAD`` as its slot, instead of ``git branch -m``, which also rewrites
    the shared config that only root may change. Mutates ``workspace.branch``
    in place.

    Idempotent when the computed branch already matches ``workspace.branch``.
    Raises ``ValueError`` for syntactically invalid slugs or for a
    workspace whose branch isn't on the ``<branch_prefix>/<hex>/<slug>`` shape.
    Raises ``GitCommandError`` if the underlying ``git`` invocation fails
    (e.g. the target branch name is already taken).

    When ``pr_number`` is provided (non-None), the rename is a no-op: an
    open PR on origin still tracks ``workspace.branch``, and renaming it
    locally would orphan the PR by leaving its head on a branch that no
    longer receives pushes. The slug is still validated so callers see
    the same input errors as the rename path.
    """
    validate_branch_slug(new_slug)
    parts = workspace.branch.split("/", 2)
    if len(parts) != 3 or parts[0] != branch_prefix or not parts[1]:
        raise ValueError(f"refusing to rename non-{branch_prefix} branch {workspace.branch!r}")
    new_branch = f"{branch_prefix}/{parts[1]}/{new_slug}"
    if new_branch == workspace.branch:
        return new_branch
    if pr_number is not None:
        log.warning(
            "rename_workspace_branch skipped: PR #%d already tracks %r; refusing to rename to %r",
            pr_number,
            workspace.branch,
            new_branch,
        )
        return workspace.branch
    old_ref, new_ref = f"refs/heads/{workspace.branch}", f"refs/heads/{new_branch}"
    # An empty old value makes git refuse a name that is already taken.
    _run(["git", "update-ref", new_ref, old_ref, ""], cwd=workspace.pool_dir)
    as_slot: dict[str, Any] = {"env": git_env(workspace.repo_dir), **_slot_subprocess_kwargs(slot_uid)}
    head = _safe_run(["git", "symbolic-ref", "--quiet", "HEAD"], cwd=workspace.repo_dir, **as_slot)
    if head.stdout.strip() == old_ref:
        move = ["git", "symbolic-ref", "HEAD", new_ref]
        moved = _safe_run(move, cwd=workspace.repo_dir, **as_slot)
        if moved.returncode != 0:
            raise GitCommandError(move, moved.returncode, moved.stdout, moved.stderr)
    _run(["git", "update-ref", "-d", old_ref], cwd=workspace.pool_dir)
    _share_git_metadata_with_slots(workspace.repo_dir, slot_uid)
    workspace.branch = new_branch
    return new_branch


# ---------- GitTransport (transport abstraction over clone/fetch/push) ----------


class GitTransport(Protocol):
    """Pluggable remote-facing git operations.

    Two implementations ship in-tree:
    - `LocalGitTransport`: in-process git with PAT injected per invocation.
    - `robomp.proxy_client.ProxyGitTransport`: forwards over HMAC RPC.
    """

    def clone_pool(self, *, repo: str, clone_url: str, default_branch: str, target: Path) -> None:
        """Fresh clone into `target`. `target` must not exist (or be empty)."""
        ...

    def fetch_pool(self, *, repo: str, pool_dir: Path) -> None:
        """`git fetch --prune origin` against the shared pool clone."""
        ...

    def fetch_base_ref(self, *, repo: str, pool_dir: Path, ref: str) -> None:
        """Best-effort `git fetch origin <ref>` to ensure the base branch is local."""
        ...

    def fetch_pr_head(
        self,
        *,
        repo: str,
        pool_dir: Path,
        pr_number: int,
        head_ref: str | None = None,
        head_sha: str | None = None,
        same_repo: bool = False,
    ) -> None:
        """Fetch `refs/pull/<n>/head` into FETCH_HEAD for detached PR review checkouts."""
        ...

    def push_branch(
        self,
        *,
        repo: str,
        workspace_key: str,
        repo_dir: Path,
        branch: str,
        expected_head: str,
        slot_uid: int | None = None,
    ) -> PushResult:
        """Push `branch` to origin. MUST refuse if HEAD has drifted from `expected_head`."""
        ...

    def push_release(
        self,
        *,
        repo: str,
        workspace_key: str,
        repo_dir: Path,
        branch: str,
        tag: str,
        expected_head: str,
        slot_uid: int | None = None,
    ) -> PushResult:
        """Atomically push a release branch and move its tag."""
        ...


class LocalGitTransport:
    """Default GitTransport: run git in-process with ephemeral PAT injection.

    `token` MAY be `None` for tests against a local bare repo (no auth) or in
    deploys where the orchestrator does not hold a PAT (but then the proxy
    transport should be used instead).
    """

    __slots__ = ("_token",)

    def __init__(self, token: str | None) -> None:
        self._token = token

    def clone_pool(self, *, repo: str, clone_url: str, default_branch: str, target: Path) -> None:
        del repo  # unused; URL identifies the remote
        git_clone(target, clone_url=clone_url, default_branch=default_branch, token=self._token)

    def fetch_pool(self, *, repo: str, pool_dir: Path) -> None:
        del repo
        git_fetch_prune(pool_dir, token=self._token)

    def fetch_base_ref(self, *, repo: str, pool_dir: Path, ref: str) -> None:
        del repo
        git_fetch_ref(pool_dir, ref, token=self._token)

    def fetch_pr_head(
        self,
        *,
        repo: str,
        pool_dir: Path,
        pr_number: int,
        head_ref: str | None = None,
        head_sha: str | None = None,
        same_repo: bool = False,
    ) -> None:
        del repo
        git_fetch_pr_head(
            pool_dir, pr_number, token=self._token, head_ref=head_ref, head_sha=head_sha, same_repo=same_repo
        )

    def push_branch(
        self,
        *,
        repo: str,
        workspace_key: str,
        repo_dir: Path,
        branch: str,
        expected_head: str,
        slot_uid: int | None = None,
    ) -> PushResult:
        del workspace_key
        return git_push(
            repo_dir,
            pool_dir=pool_path(repo_dir.parent.parent, repo),
            branch=branch,
            expected_head=expected_head,
            token=self._token,
            slot_uid=slot_uid,
        )

    def push_release(
        self,
        *,
        repo: str,
        workspace_key: str,
        repo_dir: Path,
        branch: str,
        tag: str,
        expected_head: str,
        slot_uid: int | None = None,
    ) -> PushResult:
        del workspace_key
        return git_push_release(
            repo_dir,
            pool_dir=pool_path(repo_dir.parent.parent, repo),
            branch=branch,
            tag=tag,
            expected_head=expected_head,
            token=self._token,
            slot_uid=slot_uid,
        )


# ---------- low-level helpers retained for callers expecting old shape ----------


_DEFAULT_SANDBOX_SUBPROCESS_TIMEOUT = 120.0


def _safe_run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: float | None = _DEFAULT_SANDBOX_SUBPROCESS_TIMEOUT,
    env: Mapping[str, str] | None = None,
    **kwargs: Any,
) -> subprocess.CompletedProcess[str]:
    """Run git without raising; caller decides on returncode. Credentials are redacted from any captured output.

    Without `env`, `cwd` is a clone pool and git runs as that pool's user.
    """
    if env is not None:
        kwargs["env"] = env
    elif cwd is not None:
        kwargs = pool_run_kwargs(cwd) | kwargs
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            **kwargs,
        )
    except subprocess.TimeoutExpired as exc:
        out = redact_credentials(exc.stdout or "") if isinstance(exc.stdout, str) else ""
        err = redact_credentials(exc.stderr or "") if isinstance(exc.stderr, str) else ""
        return subprocess.CompletedProcess(cmd, 124, out, f"{err}\ntimed out after {timeout:.0f}s")
    if proc.stdout:
        proc.stdout = redact_credentials(proc.stdout)
    if proc.stderr:
        proc.stderr = redact_credentials(proc.stderr)
    return proc


def _run(
    cmd: list[str],
    *,
    cwd: Path,
    timeout: float | None = _DEFAULT_SANDBOX_SUBPROCESS_TIMEOUT,
) -> subprocess.CompletedProcess[str]:
    """Run git in the pool `cwd` as its user, raising `GitCommandError` on failure or timeout."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            **pool_run_kwargs(cwd),
        )
    except subprocess.TimeoutExpired as exc:
        raise GitCommandError(cmd, 124, "", f"git timed out after {timeout:.0f}s") from exc
    if proc.returncode != 0:
        raise GitCommandError(cmd, proc.returncode, proc.stdout, proc.stderr)
    return proc


_WORKTREE_LOCK_REASON = "robomp workspace"


def _worktree_gitdir(repo_dir: Path, pool: Path) -> Path | None:
    """The metadata directory of a worktree in `pool`, or None when it is missing, elsewhere or another worktree's.

    Git reuses freed names (`repo`, `repo1`, …), so a checkout whose metadata
    was pruned can end up pointing at a newer worktree's. The slot owns the
    `.git` file, which can therefore name any directory.
    """
    try:
        marker = (repo_dir / ".git").read_text(encoding="utf-8", errors="replace").strip()
        gitdir = Path(marker.removeprefix("gitdir: ")).resolve()
        if gitdir.parent != (_common_dir(pool) / "worktrees").resolve():
            return None
        owner = (gitdir / "gitdir").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    return gitdir if os.path.realpath(owner) == os.path.realpath(repo_dir / ".git") else None


def _lock_worktree(gitdir: Path) -> None:
    """Lock a worktree like `git worktree lock`. Slots can write in `gitdir`, so no symlink is followed."""
    dir_fd = os.open(gitdir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open("locked", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o660, dir_fd=dir_fd)
    except FileExistsError:
        return
    finally:
        os.close(dir_fd)
    with os.fdopen(fd, "w", encoding="utf-8") as lock:
        lock.write(_WORKTREE_LOCK_REASON)


def _common_dir(pool: Path) -> Path:
    return pool / ".git" if (pool / ".git").exists() else pool


def _forget_worktree(pool: Path, repo_dir: Path) -> None:
    """Drop the pool's registrations for `repo_dir`, locked ones included.

    `git worktree prune` skips locked entries, and an interrupted `add` leaves
    its entry locked.
    """
    target = os.path.realpath(repo_dir / ".git")
    for owner in _common_dir(pool).glob("worktrees/*/gitdir"):
        if os.path.realpath(owner.read_text(encoding="utf-8").strip()) == target:
            shutil.rmtree(owner.parent)


def _worktree_add(add_cmd: list[str], *, pool: Path, repo_dir: Path) -> None:
    """Run `git worktree add` for a missing checkout, cleaning partial state before and on failure.

    The worktree is locked: slots cannot read each other's workspaces, so an
    agent's `git worktree prune` would take every other one for deleted.
    """
    _forget_worktree(pool, repo_dir)
    if identity := pool_identity(pool):
        # The pool's user writes the checkout; `_chown_workspace` hands it to the slot afterwards.
        os.chown(repo_dir.parent, identity["user"], identity["group"])
        repo_dir.parent.chmod(0o700)
    split = add_cmd.index("add") + 1
    try:
        _run([*add_cmd[:split], "--lock", "--reason", _WORKTREE_LOCK_REASON, *add_cmd[split:]], cwd=pool)
    except GitCommandError:
        shutil.rmtree(repo_dir, ignore_errors=True)
        _forget_worktree(pool, repo_dir)
        raise


_FALLBACK_SLOT_GID = 2000


def _resolve_slot_gid(slot_group: str = "omp") -> int:
    """GID of the shared slot group; falls back to 2000 when the group is absent."""
    try:
        return grp.getgrnam(slot_group).gr_gid
    except KeyError:
        return _FALLBACK_SLOT_GID


def _slot_permissions_active(slot_uid: int | None) -> bool:
    return slot_uid is not None and platform.system() == "Linux" and os.geteuid() == 0


def _slot_pids(slot_uid: int, proc_root: Path = Path("/proc")) -> tuple[int, ...]:
    """Return non-zombie process ids owned by the slot UID.

    Debian's slim image does not include procps/pkill. Reading `/proc` keeps
    slot cleanup self-contained and avoids adding a runtime package only for
    this one operation.
    """
    try:
        entries = tuple(proc_root.iterdir())
    except OSError as exc:
        log.warning("failed to scan %s for slot user %s: %s", proc_root, slot_uid, exc)
        return ()

    pids: list[int] = []
    for entry in entries:
        if not entry.name.isdecimal():
            continue
        try:
            status = (entry / "status").read_text(encoding="utf-8")
        except OSError:
            # The process may have exited between `iterdir` and `read_text`.
            continue

        state = ""
        uids: tuple[int, ...] = ()
        for line in status.splitlines():
            if line.startswith("State:"):
                parts = line.split(maxsplit=1)
                state = parts[1] if len(parts) == 2 else ""
            elif line.startswith("Uid:"):
                try:
                    uids = tuple(int(part) for part in line.split()[1:5])
                except ValueError:
                    uids = ()

        if state.startswith("Z"):
            continue
        if slot_uid in uids:
            pids.append(int(entry.name))
    return tuple(pids)


def _reap_slot(slot_uid: int | None) -> None:
    """Kill a slot UID's leftover processes, then delete its files in `/tmp`.

    Slot UIDs are reused. A previous task's straggler process must not survive
    long enough to observe or interfere with the next task assigned to that UID,
    and its `/tmp` files must not outlive the task (see `_sweep_slot_tmp`).
    Processes die first so none can recreate files behind the sweep.
    """
    if not _slot_permissions_active(slot_uid):
        return
    assert slot_uid is not None
    for pid in _slot_pids(slot_uid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            continue
        except OSError as exc:
            log.warning("failed to kill slot user %s process %s: %s", slot_uid, pid, exc)
    _sweep_slot_tmp(slot_uid)


def _sweep_slot_tmp(slot_uid: int, tmp_root: Path = Path("/tmp")) -> None:
    """Delete every entry `slot_uid` owns under the container-wide `/tmp`.

    `TMPDIR` points slots at their workspace's `.omp-tmp`, but agents still
    write literal `/tmp/<name>` paths. Left behind, such a file is readable by
    every slot (umask 002) yet not overwritable (sticky `/tmp`), so a later
    slot reusing the name silently reads the old content: a stale comment
    draft was posted to the wrong issue exactly that way.

    Walks with directory fds and never follows symlinks, so a running slot
    cannot redirect this root-run sweep. Slot-owned directories are removed
    only once empty, leaving other slots' files inside them untouched.
    """
    for _, dirnames, filenames, dirfd in os.fwalk(tmp_root, topdown=False, follow_symlinks=False):
        for name in (*filenames, *dirnames):
            try:
                st = os.stat(name, dir_fd=dirfd, follow_symlinks=False)
                if st.st_uid != slot_uid:
                    continue
                if stat.S_ISDIR(st.st_mode):
                    os.rmdir(name, dir_fd=dirfd)
                else:
                    os.unlink(name, dir_fd=dirfd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                if exc.errno != errno.ENOTEMPTY:
                    log.warning("failed to sweep slot user %s tmp entry %s: %s", slot_uid, name, exc)


def _prepare_slot_tmpdir(workspace: Workspace, slot_uid: int | None) -> Path:
    """Return the per-workspace tmpdir path, idempotently provisioning it.

    Ownership/mode is set by ``_chown_workspace`` as part of the workspace's
    single-ownership invariant; this helper only:

    - replaces any non-directory at ``.omp-tmp`` (symlink-protection: a user
      who plants a symlink there could redirect later writes outside the
      workspace regardless of who owns the destination), and
    - ``mkdir(mode=0o700, exist_ok=True)`` as a safety net for callers that
      run before ``ensure_workspace`` (e.g. unit tests with ``slot_uid=None``).
    """
    del slot_uid  # ownership is _chown_workspace's job; kept for call-site parity
    tmpdir = workspace.root / ".omp-tmp"
    try:
        st = tmpdir.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISDIR(st.st_mode):
            tmpdir.unlink()
    tmpdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    return tmpdir


def _slot_subprocess_kwargs(slot_uid: int | None, *, slot_group: str = "omp") -> dict[str, Any]:
    """Return subprocess identity kwargs for commands that should run as a slot.

    `preexec_fn` is intentionally avoided: the worker runs tasks in threads,
    and `subprocess` warns that `preexec_fn` is unsafe in multithreaded
    parents. Python's native `user` / `group` / `extra_groups` parameters do
    the setuid/setgid work in the child safely.
    """
    if not _slot_permissions_active(slot_uid):
        return {}
    assert slot_uid is not None
    return {
        "user": slot_uid,
        "group": slot_uid,
        "extra_groups": [_resolve_slot_gid(slot_group)],
        "umask": 0o002,
    }


def _prepare_slot_runtime_env(
    workspace: Workspace,
    slot_uid: int | None,
    *,
    workspace_config: WorkspaceConfig | None = None,
    toolchains: ToolchainConfig | None = None,
    toolchains_root: Path | None = None,
) -> dict[str, str]:
    """Compute the env overlay (TMPDIR + XDG_* + configured caches) for slot-side subprocesses.

    Pure env helper: ownership of the workspace tree (including these XDG
    paths and the private caches) is the single responsibility of
    ``ensure_workspace``/``_chown_workspace``. The mkdir calls here exist
    only as a safety net for callers that bypass ``ensure_workspace`` (unit
    tests) or for the case where a runtime dir was deleted mid-process.

    ``workspace_config`` layers the repo's declared caches on top: each
    private cache lives under the workspace-private XDG cache, each shared
    cache points at its host path (the slot's own subdirectory for a
    ``per_slot`` one), and ``workspace_config.env`` is applied last (it only
    overrides TMPDIR/XDG_* when it names them explicitly).

    ``toolchains`` + ``toolchains_root`` put the repo's provisioned tool
    bins and prepend shims ahead of the base ``PATH`` (the overlay's own
    ``PATH`` if ``workspace_config.env`` set one, else the process PATH) and
    the append shims after it.
    """
    tmpdir = _prepare_slot_tmpdir(workspace, slot_uid)
    xdg_root = workspace.root / ".omp-xdg"
    xdg_data = xdg_root / "data"
    xdg_state = xdg_root / "state"
    xdg_cache = xdg_root / "cache"

    for base in (xdg_data, xdg_state, xdg_cache):
        base.mkdir(parents=True, exist_ok=True)
        (base / "omp").mkdir(parents=True, exist_ok=True)

    env = {
        "TMPDIR": str(tmpdir),
        "TMP": str(tmpdir),
        "TEMP": str(tmpdir),
        "XDG_DATA_HOME": str(xdg_data),
        "XDG_STATE_HOME": str(xdg_state),
        "XDG_CACHE_HOME": str(xdg_cache),
    }
    if workspace_config is not None:
        for pc in workspace_config.private_caches:
            target = xdg_cache / pc.relpath
            target.mkdir(parents=True, exist_ok=True)
            env[pc.env] = str(target)
        active_uid = slot_uid if _slot_permissions_active(slot_uid) else None
        for sc in workspace_config.shared_caches:
            env[sc.env] = sc.slot_path(active_uid) if sc.per_slot and active_uid is not None else sc.path
        env.update(workspace_config.env)
    if toolchains is not None and toolchains_root is not None:
        prepend_dirs, append_dirs = toolchain_path_entries(toolchains, toolchains_root)
        if prepend_dirs or append_dirs:
            base_path = env.get("PATH") or os.environ.get("PATH", "")
            segments = [str(p) for p in prepend_dirs]
            segments.extend(part for part in base_path.split(os.pathsep) if part)
            segments.extend(str(p) for p in append_dirs)
            env["PATH"] = os.pathsep.join(segments)
    return env


def _provision_runtime_dirs(ws_root: Path, *, workspace_config: WorkspaceConfig | None = None) -> None:
    """Create the runtime dirs that ``_chown_workspace`` will hand to the slot.

    Runs immediately before ``_chown_workspace`` so the recursive chown sweep
    picks up ``.omp-tmp``, the per-workspace XDG tree and every configured
    private cache. Without this, ``_prepare_slot_runtime_env`` would create
    them later from the orchestrator process — leaving root-owned cache roots
    that tools cannot chmod/utime, the original source of the recurring
    permission failures.

    Symlink-safe on ``.omp-tmp`` (replaces a planted non-directory in place).
    """
    tmpdir = ws_root / ".omp-tmp"
    try:
        st = tmpdir.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISDIR(st.st_mode):
            tmpdir.unlink()
    tmpdir.mkdir(mode=0o700, parents=True, exist_ok=True)

    xdg_root = ws_root / ".omp-xdg"
    for sub in ("data", "state", "cache"):
        base = xdg_root / sub
        base.mkdir(parents=True, exist_ok=True)
        (base / "omp").mkdir(parents=True, exist_ok=True)
    if workspace_config is not None:
        for pc in workspace_config.private_caches:
            (xdg_root / "cache" / pc.relpath).mkdir(parents=True, exist_ok=True)


_SHARED_DIR_BITS = stat.S_IRWXG | stat.S_ISGID
_SEALED_DIR_BITS = stat.S_IRGRP | stat.S_IXGRP | stat.S_ISGID
_NO_WRITE = stat.S_IWGRP | stat.S_IWOTH


def _set_access(
    path: Path | str, *, gid: int, uid: int = -1, add: int = 0, drop: int = 0, dir_fd: int | None = None
) -> None:
    """chown and chmod one file or directory, never through a symlink.

    Slots can swap names in the directories root walks here, so the change
    goes to a descriptor opened with O_NOFOLLOW and not to the path.
    """
    try:
        st = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
        return
    mode = stat.S_IMODE(st.st_mode)
    if uid in (-1, st.st_uid) and gid == st.st_gid and (mode | add) & ~drop == mode:
        return
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ELOOP):
            return
        raise
    try:
        mode = stat.S_IMODE(os.fstat(fd).st_mode)
        os.fchown(fd, uid, gid)
        os.fchmod(fd, (mode | add) & ~drop)
    finally:
        os.close(fd)


def _set_tree_access(path: Path, *, gid: int, uid: int = -1, dirs: int, files: int, drop: int = 0) -> None:
    """`_set_access` for a whole tree, with separate bits to add for directories and files."""
    _set_access(path, uid=uid, gid=gid, add=dirs, drop=drop)
    for _, dirnames, filenames, dir_fd in os.fwalk(path):
        for name in dirnames:
            _set_access(name, uid=uid, gid=gid, add=dirs, drop=drop, dir_fd=dir_fd)
        for name in filenames:
            _set_access(name, uid=uid, gid=gid, add=files, drop=drop, dir_fd=dir_fd)


# What git obeys in a pool: root's, and always present, because the sticky bit
# on `.git` stops a slot from replacing an entry but not from adding one.
_SEALED_POOL_DIRS = ("hooks", "info", "modules")
# What slots write, with whether the files in it are rewritten in place.
_SHARED_POOL_DIRS = (("objects", False), ("refs", True), ("logs", True), ("worktrees", True))
# Lock files a slot's own `git branch -D` or `git stash pop` creates next to them.
_SLOT_POOL_FILES = frozenset({"packed-refs.lock", "packed-refs.new"})


def _claim_pool_dir(path: Path, owners: tuple[int, int]) -> None:
    """Create a pool directory; raises `PermissionError` when a slot got there first."""
    with suppress(FileExistsError):
        path.mkdir(mode=0o750)
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid not in owners:
        raise PermissionError(errno.EPERM, "clone pool entry was planted by a slot", str(path))


def _seal_pool(pool: Path) -> None:
    """Take everything git obeys in `pool` away from the slots, before any git runs there.

    `config` names programs to run and `commondir` redirects git to another
    config. `commondir` is normally absent from a main repository; a root-owned
    one that points at the pool itself keeps a slot from supplying it.
    Raises `PermissionError` when a slot wins a race for an entry.
    """
    identity = pool_identity(pool)
    git_dir = pool / ".git"
    if not identity or not git_dir.is_dir():
        return
    uid, gid = identity["user"], identity["group"]
    _set_access(pool, uid=0, gid=gid, add=_SEALED_DIR_BITS, drop=_NO_WRITE)
    _set_access(git_dir, uid=0, gid=gid, add=_SHARED_DIR_BITS | stat.S_ISVTX, drop=stat.S_IRWXO)

    with os.scandir(git_dir) as listing:
        entries = [(entry.name, entry.stat(follow_symlinks=False)) for entry in listing]
    for name, st in entries:
        if st.st_uid not in (0, uid) and name not in _SLOT_POOL_FILES:
            log.warning("removing pool entry planted by a slot", extra={"pool": str(pool), "entry": name})
            if stat.S_ISDIR(st.st_mode):
                shutil.rmtree(git_dir / name)
            else:
                (git_dir / name).unlink(missing_ok=True)
        elif stat.S_ISREG(st.st_mode):
            owner = 0 if name in ("config", "commondir") else uid
            _set_access(git_dir / name, uid=owner, gid=gid, add=stat.S_IRGRP, drop=_NO_WRITE)

    marker = git_dir / "commondir"
    if marker.is_symlink() or not marker.exists() or marker.read_bytes() != b".\n":
        marker.unlink(missing_ok=True)
        fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o640)
        with os.fdopen(fd, "wb") as out:
            out.write(b".\n")
        _set_access(marker, uid=0, gid=gid, add=stat.S_IRGRP, drop=_NO_WRITE)
    for name in _SEALED_POOL_DIRS:
        _claim_pool_dir(git_dir / name, (0, uid))
        _set_tree_access(git_dir / name, uid=0, gid=gid, dirs=_SEALED_DIR_BITS, files=stat.S_IRGRP, drop=_NO_WRITE)
    for name, _ in _SHARED_POOL_DIRS:
        _claim_pool_dir(git_dir / name, (0, uid))
        _set_access(git_dir / name, uid=uid, gid=gid, add=_SHARED_DIR_BITS)


def _resolve_worktree_git_dirs(repo_dir: Path) -> tuple[Path, Path] | None:
    marker = repo_dir / ".git"
    if marker.is_dir():
        return marker, marker
    try:
        text = marker.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    prefix = "gitdir:"
    if not text.startswith(prefix):
        return None
    git_dir = (repo_dir / text[len(prefix) :].strip()).resolve()
    try:
        raw_common_dir = (git_dir / "commondir").read_text(encoding="utf-8").strip()
    except OSError:
        return git_dir, git_dir
    return git_dir, (git_dir / raw_common_dir).resolve()


def _share_git_metadata_with_slots(repo_dir: Path, slot_uid: int | None, *, slot_group: str = "omp") -> None:
    """Keep shared Git metadata writable by whichever slot gets the retry.

    The worktree checkout itself is slot-private, but `.git` in a Git worktree
    points back into the shared clone pool. A retry may run as a different
    `omp-N` user, so the pool-side worktree gitdir, refs, reflogs, and object
    directories must stay writable through the shared slot group. Everything
    else in the pool is sealed first; see `_seal_pool`.
    """
    if not _slot_permissions_active(slot_uid):
        return
    dirs = _resolve_worktree_git_dirs(repo_dir)
    if dirs is None:
        return
    git_dir, common_dir = dirs
    pools = (repo_dir.parent.parent / "_pool").resolve()
    # The slot owns its worktree's `.git` file, so that file can name any
    # directory; root changes modes only inside the pools.
    if common_dir.parent.parent != pools or git_dir.parent != common_dir / "worktrees":
        log.warning(
            "worktree metadata is outside the clone pool; permissions left alone",
            extra={"repo_dir": str(repo_dir), "git_dir": str(git_dir), "common_dir": str(common_dir)},
        )
        return
    gid = _resolve_slot_gid(slot_group)
    _seal_pool(common_dir.parent)
    for rel, files_writable in _SHARED_POOL_DIRS:
        files = stat.S_IRGRP | (stat.S_IWGRP if files_writable else 0)
        _set_tree_access(common_dir / rel, gid=gid, dirs=_SHARED_DIR_BITS, files=files)


def _chown_workspace(ws_root: Path, slot_uid: int | None) -> None:
    """Hand the workspace tree to the identity that will run repo-local git.

    With slot isolation enabled, that identity is ``slot_uid:slot_uid``.
    Without slots, the agent and host-side repo commands run as the
    orchestrator user itself. Existing workspaces may still be owned by an
    old slot UID from a prior deploy; normalizing them back to the current
    euid/egid keeps Git's ownership check satisfied without persistent
    ``safe.directory`` config.

    Single-ownership invariant: every file under ``ws_root`` ends up owned by
    the active runner with mode ``u=rwX,g=rwX,o=`` (``0770`` dirs / ``0660``
    files).

    The orchestrator (root) keeps read/write access via uid-0 bypass; any
    subprocess that touches paths the agent will revisit MUST either run as
    the same owner or call this helper before invoking Git/tools that enforce
    owner-sensitive state.
    """
    if platform.system() != "Linux":
        return
    if os.geteuid() != 0:
        return
    uid = slot_uid if slot_uid is not None else os.geteuid()
    gid = slot_uid if slot_uid is not None else os.getegid()
    subprocess.run(
        ["chown", "-R", f"{uid}:{gid}", str(ws_root)],
        check=True,
        timeout=_DEFAULT_SANDBOX_SUBPROCESS_TIMEOUT,
    )
    subprocess.run(
        ["chmod", "-R", "u=rwX,g=rwX,o=", str(ws_root)],
        check=True,
        timeout=_DEFAULT_SANDBOX_SUBPROCESS_TIMEOUT,
    )


# ---------- workspace cache reclamation ----------


_TRASH_PREFIX = ".trash-"


def _find_reclaim_dirs(repo_dir: Path, dir_names: Iterable[str], *, max_depth: int = 4) -> list[Path]:
    """Locate directories named in ``dir_names`` in a checkout without descending into them.

    Depth-limited and prunes `.git` plus the matches themselves, so the walk
    stays cheap on a large tree. An empty name set never walks the tree.
    """
    names = frozenset(d for d in dir_names if d)
    if not names:
        return []
    found: list[Path] = []
    if not repo_dir.is_dir():
        return found
    base_depth = len(repo_dir.parts)
    for current, dirnames, _files in os.walk(repo_dir):
        current_path = Path(current)
        found.extend(current_path / d for d in dirnames if d in names)
        if len(current_path.parts) - base_depth + 1 >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = [d for d in dirnames if d != ".git" and d not in names]
    return found


def _stage_workspace_trash(
    ws_root: Path,
    *,
    reclaim_dirs: Iterable[str] = (),
    max_depth: int = 4,
) -> tuple[Path, ...]:
    """Rename reclaimable cache dirs into `.trash-*` staging dirs.

    Rename is atomic and near-free on the same filesystem, so a caller can
    hold a lock across this and defer the slow ``rmtree`` to after the lock
    is dropped. Targets: every ``reclaim_dirs`` match in the checkout (up to
    ``max_depth``), the workspace-private XDG cache (private caches live
    there) and the tmpdir — all re-created by ``ensure_workspace`` +
    ``bootstrap_workspace`` on the next run. Session transcripts, context,
    artifacts and the git worktree are never touched.

    Returns every staged trash dir, including leftovers from a previous
    interrupted reclaim.
    """
    if not ws_root.is_dir():
        return ()
    staged = [p for p in ws_root.iterdir() if p.name.startswith(_TRASH_PREFIX)]
    candidates = [
        ws_root / ".omp-xdg" / "cache",
        ws_root / ".omp-tmp",
        *_find_reclaim_dirs(ws_root / "repo", reclaim_dirs, max_depth=max_depth),
    ]
    trash_root: Path | None = None
    for index, victim in enumerate(candidates):
        try:
            st = victim.lstat()
        except FileNotFoundError:
            continue
        if not (stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode)):
            continue
        if trash_root is None:
            trash_root = ws_root / f"{_TRASH_PREFIX}{secrets.token_hex(4)}"
            trash_root.mkdir(mode=0o700)
            staged.append(trash_root)
        try:
            victim.rename(trash_root / f"{index}-{victim.name}")
        except OSError as exc:
            log.warning("cache reclaim rename failed", extra={"path": str(victim), "err": str(exc)})
    return tuple(staged)


def _purge_trash(staged: Iterable[Path]) -> None:
    for path in staged:
        shutil.rmtree(path, ignore_errors=True)


# ---------- SandboxManager ----------


class SandboxManager:
    """Manages a shared clone pool and per-issue worktrees.

    Remote-facing git operations are delegated to a `GitTransport`; the rest
    (worktree add/remove, identity config, directory layout) is purely local.
    """

    def __init__(
        self,
        root: Path,
        *,
        transport: GitTransport | None = None,
        artifact_cache: ArtifactCache | None = None,
        profile_resolver: Callable[[str], RepoProfile] | None = None,
        slot_group: str = "omp",
    ) -> None:
        self.root = root
        self.pool = root / "_pool"
        self.transport: GitTransport = transport or LocalGitTransport(token=None)
        self.artifact_cache = artifact_cache
        self._profile_resolver = profile_resolver
        self._slot_group = slot_group
        self._default_profile = RepoProfile()
        root.mkdir(parents=True, exist_ok=True)
        self.pool.mkdir(parents=True, exist_ok=True)
        self._repo_locks: dict[str, threading.RLock] = {}
        self._repo_locks_guard = threading.Lock()
        self._seal_pools()

    def _profile(self, repo: str) -> RepoProfile:
        if self._profile_resolver is None:
            return self._default_profile
        return self._profile_resolver(repo)

    def _repo_lock(self, repo: str) -> threading.RLock:
        with self._repo_locks_guard:
            lock = self._repo_locks.get(repo)
            if lock is None:
                lock = threading.RLock()
                self._repo_locks[repo] = lock
            return lock

    # ---- pool ----
    def pool_path(self, repo: str) -> Path:
        return pool_path(self.root, repo)

    def _seal_pools(self) -> None:
        """Seal every pool. Runs at startup, before any slot can reach a pool the entrypoint left group-writable."""
        identity = pool_identity(self.pool)
        if not identity:
            return
        _set_access(self.pool, uid=0, gid=identity["group"], add=_SEALED_DIR_BITS, drop=_NO_WRITE)
        for pool in self.pool.iterdir():
            _seal_pool(pool)

    def _require_pool_user(self, repo: str, slot_uid: int | None) -> None:
        """Make sure git in `repo`'s pool will not run as root while a slot can write there.

        Raises `PermissionError` for a pool that lacks the slot group.
        """
        if not _slot_permissions_active(slot_uid):
            return
        gid = _resolve_slot_gid(self._slot_group)
        if self.pool.stat().st_gid != gid:
            _set_access(self.pool, uid=0, gid=gid, add=_SEALED_DIR_BITS, drop=_NO_WRITE)
        pool = self.pool_path(repo)
        if pool.exists() and pool.stat().st_gid != gid:
            raise PermissionError(errno.EPERM, "clone pool does not belong to the slot group", str(pool))

    def ensure_clone(
        self,
        *,
        repo: str,
        clone_url: str,
        default_branch: str,
        refresh: bool = True,
    ) -> Path:
        """Create or refresh the shared clone for `repo`.

        `clone_url` MUST be a plain `https://github.com/<owner>/<repo>.git`
        (no embedded credentials). Auth is supplied per-call by the transport.
        """
        target = self.pool_path(repo)
        if (target / ".git").exists() or (target / "HEAD").exists():
            _seal_pool(target)
            self._reset_origin_url(target, clone_url)
            if refresh:
                self.transport.fetch_pool(repo=repo, pool_dir=target)
            return target
        target.mkdir(parents=True, exist_ok=True)
        self.transport.clone_pool(
            repo=repo,
            clone_url=clone_url,
            default_branch=default_branch,
            target=target,
        )
        _seal_pool(target)
        return target

    @staticmethod
    def _set_pool_config(pool: Path, key: str, value: str) -> subprocess.CompletedProcess[str]:
        """Set one key in the config `pool`'s worktrees share.

        Only root may write that file, so this edits it by name and opens no repository.
        """
        command = ["git", "config", "--file", str(_common_dir(pool) / "config"), key, value]
        return _safe_run(command, cwd=Path("/"), env=git_env())

    @classmethod
    def _reset_origin_url(cls, repo_dir: Path, clone_url: str) -> None:
        """Point origin at `clone_url` if origin exists and differs.

        Best-effort: silent no-op on a "no origin" failure (probe `get-url`
        first so we don't spam logs on first-time clones). A timed-out probe
        (124) is indeterminate and raises instead — see below.
        """
        probe = _safe_run(["git", "remote", "get-url", "origin"], cwd=repo_dir)
        if probe.returncode == 124:
            # A timed-out probe is indeterminate: we cannot tell whether origin
            # embeds a legacy credential that must be rewritten before fetch.
            # Fail closed so the event retries rather than fetching against a
            # possibly-credentialed origin.
            raise GitCommandError(["git", "remote", "get-url", "origin"], probe.returncode, probe.stdout, probe.stderr)
        if probe.returncode != 0:
            return
        if probe.stdout.strip() == clone_url:
            return
        cls._set_pool_config(repo_dir, "remote.origin.url", clone_url)

    @classmethod
    def _configure_pool(cls, pool: Path, *, author_name: str, author_email: str) -> None:
        """Write the identity all of `pool`'s worktrees commit with.

        Also keeps branches from recording an upstream: slots cannot write
        the config, so their `git checkout -b` would fail on it.
        """
        for key, value in (
            ("user.email", author_email),
            ("user.name", author_name),
            ("branch.autoSetupMerge", "false"),
        ):
            proc = cls._set_pool_config(pool, key, value)
            if proc.returncode != 0:
                raise GitCommandError(["git", "config", key, value], proc.returncode, proc.stdout, proc.stderr)

    # ---- per-issue workspace ----
    def workspace_root(self, repo: str, number: int | str) -> Path:
        return self.root / workspace_key(repo, number)

    def ensure_workspace(
        self,
        *,
        repo: str,
        number: int,
        title: str,
        clone_url: str,
        default_branch: str,
        existing_branch: str | None = None,
        pr_head: int | None = None,
        pr_head_ref: str | None = None,
        pr_head_sha: str | None = None,
        pr_head_same_repo: bool = False,
        recorded_branch: str | None = None,
        author_name: str,
        author_email: str,
        slot_uid: int | None = None,
        profile: RepoProfile | None = None,
    ) -> Workspace:
        """Create or resume a per-issue worktree.

        `recorded_branch` is the branch an earlier run left this issue on. A
        checkout that has to be recreated returns to it if the pool still has it.
        """
        with self._repo_lock(repo):
            if pr_head is not None and existing_branch is not None:
                raise ValueError("ensure_workspace accepts either pr_head or existing_branch, not both")
            self._require_pool_user(repo, slot_uid)
            pool = self.ensure_clone(repo=repo, clone_url=clone_url, default_branch=default_branch)
            self._configure_pool(pool, author_name=author_name, author_email=author_email)
            ws_root = self.workspace_root(repo, number)
            repo_dir = ws_root / "repo"
            session_dir = ws_root / ".omp-session"
            context_dir = ws_root / "context"
            artifacts_dir = ws_root / "artifacts"
            for path in (ws_root, session_dir, context_dir, context_dir / "repro", artifacts_dir):
                path.mkdir(parents=True, exist_ok=True)
            profile = profile if profile is not None else self._profile(repo)
            slot_group = self._slot_group

            if recorded_branch is not None:
                known = _safe_run(["git", "show-ref", "--verify", "--quiet", f"refs/heads/{recorded_branch}"], cwd=pool)
                if known.returncode != 0:
                    recorded_branch = None
            branch = (
                f"review/pr-{pr_head}"
                if pr_head is not None
                else existing_branch
                or recorded_branch
                or make_branch(
                    issue_number=number,
                    title=title,
                    seed=f"{repo}#{number}",
                    prefix=profile.pr_template.branch_prefix,
                )
            )

            if repo_dir.is_symlink():
                # The slot owns `ws_root`; the checkout is only ever a real directory.
                repo_dir.unlink()
            repo_exists = (repo_dir / ".git").exists()
            unregistered = ws_root / "repo.unregistered"
            if repo_exists:
                gitdir = _worktree_gitdir(repo_dir, pool)
                if gitdir is None:
                    log.warning("worktree metadata lost; rebuilding", extra={"repo": repo, "number": number})
                    shutil.rmtree(unregistered, ignore_errors=True)
                    repo_dir.rename(unregistered)
                    repo_exists = False
                else:
                    _lock_worktree(gitdir)
            workspace_prepared = False
            on_own_branch = False
            if repo_exists:
                # Existing workspaces are already slot-owned from the previous run.
                # Refresh pool-side group bits, then hand the tree to the current
                # slot before running any git command inside the worktree; root's
                # uid-0 bypass does not bypass git's safe.directory ownership check.
                _share_git_metadata_with_slots(repo_dir, slot_uid, slot_group=slot_group)
                _provision_runtime_dirs(ws_root, workspace_config=profile.workspace)
                _chown_workspace(ws_root, slot_uid)
                workspace_prepared = True
            if not repo_exists:
                if pr_head is not None:
                    self.transport.fetch_pr_head(
                        repo=repo,
                        pool_dir=pool,
                        pr_number=pr_head,
                        head_ref=pr_head_ref,
                        head_sha=pr_head_sha,
                        same_repo=pr_head_same_repo,
                    )
                    _worktree_add(
                        ["git", "worktree", "add", "--detach", str(repo_dir), "FETCH_HEAD"],
                        pool=pool,
                        repo_dir=repo_dir,
                    )
                else:
                    # Make sure the requested start point exists locally (best-effort).
                    # For follow-ups on an existing PR, `existing_branch` is the remote
                    # head branch we need to amend; starting from default would silently
                    # lose the PR's current commits if the local pool branch is absent.
                    self.transport.fetch_base_ref(repo=repo, pool_dir=pool, ref=existing_branch or default_branch)
                    probe = ["git", "rev-parse", "--verify", f"refs/heads/{branch}"]
                    check = _safe_run(probe, cwd=pool)
                    if check.returncode == 124:
                        # A timed-out probe is indeterminate, not "branch absent".
                        # Falling through would create the worktree from the wrong
                        # start point; fail instead so the event retries.
                        raise GitCommandError(probe, check.returncode, check.stdout, check.stderr)
                    if check.returncode == 0:
                        on_own_branch = True
                        _worktree_add(
                            ["git", "worktree", "add", str(repo_dir), branch],
                            pool=pool,
                            repo_dir=repo_dir,
                        )
                    else:
                        start_point = f"origin/{default_branch}"
                        if existing_branch:
                            remote_probe = ["git", "rev-parse", "--verify", f"refs/remotes/origin/{existing_branch}"]
                            remote = _safe_run(remote_probe, cwd=pool)
                            if remote.returncode == 124:
                                # Same: an indeterminate probe must not silently fall
                                # back to origin/default and lose the PR's commits.
                                raise GitCommandError(remote_probe, remote.returncode, remote.stdout, remote.stderr)
                            if remote.returncode == 0:
                                start_point = f"origin/{existing_branch}"
                        _worktree_add(
                            ["git", "worktree", "add", "-b", branch, str(repo_dir), start_point],
                            pool=pool,
                            repo_dir=repo_dir,
                        )
                if unregistered.exists():
                    # Keep the old files, which may hold uncommitted edits, but only
                    # on the branch they came from: on any other base they would
                    # show up as edits that revert everything merged since.
                    if on_own_branch:
                        (repo_dir / ".git").replace(unregistered / ".git")
                        shutil.rmtree(repo_dir)
                        unregistered.rename(repo_dir)
                    else:
                        shutil.rmtree(unregistered)
            else:
                symref = ["git", "symbolic-ref", "--quiet", "--short", "HEAD"]
                current = _safe_run(
                    symref,
                    cwd=repo_dir,
                    env=git_env(repo_dir),
                    **_slot_subprocess_kwargs(slot_uid, slot_group=slot_group),
                )
                if current.returncode == 124:
                    # A timed-out probe is indeterminate, not "detached HEAD".
                    # Silently keeping the caller-supplied branch could mismatch
                    # the real checkout; fail so the event retries.
                    raise GitCommandError(symref, current.returncode, current.stdout, current.stderr)
                if current.returncode == 0 and current.stdout.strip():
                    branch = current.stdout.strip()
                    if existing_branch is not None and existing_branch != branch:
                        log.warning(
                            "workspace branch mapping %r differs from checked-out branch %r; using checkout",
                            existing_branch,
                            branch,
                        )
            if not workspace_prepared:
                _share_git_metadata_with_slots(repo_dir, slot_uid, slot_group=slot_group)
                _provision_runtime_dirs(ws_root, workspace_config=profile.workspace)
                _chown_workspace(ws_root, slot_uid)
            _share_git_metadata_with_slots(repo_dir, slot_uid, slot_group=slot_group)
            workspace = Workspace(
                root=ws_root,
                repo_dir=repo_dir,
                session_dir=session_dir,
                context_dir=context_dir,
                artifacts_dir=artifacts_dir,
                branch=branch,
                repo_full_name=repo,
                issue_number=number,
                profile=profile,
            )
            # Populate independent artifact copies after workspace ownership is set.
            self._populate_artifact_caches(workspace, profile=profile, slot_uid=slot_uid)
            return workspace

    def ensure_release_workspace(
        self,
        *,
        repo: str,
        clone_url: str,
        default_branch: str,
        tag: str,
        author_name: str,
        author_email: str,
        slot_uid: int | None = None,
        profile: RepoProfile | None = None,
    ) -> Workspace:
        """Create or reset the repository's reusable main-branch release worktree."""
        with self._repo_lock(repo):
            self._require_pool_user(repo, slot_uid)
            pool = self.ensure_clone(
                repo=repo,
                clone_url=clone_url,
                default_branch=default_branch,
                refresh=False,
            )
            self.transport.fetch_pool(repo=repo, pool_dir=pool)
            self._configure_pool(pool, author_name=author_name, author_email=author_email)
            ws_root = self.workspace_root(repo, "release")
            repo_dir = ws_root / "repo"
            session_dir = ws_root / f".omp-session-{tag}"
            context_dir = ws_root / "context"
            artifacts_dir = ws_root / "artifacts"
            for path in (ws_root, session_dir, context_dir, context_dir / "repro", artifacts_dir):
                path.mkdir(parents=True, exist_ok=True)
            profile = profile if profile is not None else self._profile(repo)
            slot_group = self._slot_group

            detach = ["git", "checkout", "--detach"]
            detached = _safe_run(detach, cwd=pool)
            if detached.returncode != 0:
                raise GitCommandError(detach, detached.returncode, detached.stdout, detached.stderr)

            if not (repo_dir / ".git").exists():
                _worktree_add(
                    [
                        "git",
                        "worktree",
                        "add",
                        "-B",
                        default_branch,
                        str(repo_dir),
                        f"origin/{default_branch}",
                    ],
                    pool=pool,
                    repo_dir=repo_dir,
                )

            _share_git_metadata_with_slots(repo_dir, slot_uid, slot_group=slot_group)
            _provision_runtime_dirs(ws_root, workspace_config=profile.workspace)
            _chown_workspace(ws_root, slot_uid)
            slot_git_kwargs = _slot_subprocess_kwargs(slot_uid, slot_group=slot_group)
            commands = (
                ["git", "checkout", "-B", default_branch, f"origin/{default_branch}"],
                ["git", "reset", "--hard", f"origin/{default_branch}"],
                ["git", "clean", "-fd"],
            )
            for command in commands:
                proc = _safe_run(command, cwd=repo_dir, env=git_env(repo_dir), **slot_git_kwargs)
                if proc.returncode != 0:
                    raise GitCommandError(command, proc.returncode, proc.stdout, proc.stderr)
            _share_git_metadata_with_slots(repo_dir, slot_uid, slot_group=slot_group)
            workspace = Workspace(
                root=ws_root,
                repo_dir=repo_dir,
                session_dir=session_dir,
                context_dir=context_dir,
                artifacts_dir=artifacts_dir,
                branch=default_branch,
                repo_full_name=repo,
                issue_number="release",
                profile=profile,
            )
            self._populate_artifact_caches(workspace, profile=profile, slot_uid=slot_uid)
            return workspace

    def _populate_artifact_caches(
        self,
        workspace: Workspace,
        *,
        profile: RepoProfile,
        slot_uid: int | None = None,
    ) -> None:
        """Copy cached build artifacts into the worktree for every configured spec that hits.

        Best-effort per spec: a key or populate failure is logged and the
        remaining specs still run. The output dir is NOT required to exist —
        a miss creates nothing, a hit implies this source state produces the
        artifacts, so creating the dir is correct.
        """
        cache = self.artifact_cache
        if cache is None or not profile.artifact_caches:
            return
        owner = (slot_uid, slot_uid) if _slot_permissions_active(slot_uid) and slot_uid is not None else None
        for spec in profile.artifact_caches:
            try:
                key = artifact_compute_key(workspace.repo_dir, spec, slot_uid=slot_uid)
            except (subprocess.SubprocessError, RuntimeError, OSError) as exc:
                log.debug(
                    "artifact_cache key compute failed",
                    extra={
                        "workspace": workspace.workspace_key,
                        "spec": spec.name,
                        "err": redact_credentials(str(exc)),
                    },
                )
                continue
            try:
                hit = cache.populate_workspace(
                    spec,
                    workspace.repo_full_name,
                    key,
                    workspace.repo_dir / spec.output_dir,
                    owner=owner,
                )
            except OSError as exc:
                log.warning(
                    "artifact_cache populate failed",
                    extra={"workspace": workspace.workspace_key, "spec": spec.name, "key": key, "err": str(exc)},
                )
                continue
            log.info(
                "artifact_cache",
                extra={
                    "action": "hit" if hit is not None else "miss",
                    "workspace": workspace.workspace_key,
                    "repo": workspace.repo_full_name,
                    "spec": spec.name,
                    "key": key,
                    "files": [p.name for p in hit.files] if hit is not None else [],
                },
            )

    def remove_workspace(self, *, repo: str, number: int | str) -> None:
        with self._repo_lock(repo):
            ws_root = self.workspace_root(repo, number)
            repo_dir = ws_root / "repo"
            pool = self.pool_path(repo)
            # The workspace root goes last: a cleanup that failed halfway is
            # found again by its retry, and a repeated close scans nothing.
            if ws_root.exists():
                shutil.rmtree(repo_dir, ignore_errors=True)
                _forget_worktree(pool, repo_dir)
                shutil.rmtree(ws_root, ignore_errors=True)

    def reclaim_workspace_caches(self, *, repo: str, number: int | str) -> bool:
        """Strip re-creatable dependency caches from an idle workspace.

        Every task run re-bootstraps the workspace (see
        ``host_tools.bootstrap_workspace``), so between runs the repo's
        configured ``workspace.reclaim_dirs`` and the workspace-private XDG
        cache are dead weight — potentially GBs per issue that would
        otherwise persist until the issue closes, which is exactly how the
        host runs out of disk. ``--continue`` resumes are unaffected: session
        transcripts, context, artifacts and the worktree survive.

        The rename pass runs under the per-repo lock (serialized against
        ``ensure_workspace``); the slow deletes happen after the lock is
        dropped. Returns True when anything was reclaimed.
        """
        ws_config = self._profile(repo).workspace
        with self._repo_lock(repo):
            staged = _stage_workspace_trash(
                self.workspace_root(repo, number),
                reclaim_dirs=ws_config.reclaim_dirs,
                max_depth=ws_config.reclaim_max_depth,
            )
        _purge_trash(staged)
        return bool(staged)

    def reclaim_all_caches(self) -> int:
        """Sweep dependency caches from every workspace under ``root``.

        Crash-leftover recovery: called from ``WorkerPool.start()`` before
        the dispatch loop comes online, so no task can be touching a
        workspace and the per-repo locks are deliberately skipped. Returns
        the number of workspaces that had something to reclaim. Each
        workspace's repo (and so its reclaim policy) is recovered from the
        ``<owner>__<repo>__<number>`` directory name.
        """
        if not self.root.is_dir():
            return 0
        count = 0
        for entry in sorted(self.root.iterdir()):
            if entry.name == "_pool" or entry.name.startswith(".") or not entry.is_dir():
                continue
            ws_config = self._profile_for_workspace_dir(entry.name).workspace
            staged = _stage_workspace_trash(
                entry,
                reclaim_dirs=ws_config.reclaim_dirs,
                max_depth=ws_config.reclaim_max_depth,
            )
            if staged:
                _purge_trash(staged)
                count += 1
        return count

    def _profile_for_workspace_dir(self, name: str) -> RepoProfile:
        """Resolve the profile for a ``workspace_key`` dir name; default profile if unparseable."""
        # GitHub owners cannot contain `_`, so the first `__` ends the owner;
        # the last `__` starts the issue number (repo names may contain `__`).
        prefix, _sep, _number = name.rpartition("__")
        owner, sep, repo_name = prefix.partition("__")
        if not sep or not owner or not repo_name:
            return self._default_profile
        return self._profile(f"{owner}/{repo_name}")


__all__ = [
    "GitCommandError",
    "GitTransport",
    "LocalGitTransport",
    "SandboxManager",
    "Workspace",
    "make_branch",
    "rename_workspace_branch",
    "redact_credentials",
    "validate_branch_slug",
    "workspace_key",
]
