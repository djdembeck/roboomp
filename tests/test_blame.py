"""Stage-1 git blame & regression dossier tests against real local git repositories."""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from robomp.blame import (
    build_fix_dossier,
    changed_files_between,
    existing_paths_at_ref,
    is_fix_commit,
    is_non_code_path,
)
from robomp.db import Database
from robomp.github_client import IssueIndexEntry
from robomp.repo_config import NotesConfig


def _git(repo: Path, *args: str, env_extra: dict[str, str] | None = None) -> str:
    env = os.environ.copy()
    env.setdefault("GIT_AUTHOR_NAME", "Alice")
    env.setdefault("GIT_AUTHOR_EMAIL", "alice@example.com")
    env.setdefault("GIT_COMMITTER_NAME", "Alice")
    env.setdefault("GIT_COMMITTER_EMAIL", "alice@example.com")
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Alice")
    _git(repo, "config", "user.email", "alice@example.com")
    return repo


def _commit(
    repo: Path,
    files: dict[str, str],
    message: str,
    *,
    author_name: str = "Alice",
    author_email: str = "alice@example.com",
    days_ago: int = 0,
) -> str:
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", *files.keys())
    ts = int((datetime.now(UTC) - timedelta(days=days_ago)).timestamp())
    date_str = f"{ts} +0000"
    _git(
        repo,
        "commit",
        "-m",
        message,
        env_extra={
            "GIT_AUTHOR_NAME": author_name,
            "GIT_AUTHOR_EMAIL": author_email,
            "GIT_COMMITTER_NAME": author_name,
            "GIT_COMMITTER_EMAIL": author_email,
            "GIT_AUTHOR_DATE": date_str,
            "GIT_COMMITTER_DATE": date_str,
        },
    )
    return _git(repo, "rev-parse", "HEAD")


def test_is_fix_commit_and_non_code_path() -> None:
    assert is_fix_commit("fix(lsp): journal moves and deletes")
    assert is_fix_commit("Merge PR #42: fix(shell): resolve PATH on Windows")
    assert is_fix_commit('Revert "feat(ui): break focus"')
    assert not is_fix_commit("feat(tui): add rainbow theme")
    assert not is_fix_commit("refactor(ai): split provider module")

    assert is_non_code_path("tests/test_foo.py")
    assert is_non_code_path("packages/a/test/foo.test.ts")
    assert is_non_code_path("packages/coding-agent/CHANGELOG.md")
    assert is_non_code_path("docs/guide.md")
    assert not is_non_code_path("packages/coding-agent/src/lsp/edits.ts")
    assert not is_non_code_path("crates/shell/src/sys/spawn/unix/warm.rs")


def test_blame_identifies_bot_culprit_and_prior_fix(tmp_path: Path, db: Database) -> None:
    repo = _init_repo(tmp_path)
    _commit(repo, {"src/warm.py": "def is_shim(path):\n    return False\n"}, "feat(shell): add warm pool", days_ago=90)
    bot_sha = _commit(
        repo,
        {"src/warm.py": "def is_shim(path):\n    return path.endswith('mise')\n"},
        "fix(shell): reject mise symlink shims",
        author_name="robomp-bot",
        author_email="robomp-bot@example.invalid",
        days_ago=2,
    )
    fix_sha = _commit(
        repo,
        {"src/warm.py": "def is_shim(path):\n    return check_sys_executable(path)\n"},
        "fix(shell): reject copied version manager shims\n\nFollows #101",
        days_ago=0,
    )
    db.upsert_issue_index(
        IssueIndexEntry(
            repo="octo/widget",
            number=101,
            is_pull_request=True,
            title="fix(shell): reject mise symlink shims",
            body="",
            state="closed",
            state_reason="",
            merged_at="2026-12-25T00:00:00Z",
            author="robomp-bot",
            labels=("fix",),
            comments=0,
            created_at="2026-12-25T00:00:00Z",
            updated_at="2026-12-25T00:00:00Z",
            html_url="https://github.com/octo/widget/pull/101",
        )
    )

    dossier = build_fix_dossier(repo, "octo/widget", fix_sha, db=db, bot_login="robomp-bot")
    assert dossier is not None
    assert dossier.trigger_reason == "roboomp_followup"
    assert dossier.follows_roboomp_prs == ((101, "fix(shell): reject mise symlink shims"),)
    assert dossier.culprits
    assert dossier.culprits[0].sha == bot_sha
    assert dossier.culprits[0].is_roboomp is True
    assert dossier.culprits[0].is_prior_fix is True
    assert not dossier.purely_additive


def test_blame_steps_back_past_refactor_commit(tmp_path: Path, db: Database) -> None:
    repo = _init_repo(tmp_path)
    orig_sha = _commit(
        repo,
        {"src/reader.py": "def read_url(url, programmatic=False):\n    return truncate(fetch(url))\n"},
        "feat(read): initial url reader",
        days_ago=60,
    )
    refactor_sha = _commit(
        repo,
        {
            "src/reader.py": "def read_url(url: str, programmatic: bool = False):\n    return truncate_body(fetch(url))\n"
        },
        "refactor(read): rename truncate helper across reader",
        days_ago=10,
    )
    fix_sha = _commit(
        repo,
        {
            "src/reader.py": (
                "def read_url(url: str, programmatic: bool = False):\n"
                "    data = fetch(url)\n"
                "    return data if programmatic else truncate(data)\n"
            )
        },
        "fix(read): preserve whole page for programmatic callers",
        days_ago=0,
    )

    dossier = build_fix_dossier(repo, "octo/widget", fix_sha, db=db, bot_login="robomp-bot")
    assert dossier is not None
    assert dossier.masked_refactors
    assert refactor_sha[:10] in dossier.masked_refactors[0]
    culprit_shas = [c.sha for c in dossier.culprits]
    assert refactor_sha in culprit_shas
    assert orig_sha in culprit_shas
    stepped = [c for c in dossier.culprits if c.sha == orig_sha][0]
    assert stepped.stepped_back_from == refactor_sha[:10]


def test_purely_additive_fix_blames_anchor_without_eof_crash(tmp_path: Path, db: Database) -> None:
    repo = _init_repo(tmp_path)
    orig_sha = _commit(
        repo,
        {"src/schema.py": "def sanitize(tool):\n    return tool\n"},
        "feat(ai): tool schema pass-through",
        days_ago=5,
    )
    fix_sha = _commit(
        repo,
        {"src/schema.py": "def sanitize(tool):\n    return tool\n\ndef drop_bad(tools):\n    return tools\n"},
        "fix(ai): filter unsupported top-level schema keys",
        days_ago=0,
    )

    dossier = build_fix_dossier(repo, "octo/widget", fix_sha, db=db, bot_login="robomp-bot")
    assert dossier is not None
    assert dossier.purely_additive is True
    assert dossier.blamed_via_anchor is True
    assert dossier.culprits and dossier.culprits[0].sha == orig_sha
    assert dossier.trigger_reason == "recent_regression"


def test_superseded_unmerged_bot_pr_cross_links_comments(tmp_path: Path, db: Database) -> None:
    repo = _init_repo(tmp_path)
    _commit(repo, {"src/anthropic.py": "def filter_tools(tools):\n    return tools\n"}, "feat(ai): init", days_ago=120)
    fix_sha = _commit(
        repo,
        {"src/anthropic.py": "def filter_tools(tools):\n    return [t for t in tools if ok_top_level(t)]\n"},
        "fix(ai): omit only tools with invalid top-level anthropic parameter names\n\nFixes #500",
        days_ago=0,
    )
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    db.upsert_issue_index(
        IssueIndexEntry(
            repo="octo/widget",
            number=501,
            is_pull_request=True,
            title="fix(ai): omit tools with unsupported anthropic parameter names",
            body="Fixes #500",
            state="closed",
            state_reason="",
            merged_at="",
            author="robomp-bot",
            labels=("fix",),
            comments=1,
            created_at=now_iso,
            updated_at=now_iso,
            html_url="https://github.com/octo/widget/pull/501",
        )
    )
    db.upsert_issue(key="octo/widget#500", repo="octo/widget", number=500, state="closed", pr_number=501)
    db.record_event(
        delivery_id="d-comment-1",
        event_type="issue_comment",
        repo="octo/widget",
        issue_key="octo/widget#500",
        payload={
            "action": "created",
            "comment": {
                "user": {"login": "reviewer1"},
                "body": "Nested $filter properties actually work; Anthropic only validates top-level keys.",
            },
        },
        state="done",
    )

    dossier = build_fix_dossier(
        repo,
        "octo/widget",
        fix_sha,
        db=db,
        bot_login="robomp-bot",
        config=NotesConfig(recent_days_threshold=30),
    )
    assert dossier is not None
    assert dossier.trigger_reason == "superseded_roboomp_pr"
    assert len(dossier.superseded_roboomp_prs) == 1
    assert dossier.superseded_roboomp_prs[0].number == 501
    assert "top-level" in dossier.superseded_roboomp_prs[0].comments[0][1]


def test_superseded_pr_matcher_rejects_unrelated_and_matches_path_plus_symbol(tmp_path: Path, db: Database) -> None:
    repo = _init_repo(tmp_path)
    _commit(
        repo,
        {
            "packages/ai/src/auth-gateway/http.ts": "export function retryDelay() { return 1; }\n",
            "packages/ai/src/providers/anthropic.ts": "export function cleanTools(x: any) { return x; }\n",
        },
        "feat(ai): init",
        days_ago=120,
    )
    # Unrelated fix in the same auth-gateway file (`http.ts`) — must NOT match PR #601.
    gateway_fix = _commit(
        repo,
        {"packages/ai/src/auth-gateway/http.ts": "export function retryDelay() { return 2; }\n"},
        "fix(ai): forward provider retry wait on auth-gateway\n\nFixes #60",
        days_ago=0,
    )
    # Unlinked fix (no Fixes #N) touching anthropic.ts with shared `$filter` identifier — MUST match PR #602.
    anthropic_fix = _commit(
        repo,
        {"packages/ai/src/providers/anthropic.ts": "export function cleanTools(x: any) { return [x]; }\n"},
        "fix(ai): skip tools with invalid `$filter` top-level key",
        days_ago=0,
    )

    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for number, title, body in (
        (
            601,
            "fix(ai): rejected structured output on gateway openai routes",
            "## Cause\n`packages/ai/src/auth-gateway/http.ts` dropped schema.\nFixes #600",
        ),
        (
            602,
            "fix(ai): omitted tools with unsupported anthropic schema",
            "## Repro\nTool with `$filter` in `packages/ai/src/providers/anthropic.ts` returned 400.",
        ),
        (
            603,
            "fix(coding-agent): unrelated fix mentioning packages/ai and gateway",
            "## Cause\nTouches packages/coding-agent/src/tools/bash.ts on gateway retry.",
        ),
    ):
        db.upsert_issue_index(
            IssueIndexEntry(
                repo="octo/widget",
                number=number,
                is_pull_request=True,
                title=title,
                body=body,
                state="closed",
                state_reason="",
                merged_at="",
                author="robomp-bot",
                labels=("fix",),
                comments=0,
                created_at=now_iso,
                updated_at=now_iso,
                html_url=f"https://github.com/octo/widget/pull/{number}",
            )
        )

    # `#60` must not match `#600`, and same-file `http.ts` + path-word `gateway` must not match #601 or #603.
    gateway_dossier = build_fix_dossier(
        repo,
        "octo/widget",
        gateway_fix,
        db=db,
        bot_login="robomp-bot",
        config=NotesConfig(recent_days_threshold=30),
    )
    assert gateway_dossier is not None
    assert gateway_dossier.superseded_roboomp_prs == ()
    assert gateway_dossier.trigger_reason is None

    # Exact path `packages/ai/src/providers/anthropic.ts` + shared backticked `$filter` matches PR #602 only.
    anthropic_dossier = build_fix_dossier(
        repo,
        "octo/widget",
        anthropic_fix,
        db=db,
        bot_login="robomp-bot",
        config=NotesConfig(recent_days_threshold=30),
    )
    assert anthropic_dossier is not None
    assert [pr.number for pr in anthropic_dossier.superseded_roboomp_prs] == [602]
    assert anthropic_dossier.trigger_reason == "superseded_roboomp_pr"


def test_low_signal_ancient_fix_and_test_only_fix(tmp_path: Path, db: Database) -> None:
    repo = _init_repo(tmp_path)
    _commit(repo, {"src/old.py": "VAL = 1\n"}, "feat: initial constant", days_ago=180)
    low_sha = _commit(repo, {"src/old.py": "VAL = 2\n"}, "fix: tweak ancient constant", days_ago=0)
    test_only_sha = _commit(repo, {"tests/test_old.py": "assert True\n"}, "fix(test): tighten assertion", days_ago=0)

    low_dossier = build_fix_dossier(
        repo, "octo/widget", low_sha, db=db, bot_login="robomp-bot", config=NotesConfig(recent_days_threshold=30)
    )
    assert low_dossier is not None
    assert low_dossier.trigger_reason is None

    assert build_fix_dossier(repo, "octo/widget", test_only_sha, db=db, bot_login="robomp-bot") is None


def test_changed_files_and_existing_paths_at_ref(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    base = _commit(repo, {"src/a.py": "a = 1\n", "src/sub/b.py": "b = 1\n"}, "feat: init")
    (repo / "src/a.py").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "chore: remove a.py")
    head = _commit(repo, {"src/sub/c.py": "c = 1\n"}, "feat: add c.py")

    changed = changed_files_between(repo, base, head)
    assert set(changed) == {"src/a.py", "src/sub/c.py"}

    present = existing_paths_at_ref(repo, "HEAD", ["src/a.py", "src/sub/b.py", "src/sub/", "src/missing/"])
    assert present == {"src/sub/b.py", "src/sub/"}
