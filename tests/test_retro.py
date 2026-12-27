"""End-to-end tests for Stage-2 retro synthesis, RetroService, HTTP/Console API, and `robomp notes` CLI."""

from __future__ import annotations

import os
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from omp_rpc import HostToolContext, RpcCommandError

from robomp.blame import FixDossier
from robomp.cli import main as cli_main
from robomp.config import Settings
from robomp.db import Database, RepoNoteRow, close_database
from robomp.github_client import GitHubClient, RepoInfo
from robomp.notes import RetroVerdict
from robomp.repo_config import NotesConfig
from robomp.retro import RetroService, build_record_retro_verdict_tool
from robomp.sandbox import LocalGitTransport, SandboxManager
from robomp.server import create_app
from tests.paused_pool import PausedPoolFactory


def _git(cwd: Path, *args: str) -> str:
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "Alice",
            "GIT_AUTHOR_EMAIL": "alice@example.com",
            "GIT_COMMITTER_NAME": "Alice",
            "GIT_COMMITTER_EMAIL": "alice@example.com",
        }
    )
    return subprocess.run(
        ["git", *args], cwd=str(cwd), env=env, capture_output=True, text=True, check=True
    ).stdout.strip()


def _seed_git_repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "src").mkdir()
    (repo / "src/launch.py").write_text("def launch():\n    return 'tmp'\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat(browser): launch headless chrome")

    (repo / "src/launch.py").write_text("def launch():\n    return mkdtemp()\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fix(browser): own chrome profile dir")

    (repo / "src/launch.py").write_text("def launch():\n    return create_owned_profile()\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fix(browser): clean owned profile dir on exit")
    fix1 = _git(repo, "rev-parse", "HEAD")

    (repo / "src/launch.py").write_text(
        "def launch():\n    return create_owned_profile(retry=True)\n", encoding="utf-8"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fix(browser): retry owned profile cleanup on EBUSY")
    fix2 = _git(repo, "rev-parse", "HEAD")
    return repo, fix1, fix2


class _FakeSynthesizer:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[str] = []

    def synthesize(
        self,
        *,
        dossier: FixDossier,
        existing_notes: Sequence[RepoNoteRow],
        repo_dir: Path,
        default_branch: str,
        notes_config: NotesConfig,
    ) -> RetroVerdict:
        self.calls.append(dossier.fix_sha)
        return self._handler(dossier, existing_notes)


def test_record_retro_verdict_tool_validation() -> None:
    captured: list[RetroVerdict] = []
    tool = build_record_retro_verdict_tool(captured)
    ctx = HostToolContext(tool_call_id="retro-1", _cancel_event=threading.Event(), _send_update=lambda _p: None)

    # Non-regression origin_kind MUST NOT set should_record=True.
    with pytest.raises(RpcCommandError, match="should_record=false"):
        tool.execute(
            {
                "origin_kind": "mechanism_extension",
                "should_record": True,
                "summary": "extended switch statement",
                "action": "create",
                "kind": "invariant",
                "title": "Should fail",
                "body": "Should fail",
            },
            ctx,
        )

    # action=update requires target_note_id.
    with pytest.raises(RpcCommandError, match="target_note_id"):
        tool.execute(
            {
                "origin_kind": "true_regression",
                "should_record": True,
                "summary": "missed cleanup",
                "action": "update",
                "kind": "invariant",
                "title": "T",
                "body": "B",
            },
            ctx,
        )

    # Negative verdict succeeds cleanly.
    res = tool.execute(
        {"origin_kind": "never_implemented", "should_record": False, "summary": "GLSL never existed before."},
        ctx,
    )
    assert "should_record=False" in res
    assert len(captured) == 1
    assert captured[0].origin_kind == "never_implemented"
    assert captured[0].should_record is False


def test_retro_service_create_update_dedup_and_scan(tmp_path: Path, settings: Settings, db: Database) -> None:
    repo_dir, fix1, fix2 = _seed_git_repo(tmp_path)

    def _decide(dossier: FixDossier, existing: Sequence[RepoNoteRow]) -> RetroVerdict:
        if dossier.fix_sha == fix1:
            return RetroVerdict(
                origin_kind="true_regression",
                should_record=True,
                summary="Explicit --user-data-dir bypassed puppeteer exit cleanup.",
                action="create",
                kind="invariant",
                title="Owned browser profile dirs need exit cleanup",
                body="Rule: register postmortem cleanup whenever --user-data-dir is passed.",
                paths=("src/launch.py",),
                symbols=("create_owned_profile",),
            )
        # Consolidate onto existing note for fix2!
        assert existing, "expected fix1's note to be visible during fix2 consolidation"
        return RetroVerdict(
            origin_kind="incomplete_prior_fix",
            should_record=True,
            summary="Exit cleanup also needs EBUSY retries on Windows.",
            action="update",
            target_note_id=existing[0].id,
            kind="invariant",
            title="Owned browser profile dirs need retried exit cleanup",
            body="Rule: register lock-tolerant postmortem cleanup whenever --user-data-dir is passed.",
            paths=("src/launch.py",),
            symbols=("create_owned_profile",),
        )

    synth = _FakeSynthesizer(_decide)
    gh = GitHubClient(token="t", transport=httpx.MockTransport(lambda req: httpx.Response(200, json={})))
    sandbox = SandboxManager(settings.workspace_root, transport=LocalGitTransport(token=None))
    service = RetroService(settings=settings, db=db, github=gh, sandbox=sandbox, synthesizer=synth)

    out1 = service.analyze_commit("octo/widget", fix1, repo_dir=repo_dir)
    assert out1.status == "recorded"
    assert out1.note_id is not None

    # Deduplicated on repeat call.
    dup = service.analyze_commit("octo/widget", fix1, repo_dir=repo_dir)
    assert dup.status == "skipped_duplicate"
    assert len(synth.calls) == 1

    # Second fix consolidates into the SAME note and bumps reinforcements.
    out2 = service.analyze_commit("octo/widget", fix2, repo_dir=repo_dir)
    assert out2.status == "recorded"
    assert out2.note_id == out1.note_id
    consolidated = db.get_repo_note(out1.note_id)
    assert consolidated is not None
    assert consolidated.reinforcements == 2
    assert "lock-tolerant" in consolidated.body

    # Scanning pool advances watermark and skips already-analyzed commits.
    synthesized = service._scan_pool_sync("octo/widget", repo_dir, "main", NotesConfig())
    assert db.retro_watermark("octo/widget") == fix2
    assert synthesized <= 1  # only the earlier unanalyzed `fix(browser): own chrome profile dir` if any
    assert service._scan_pool_sync("octo/widget", repo_dir, "main", NotesConfig()) == 0


async def test_notify_merged_pr_skips_non_fix_and_runs_on_fix(tmp_path: Path, settings: Settings, db: Database) -> None:
    repo_dir, fix1, _fix2 = _seed_git_repo(tmp_path)
    # Prepare bare remote + pool clone under sandbox root.
    bare = tmp_path / "origin.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")
    _git(repo_dir, "remote", "add", "origin", str(bare))
    _git(repo_dir, "push", "-u", "origin", "main")

    synth = _FakeSynthesizer(
        lambda d, _e: RetroVerdict(
            origin_kind="mechanism_extension",
            should_record=False,
            summary="No regression.",
        )
    )

    class _StubGitHub(GitHubClient):
        async def get_repo(self, repo: str) -> RepoInfo:
            return RepoInfo(full_name=repo, default_branch="main", clone_url=str(bare), private=False)

    gh = _StubGitHub(token="t", transport=httpx.MockTransport(lambda req: httpx.Response(200, json={})))
    sandbox = SandboxManager(settings.workspace_root, transport=LocalGitTransport(token=None))
    service = RetroService(settings=settings, db=db, github=gh, sandbox=sandbox, synthesizer=synth)

    # Contributor non-fix PR is skipped immediately without cloning.
    skipped = await service.notify_merged_pr(
        "octo/widget",
        merge_commit_sha=fix1,
        pr_number=88,
        pr_title="docs: update readme",
        pr_author="contributor",
    )
    assert skipped is None
    assert synth.calls == []

    # Merged fix PR runs retro and logs negative verdict without creating a note.
    ran = await service.notify_merged_pr(
        "octo/widget",
        merge_commit_sha=fix1,
        pr_number=89,
        pr_title="fix(browser): clean owned profile dir on exit",
        pr_author="contributor",
    )
    assert ran is not None
    assert ran.status == "skipped_verdict"
    assert db.list_repo_notes("octo/widget") == []
    assert len(db.list_retro_runs("octo/widget")) == 1


def test_notes_http_api_and_cli(tmp_path: Path, settings: Settings) -> None:
    repo_dir, fix1, _fix2 = _seed_git_repo(tmp_path)
    app = create_app(settings, pool_factory=PausedPoolFactory())
    headers = {"X-Robomp-Console": "1"}
    with TestClient(app) as client:
        created = client.post(
            "/api/notes",
            headers=headers,
            json={
                "repo": "octo/widget",
                "kind": "invariant",
                "title": "Keep exit cleanup",
                "body": "Rule: always clean temp profiles.",
                "paths": ["src/launch.py"],
                "symbols": ["launch"],
            },
        )
        assert created.status_code == 201
        note_id = created.json()["note"]["id"]

        listed = client.get("/notes?repo=octo/widget")
        assert listed.status_code == 200
        assert len(listed.json()["notes"]) == 1

        by_path = client.get("/api/notes?repo=octo/widget&path=src/launch.py")
        assert by_path.status_code == 200
        assert by_path.json()["notes"][0]["id"] == note_id

        patched = client.patch(
            f"/api/notes/{note_id}",
            headers=headers,
            json={"status": "graduated", "title": "Graduated cleanup rule"},
        )
        assert patched.status_code == 200
        assert patched.json()["note"]["status"] == "graduated"

        archived = client.delete(f"/api/notes/{note_id}", headers=headers)
        assert archived.status_code == 200
        assert archived.json()["status"] == "stale"

        runs = client.get("/api/notes/runs?repo=octo/widget")
        assert runs.status_code == 200
        assert runs.json()["runs"] == []

    close_database()

    # Exercise CLI subcommands against the same settings/sqlite.
    runner = CliRunner()
    res = runner.invoke(
        cli_main,
        [
            "notes",
            "add",
            "--repo",
            "octo/widget",
            "--title",
            "CLI note",
            "--body",
            "Rule: check sibling paths",
            "--path",
            "src/launch.py",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "created note #" in res.output

    res_list = runner.invoke(cli_main, ["notes", "list", "--repo", "octo/widget"])
    assert res_list.exit_code == 0, res_list.output
    assert "CLI note" in res_list.output

    res_retro = runner.invoke(
        cli_main,
        ["notes", "retro", "octo/widget", fix1, "--repo-dir", str(repo_dir), "--dry-run"],
    )
    assert res_retro.exit_code == 0, res_retro.output
    assert "Blamed origin commit" in res_retro.output

    res_backfill = runner.invoke(
        cli_main,
        ["notes", "backfill", "octo/widget", "--repo-dir", str(repo_dir), "--window", "10", "--dry-run"],
    )
    assert res_backfill.exit_code == 0, res_backfill.output
    assert "dry_run" in res_backfill.output
