"""`robomp backlog`: queue open items that predate the webhook, routed like webhook deliveries."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import pytest

from robomp.backlog import recover_missed, sweep_backlog
from robomp.config import Settings
from robomp.db import Database, issue_key
from robomp.github_client import GitHubError, IssueIndexEntry, PullRequestInfo, RepoInfo
from robomp.github_events import route_with_policy

REPO = "octo/widget"


def _entry(number: int, *, pr: bool = False, labels: tuple[str, ...] = ()) -> IssueIndexEntry:
    return IssueIndexEntry(
        repo=REPO,
        number=number,
        is_pull_request=pr,
        title=f"item {number}",
        body="",
        state="open",
        state_reason="",
        merged_at="",
        author="alice",
        labels=labels,
        comments=0,
        created_at="",
        updated_at="",
        html_url="",
    )


@dataclass
class _FakeGitHub:
    entries: list[IssueIndexEntry]
    pr_authors: dict[int, str] = field(default_factory=dict)
    drafts: set[int] = field(default_factory=set)
    closed_prs: set[int] = field(default_factory=set)
    reactions: list[tuple[str, str, int, str]] = field(default_factory=list)
    pr_listings: int = 0

    async def list_issue_index_entries(
        self, repo: str, *, state: str = "all", since: str | None = None, page: int = 1, per_page: int = 100
    ) -> list[IssueIndexEntry]:
        assert state == "open"
        return self.entries[(page - 1) * per_page : page * per_page]

    async def get_repo(self, repo: str) -> RepoInfo:
        return RepoInfo(full_name=repo, default_branch="main", clone_url=f"https://x/{repo}.git", private=False)

    # No per-item getters on purpose: the sweep must not fetch issues or PRs one by one.
    async def list_open_pull_requests(self, repo: str) -> list[PullRequestInfo]:
        self.pr_listings += 1
        return [
            PullRequestInfo(
                repo=repo,
                number=e.number,
                html_url="",
                head_ref=f"topic-{e.number}",
                base_ref="main",
                state="open",
                author=self.pr_authors.get(e.number, "alice"),
                head_repo=repo,
                draft=e.number in self.drafts,
            )
            for e in self.entries
            if e.is_pull_request and e.number not in self.closed_prs
        ]

    async def add_reaction(self, repo: str, *, subject: str, subject_id: int, content: str) -> None:
        self.reactions.append((repo, subject, subject_id, content))


def _backlog(db: Database) -> _FakeGitHub:
    db.upsert_issue(key=issue_key(REPO, 3), repo=REPO, number=3, state="fixing")
    db.log_tool_call(issue_key=issue_key(REPO, 6), tool="submit_pr_review", args={})
    return _FakeGitHub(
        entries=[
            _entry(5, pr=True),
            _entry(1),
            _entry(2, labels=("Triaged",)),
            _entry(3),
            _entry(4, pr=True),
            _entry(6, pr=True),
            _entry(7, pr=True),
            _entry(8, pr=True),
        ],
        pr_authors={7: "dependabot[bot]"},
        drafts={4},
        closed_prs={8},
    )


async def test_sweep_queues_only_untouched_items_and_reacts_once(settings: Settings, db: Database) -> None:
    github = _backlog(db)

    items = await sweep_backlog(settings=settings, db=db, github=github, repo=REPO)

    assert [(i.number, i.queued, i.reason) for i in items] == [
        (1, True, "triage_issue"),
        (2, False, "already triaged"),
        (3, False, "already handled"),
        (4, False, "draft PR"),
        (5, True, "review_pr"),
        (6, False, "already reviewed"),
        (7, False, "bot-authored PR"),
        (8, False, "PR not open"),
    ]
    assert {db.get_event(f"backlog-octo__widget-{n}").state for n in (1, 5)} == {"queued"}
    assert github.reactions == [(REPO, "issue", 1, "eyes"), (REPO, "issue", 5, "eyes")]
    assert github.pr_listings == 1

    again = await sweep_backlog(settings=settings, db=db, github=github, repo=REPO)

    assert [(i.number, i.reason) for i in again if i.number in (1, 5)] == [(1, "already queued"), (5, "already queued")]
    assert len(github.reactions) == 2


def _index(db: Database, *numbers: int, created_at: str = "2026-01-01T00:00:00Z", pr: bool = False) -> None:
    for n in numbers:
        db.upsert_issue_index(replace(_entry(n, pr=pr), created_at=created_at))


def _opened(db: Database, number: int, *, state: str = "done") -> None:
    db.record_event(
        delivery_id=f"hook-{number}",
        event_type="issues",
        repo=REPO,
        issue_key=f"Octo/Widget#{number}",
        payload={"action": "opened"},
        state=state,  # type: ignore[arg-type]
    )


async def test_recover_missed_queues_each_gap_once(settings: Settings, db: Database) -> None:
    github = _FakeGitHub(entries=[_entry(n) for n in (1, 11, 12, 13, 15)] + [_entry(14, pr=True)])
    db.set_issue_index_watermark(REPO, "2026-01-01T00:00:00Z")
    _index(db, 1, 10)

    await recover_missed(settings=settings, db=db, github=github, repo=REPO)
    assert github.pr_listings == 0  # first scan: older items are the backlog's

    _index(db, 11, 12, 13)
    _index(db, 14, pr=True)
    _index(db, 15, created_at="2999-01-01T00:00:00Z")  # its delivery may still arrive
    _opened(db, 11)
    _opened(db, 13, state="skipped")
    await recover_missed(settings=settings, db=db, github=github, repo=REPO)

    queued = {n for n in range(1, 16) if db.get_event(f"backlog-octo__widget-{n}") is not None}
    assert queued == {12, 14}

    db.mark_event("backlog-octo__widget-12", "failed")
    await recover_missed(settings=settings, db=db, github=github, repo=REPO)
    assert db.get_event("backlog-octo__widget-12").state == "failed"
    assert github.pr_listings == 1


@pytest.mark.parametrize("change", [{"draft": True}, {"user": {"login": "roboomp", "type": "Bot"}}])
def test_delivery_of_a_skipped_pr_counts_as_arrived(settings: Settings, db: Database, change: dict) -> None:
    db.set_issue_index_watermark(REPO, "2026-01-01T00:00:00Z")
    db.set_scanned_number(REPO, 1)
    _index(db, 2, pr=True)
    pr = {"number": 2, "state": "open", "user": {"login": "alice", "type": "User"}, **change}
    payload = {"action": "opened", "pull_request": pr, "repository": {"full_name": REPO}}
    decision = route_with_policy("pull_request", payload, settings)
    assert not decision.should_queue

    db.record_event(
        delivery_id="hook",
        event_type="pull_request",
        repo=decision.repo,
        issue_key=decision.issue_key,
        payload=payload,
        state="skipped",
    )

    assert db.missed_numbers(REPO, created_before="2026-06-01T00:00:00Z") == (2, [])


async def test_recover_missed_checks_again_after_a_forge_error(settings: Settings, db: Database) -> None:
    github = _FakeGitHub(entries=[_entry(2)])
    db.set_issue_index_watermark(REPO, "2026-01-01T00:00:00Z")
    _index(db, 1)
    await recover_missed(settings=settings, db=db, github=github, repo=REPO)
    _index(db, 2)

    async def down(repo: str) -> RepoInfo:
        raise GitHubError(502, "bad gateway")

    working, github.get_repo = github.get_repo, down  # type: ignore[method-assign]
    with pytest.raises(GitHubError):
        await recover_missed(settings=settings, db=db, github=github, repo=REPO)
    github.get_repo = working  # type: ignore[method-assign]
    await recover_missed(settings=settings, db=db, github=github, repo=REPO)

    assert db.get_event("backlog-octo__widget-2").state == "queued"


async def test_dry_run_writes_nothing(settings: Settings, db: Database) -> None:
    github = _backlog(db)

    items = await sweep_backlog(settings=settings, db=db, github=github, repo=REPO, dry_run=True)

    assert [i.number for i in items if i.queued] == [1, 5]
    assert db.get_event("backlog-octo__widget-1") is None
    assert github.reactions == []
