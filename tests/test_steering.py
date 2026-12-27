"""Who may send the bot back to its own open pull request, from the webhook to the prompt."""

from __future__ import annotations

import json
from collections.abc import Iterator
from itertools import count
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from robomp import persona
from robomp.config import Settings
from robomp.db import Database, close_database
from robomp.server import create_app
from robomp.steering import Speaker
from robomp.worker import ThreadMessage
from tests.paused_pool import PausedPoolFactory
from tests.test_server import _signed_headers

_REPO = "octo/widget"
_THREADS = ("pull request", "review", "issue")


class _Hooks:
    """Sends comments the way GitHub does. Alice opened issues 7 and 8; the bot's PRs for them are 12 and 13."""

    def __init__(self, client: TestClient, db: Database) -> None:
        self.db = db
        self._client = client
        self._ids = count()

    def _send(self, event: str, payload: dict[str, object]) -> str:
        delivery = f"d-{next(self._ids)}"
        body = json.dumps(payload | {"repository": {"full_name": _REPO}}).encode()
        headers = _signed_headers("test-webhook-secret", body, event=event, delivery=delivery)
        assert self._client.post("/webhook/github", content=body, headers=headers).status_code == 202
        return delivery

    def opened(self, issue: int, pull_request: int) -> None:
        opened = {"number": issue, "user": {"login": "Alice"}, "author_association": "NONE"}
        self._send("issues", {"action": "opened", "issue": opened})
        self.db.upsert_issue(
            key=f"{_REPO}#{issue}", repo=_REPO, number=issue, state="opened", branch="farm/a/b", pr_number=pull_request
        )

    def comment(self, user: str, thread: str, *, issue: int = 7, association: str = "NONE") -> tuple[str, dict | None]:
        """The event's state and what the agent will be told about its author."""
        comment = {"id": 1, "user": {"login": user}, "author_association": association, "body": "use a set here"}
        pull_request = {"number": issue + 5, "user": {"login": "robomp-bot"}}
        if thread == "review":
            event, about = "pull_request_review_comment", {"pull_request": pull_request}
        elif thread == "pull request":
            event, about = "issue_comment", {"issue": pull_request | {"pull_request": {}}}
        else:
            event, about = "issue_comment", {"issue": {"number": issue, "user": {"login": "Alice"}}}
        row = self.db.get_event(self._send(event, {"action": "created", "comment": comment} | about))
        assert row is not None
        return row.state, row.payload.get("_robomp_speaker")


@pytest.fixture
def hooks(env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Iterator[_Hooks]:
    monkeypatch.setenv("ROBOMP_RATE_LIMIT_DEFAULT", "100")  # the hourly limit is not what is tested here
    settings = Settings()  # type: ignore[call-arg]
    settings.ensure_paths()
    app = create_app(settings, pool_factory=PausedPoolFactory())
    with TestClient(app) as client:
        hooks = _Hooks(client, app.state.bag["db"])
        hooks.opened(7, 12)
        hooks.opened(8, 13)
        yield hooks
    close_database()


@pytest.mark.parametrize("thread", _THREADS)
def test_strangers_cannot_steer_an_open_pull_request(hooks: _Hooks, thread: str) -> None:
    assert hooks.comment("mallory", thread)[0] == "skipped"
    # A merged PR elsewhere makes someone a contributor, not a maintainer.
    assert hooks.comment("mallory", thread, association="CONTRIBUTOR")[0] == "skipped"
    assert hooks.comment("alice", thread)[0] == "queued"
    assert hooks.comment("carol", thread, association="COLLABORATOR")[0] == "queued"


def test_the_author_has_one_budget_per_pull_request_for_all_its_threads(hooks: _Hooks) -> None:
    for request, thread in enumerate(_THREADS, start=1):
        assert hooks.comment("alice", thread) == ("queued", {"role": "author", "request": request, "cap": 3})

    for thread in _THREADS:
        assert hooks.comment("alice", thread)[0] == "skipped"
    # Neither another pull request nor a maintainer pays for that.
    assert hooks.comment("alice", "review", issue=8) == ("queued", {"role": "author", "request": 1, "cap": 3})
    for _ in range(5):
        state, speaker = hooks.comment("carol", "review", association="MEMBER")
        assert (state, speaker) == ("queued", {"role": "maintainer", "request": 0, "cap": None})


def test_anyone_can_still_add_to_an_issue_without_a_pull_request(hooks: _Hooks) -> None:
    hooks.db.upsert_issue(key=f"{_REPO}#9", repo=_REPO, number=9, state="reproducing")
    state, speaker = hooks.comment("mallory", "issue", issue=9)
    assert state == "queued"
    assert speaker == {"role": "other", "request": 0, "cap": None}


def test_a_merged_pull_request_answers_comments_but_takes_no_review_requests(hooks: _Hooks) -> None:
    hooks.db.set_issue_state(f"{_REPO}#7", "merged")
    assert hooks.comment("mallory", "pull request")[0] == "queued"
    assert hooks.comment("mallory", "review")[0] == "skipped"


def test_a_budget_of_zero_leaves_steering_to_maintainers(env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOMP_RATE_LIMIT_PR_REQUESTS", "0")
    settings = Settings()  # type: ignore[call-arg]
    settings.ensure_paths()
    app = create_app(settings, pool_factory=PausedPoolFactory())
    with TestClient(app) as client:
        hooks = _Hooks(client, app.state.bag["db"])
        hooks.opened(7, 12)
        assert hooks.comment("alice", "review")[0] == "skipped"
        assert hooks.comment("carol", "review", association="OWNER")[0] == "queued"
    close_database()


@pytest.mark.parametrize(("request_number", "last"), [(2, False), (3, True)])
def test_the_agent_knows_whose_word_it_reads(request_number: int, last: bool) -> None:
    speaker = Speaker("author", request=request_number, cap=3)
    repo = SimpleNamespace(full_name=_REPO, default_branch="main")
    workspace = SimpleNamespace(branch="farm/a/b")
    review = persona.followup_review(
        repo=repo,
        workspace=workspace,
        pr_number=12,
        comment_author="alice",
        comment_body="use a set here",
        comment_path="a.py",
        comment_line_range=":L1",
        speaker=speaker,
    )
    comment = persona.followup_comment(
        repo=repo,
        issue=SimpleNamespace(number=7, author="Alice", title="t", is_pull_request=False),
        comment=SimpleNamespace(author="alice", body="use a set here", created_at="2026-05-01"),
        workspace=workspace,
        pr_status="PR #12 is open",
        pr_number=12,
        thread=tuple(ThreadMessage("comment", login, "hi", "2026-04-01") for login in ("Alice", "can1357", "mallory")),
        speaker=speaker,
        maintainers=frozenset({"can1357"}),
    )
    for prompt in (review, comment):
        assert f"@alice (issue's author, request {request_number} of 3" in prompt
        assert ("further changes need a maintainer" in prompt) is last
    assert "@Alice (issue's author) — comment" in comment
    assert "@can1357 (maintainer) — comment" in comment
    assert "@mallory — comment" in comment
