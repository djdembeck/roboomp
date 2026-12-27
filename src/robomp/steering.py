"""Who may send the bot back to work on its own open pull request.

Maintainers and configured reviewer bots always may. The author of the issue
behind it may too, a limited number of times (`[rate_limit] pr_requests`).
Everyone else's comments stay in the thread for those two to pick up, but start
no run. This holds for the pull request and for the issue it came from.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from robomp.config import Settings
from robomp.db import FINALIZED_STATES, Database, IssueRow
from robomp.github_events import RouteDecision, is_maintainer

Role = Literal["maintainer", "reviewer", "author", "other"]

_FOLLOW_UPS = frozenset({"handle_comment", "handle_pr_conversation", "handle_review"})


@dataclass(slots=True, frozen=True)
class Speaker:
    """Who wrote a follow-up, stored with the event so that the agent knows whose word it reads."""

    role: Role = "other"
    request: int = 0
    """Which of the author's requests on the open pull request this is; 0 if none is open."""
    cap: int | None = None

    @property
    def standing(self) -> str:
        """The label the prompts show next to the login."""
        if self.role == "author" and self.request and self.cap is not None:
            return f"issue's author, request {self.request} of {self.cap}"
        return {
            "maintainer": "maintainer",
            "reviewer": "reviewer bot",
            "author": "issue's author",
            "other": "neither maintainer nor issue's author",
        }[self.role]

    @property
    def last_request(self) -> bool:
        return self.cap is not None and self.request >= self.cap


@dataclass(slots=True, frozen=True)
class FollowUp:
    """A comment that would resume the bot's work on an issue."""

    role: Role
    pull_request: int | None
    """The bot's open pull request this comment could change, if there is one."""

    @property
    def refused(self) -> bool:
        return self.role == "other" and self.pull_request is not None


def follow_up(decision: RouteDecision, payload: Mapping[str, Any], db: Database, settings: Settings) -> FollowUp | None:
    """Classify a routed comment; None for every other event."""
    if decision.task not in _FOLLOW_UPS or decision.repo is None or decision.issue_key is None:
        return None
    row = db.get_issue(decision.issue_key)
    maintainers = settings.maintainers_for_repo(decision.repo)
    role: Role = "other"
    if is_maintainer(decision.submitter, decision.association, maintainers=maintainers):
        role = "maintainer"
    elif decision.directive:
        role = "reviewer"
    elif row is not None and decision.submitter:
        author = db.issue_author(decision.repo, row.number)
        if author is not None and author.lower() == decision.submitter.lower():
            role = "author"
    return FollowUp(role, _open_pull_request(decision, payload, row))


def _open_pull_request(decision: RouteDecision, payload: Mapping[str, Any], row: IssueRow | None) -> int | None:
    if decision.task == "handle_review":
        return payload["pull_request"]["number"]
    # Without live work a comment only gets a canned reply.
    if row is not None and row.state in FINALIZED_STATES:
        return None
    if decision.task == "handle_pr_conversation":
        return payload["issue"]["number"]
    return row.pr_number if row is not None else None
