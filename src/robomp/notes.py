"""Per-repo institutional-memory notes: retrieval, rendering, staleness pruning, and verdict application.

Notes are stored in `repo_notes` / `repo_notes_fts` (see `robomp.db`) and
surfaced selectively at three points so prompts stay lean:
  1. `review_pr` kickoff: exact path match on the PR's changed files.
  2. `triage_issue` kickoff: exact path mentions in the issue text plus
     high-confidence FTS5 matches (never injecting low-relevance noise).
  3. `search_notes` host tool + one-shot pre-publish advisory in
     `gh_push_branch` / `gh_open_pr` when the diff touches paths with
     unconsulted active notes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from robomp.blame import FixDossier, existing_paths_at_ref
from robomp.db import Database, NoteKind, RepoNoteRow
from robomp.github_client import IssueInfo
from robomp.repo_config import NotesConfig

RetroAction = Literal["create", "update", "reinforce"]

VALID_NOTE_KINDS: frozenset[str] = frozenset({"invariant", "sibling_checklist", "pitfall", "review_lesson"})
VALID_ORIGIN_KINDS: frozenset[str] = frozenset(
    {
        "true_regression",
        "incomplete_prior_fix",
        "roboomp_followup",
        "cross_layer_invariant",
        "mechanism_extension",
        "never_implemented",
        "inconclusive",
    }
)
RECORDABLE_ORIGIN_KINDS: frozenset[str] = frozenset(
    {
        "true_regression",
        "incomplete_prior_fix",
        "roboomp_followup",
        "cross_layer_invariant",
    }
)

_PATH_TOKEN_RE = re.compile(r"(?:^|[\s`\"'(])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)(?::\d+(?:-\d+)?)?(?:$|[\s`\"'),;])")
_TERM_RE = re.compile(r"[A-Za-z0-9_]{3,}")
_ISSUE_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "when",
        "what",
        "where",
        "which",
        "have",
        "does",
        "not",
        "but",
        "are",
        "was",
        "were",
        "been",
        "being",
        "into",
        "after",
        "before",
        "about",
        "only",
        "also",
        "just",
        "then",
        "than",
        "should",
        "would",
        "could",
        "issue",
        "error",
        "fails",
        "failed",
        "broken",
        "works",
        "working",
        "expected",
        "actual",
        "repro",
        "steps",
        "version",
    }
)
_MAX_ISSUE_BODY_CHARS = 2000
_MAX_QUERY_TERMS = 16


@dataclass(slots=True, frozen=True)
class RetroVerdict:
    """Structured Stage-2 synthesis decision for one `FixDossier`."""

    origin_kind: str
    should_record: bool
    summary: str
    action: RetroAction | None = None
    target_note_id: int | None = None
    kind: NoteKind | None = None
    title: str = ""
    body: str = ""
    paths: tuple[str, ...] = ()
    symbols: tuple[str, ...] = ()


def extract_paths_from_text(text: str, *, limit: int = 12) -> tuple[str, ...]:
    """Extract plausible repo-relative file paths cited in an issue title or body."""
    out: list[str] = []
    seen: set[str] = set()
    for match in _PATH_TOKEN_RE.finditer(text):
        raw = match.group(1).strip().strip(".,;:")
        if "://" in raw or raw.startswith(("http/", "https/")):
            continue
        # Require at least one path separator and avoid version strings like `1/2`.
        if "/" not in raw or all(seg.isdigit() for seg in raw.split("/")):
            continue
        if raw not in seen:
            seen.add(raw)
            out.append(raw)
            if len(out) >= limit:
                break
    return tuple(out)


def _extract_query_terms(text: str) -> tuple[str, ...]:
    terms: list[str] = []
    seen: set[str] = set()
    for raw in _TERM_RE.findall(text.lower()):
        if raw in _ISSUE_STOPWORDS or raw.isdigit():
            continue
        if raw not in seen:
            seen.add(raw)
            terms.append(raw)
            if len(terms) >= _MAX_QUERY_TERMS:
                break
    return tuple(terms)


def _note_term_overlap(note: RepoNoteRow, query_terms: set[str]) -> tuple[int, bool]:
    """Count distinct query terms appearing in `note`, plus whether a distinctive title/symbol matched."""
    note_text = f"{note.title}\n{note.body}\n{' '.join(note.paths)}\n{' '.join(note.symbols)}".lower()
    note_terms = set(_TERM_RE.findall(note_text))
    overlap = len(query_terms & note_terms)
    header_terms = set(_TERM_RE.findall(f"{note.title}\n{' '.join(note.symbols)}".lower()))
    strong_header_hit = any(len(t) >= 5 and t in header_terms for t in query_terms)
    return overlap, strong_header_hit


def relevant_notes_for_paths(
    db: Database,
    repo: str,
    paths: Iterable[str],
    *,
    limit: int = 5,
) -> list[RepoNoteRow]:
    """Return active notes whose declared paths overlap `paths`."""
    if limit <= 0:
        return []
    return db.notes_for_paths(repo, paths, status="active", limit=limit)


def relevant_notes_for_issue(
    db: Database,
    issue: IssueInfo,
    *,
    limit: int = 5,
) -> list[RepoNoteRow]:
    """Return high-confidence active notes relevant to `issue` for Turn-0 kickoff injection.

    Combines exact path matches cited in the issue text with conservatively
    filtered FTS5 matches (requiring either >=2 overlapping query terms or a
    distinctive title/symbol hit) so unrelated issues receive nothing.
    """
    if limit <= 0:
        return []
    snippet = f"{issue.title}\n{issue.body[:_MAX_ISSUE_BODY_CHARS]}"
    picked: list[RepoNoteRow] = []
    seen_ids: set[int] = set()

    cited_paths = extract_paths_from_text(snippet)
    if cited_paths:
        for note in db.notes_for_paths(issue.repo, cited_paths, status="active", limit=limit):
            if note.id not in seen_ids:
                seen_ids.add(note.id)
                picked.append(note)

    remaining = limit - len(picked)
    if remaining > 0:
        terms = _extract_query_terms(snippet)
        term_set = set(terms)
        if terms:
            scored = db.search_repo_notes_scored(issue.repo, keywords=terms, status="active", limit=limit * 2)
            for note, _rank in scored:
                if note.id in seen_ids:
                    continue
                overlap, strong_header_hit = _note_term_overlap(note, term_set)
                if overlap >= 2 or strong_header_hit:
                    seen_ids.add(note.id)
                    picked.append(note)
                    if len(picked) >= limit:
                        break

    return picked[:limit]


def render_notes_markdown(notes: Sequence[RepoNoteRow], *, header: str | None = None) -> str:
    """Format notes compactly for prompt injection, tool output, or pre-push advisories."""
    if not notes:
        return ""
    lines: list[str] = []
    if header:
        lines.append(header)
        lines.append("")
    for note in notes:
        paths = ", ".join(f"`{p}`" for p in note.paths[:5]) if note.paths else "`repo-wide`"
        meta_bits = [note.kind]
        if note.reinforcements > 1:
            meta_bits.append(f"x{note.reinforcements}")
        if note.fix_sha:
            meta_bits.append(f"fix `{note.fix_sha[:10]}`")
        lines.append(f"- **[Note #{note.id} · {', '.join(meta_bits)}] {note.title}** ({paths})")
        for body_line in note.body.strip().splitlines():
            lines.append(f"  {body_line.rstrip()}")
    return "\n".join(lines)


def prune_stale_notes(
    repo_dir: Path,
    db: Database,
    repo: str,
    *,
    default_branch: str = "main",
    ref: str | None = None,
) -> list[int]:
    """Mark active notes whose declared paths no longer exist at `ref` as `stale`."""
    target_ref = ref or f"origin/{default_branch}"
    active = db.list_repo_notes(repo, status="active", limit=1000)
    all_paths: set[str] = set()
    path_scoped: list[RepoNoteRow] = []
    for note in active:
        if note.paths:
            path_scoped.append(note)
            all_paths.update(note.paths)
    if not path_scoped:
        return []
    present = existing_paths_at_ref(repo_dir, target_ref, all_paths)
    if not present:
        # Guard against an invalid/unfetched ref accidentally marking every note stale.
        from robomp.blame import resolve_ref_sha

        if resolve_ref_sha(repo_dir, target_ref) is None:
            return []
    pruned: list[int] = []
    for note in path_scoped:
        if not any(p in present for p in note.paths):
            if db.set_repo_note_status(note.id, "stale"):
                pruned.append(note.id)
    return pruned


def apply_retro_verdict(
    db: Database,
    dossier: FixDossier,
    verdict: RetroVerdict,
    *,
    config: NotesConfig | None = None,
) -> tuple[int | None, list[int]]:
    """Persist a Stage-2 `RetroVerdict` into `repo_notes` + `retro_runs` and enforce note caps.

    Returns `(recorded_note_id, archived_cap_ids)`.
    """
    cfg = config or NotesConfig()
    top_culprit = dossier.culprits[0] if dossier.culprits else None
    related_prs: list[int] = []
    if dossier.merged_pr_number is not None:
        related_prs.append(dossier.merged_pr_number)
    related_prs.extend(dossier.follows_prs)
    related_prs.extend(dossier.closing_issues)
    related_prs.extend(pr.number for pr in dossier.superseded_roboomp_prs)

    recorded_id: int | None = None
    archived: list[int] = []

    if verdict.should_record and verdict.origin_kind in RECORDABLE_ORIGIN_KINDS:
        action = verdict.action or "create"
        effective_paths = verdict.paths or dossier.code_files[:6]
        if action in ("update", "reinforce") and verdict.target_note_id is not None:
            existing = db.get_repo_note(verdict.target_note_id)
            if existing is not None and existing.repo.lower() == dossier.repo.lower():
                merged_paths = tuple(dict.fromkeys([*existing.paths, *effective_paths]))
                merged_symbols = tuple(dict.fromkeys([*existing.symbols, *verdict.symbols]))
                updated = db.update_repo_note(
                    existing.id,
                    kind=verdict.kind or existing.kind,
                    status="active",
                    title=verdict.title if (action == "update" and verdict.title.strip()) else existing.title,
                    body=verdict.body if (action == "update" and verdict.body.strip()) else existing.body,
                    paths=merged_paths,
                    symbols=merged_symbols,
                    fix_sha=dossier.fix_sha,
                    culprit_sha=top_culprit.sha if top_culprit else existing.culprit_sha,
                    add_related_prs=related_prs,
                    increment_reinforcements=True,
                )
                if updated is not None:
                    recorded_id = updated.id
        if recorded_id is None and verdict.title.strip() and verdict.body.strip():
            kind: NoteKind = verdict.kind if verdict.kind in VALID_NOTE_KINDS else "invariant"  # type: ignore[assignment]
            created = db.create_repo_note(
                repo=dossier.repo,
                kind=kind,
                title=verdict.title[:160],
                body=verdict.body[:1200],
                paths=effective_paths,
                symbols=verdict.symbols,
                origin_kind=verdict.origin_kind,
                fix_sha=dossier.fix_sha,
                culprit_sha=top_culprit.sha if top_culprit else None,
                related_prs=related_prs,
            )
            recorded_id = created.id
        if recorded_id is not None:
            archived = db.enforce_note_caps(
                dossier.repo,
                max_per_file=cfg.max_notes_per_file,
                max_per_dir=cfg.max_notes_per_dir,
            )

    db.record_retro_run(
        repo=dossier.repo,
        fix_sha=dossier.fix_sha,
        fix_subject=dossier.fix_subject,
        culprit_sha=top_culprit.sha if top_culprit else None,
        culprit_subject=top_culprit.subject if top_culprit else None,
        culprit_author=top_culprit.author if top_culprit else None,
        trigger_reason=dossier.trigger_reason or "manual",
        origin_kind=verdict.origin_kind,
        recorded_note_id=recorded_id,
        summary=verdict.summary[:600],
    )
    return recorded_id, archived


__all__ = [
    "RECORDABLE_ORIGIN_KINDS",
    "RetroAction",
    "RetroVerdict",
    "VALID_NOTE_KINDS",
    "VALID_ORIGIN_KINDS",
    "apply_retro_verdict",
    "extract_paths_from_text",
    "prune_stale_notes",
    "relevant_notes_for_issue",
    "relevant_notes_for_paths",
    "render_notes_markdown",
]
