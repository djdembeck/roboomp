"""Stage 1 deterministic git-blame & regression dossier builder.

Inspects a landed fix commit directly against a local git clone (the shared
`_pool` mirror or any worktree) with zero LLM tokens:

1. Extracts non-test/non-doc code hunks via `git diff -U0 <sha>^1 <sha>`.
2. Runs targeted `git blame -w --porcelain -L` (never `-C`, which stalls on
   large monorepos) on deleted lines, falling back to ±2 insertion-anchor lines
   for purely additive fixes.
3. Detects mega-refactors / `refactor:`/`style:`/`chore:` commits and steps
   back to `<culprit>^1` so mechanical rewrites do not mask the real origin.
4. Cross-links `robomp.sqlite` (`issue_index`, `issues`, `events`) to surface
   `Follows #<roboomp-pr>`, bot-authored culprits, linked issues, and recently
   closed-unmerged roboomp PRs superseded by a human fix.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from robomp.db import Database, RepoNoteRow
from robomp.git_ops import _slot_subprocess_kwargs, git_env, pool_run_kwargs
from robomp.repo_config import NotesConfig

_GIT_TIMEOUT_SECONDS = 30.0
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_FIX_SUBJECT_RE = re.compile(
    r"(?:^|:\s*)(?:fix(?:\([^)]*\))?:|revert\b)",
    re.IGNORECASE,
)
_REFACTOR_PREFIX_RE = re.compile(r"^(?:refactor|style|chore|format|lint)(?:\([^)]*\))?:", re.IGNORECASE)
_FOLLOWS_PR_RE = re.compile(r"\b(?:follows|follow-?up\s+to|after|supersedes|replaces)\s+#(\d+)\b", re.IGNORECASE)
_CLOSING_ISSUE_RE = re.compile(r"\b(?:fixes|closes|resolves)\s+#(\d+)\b", re.IGNORECASE)
_MERGE_PR_RE = re.compile(r"\bMerge\s+(?:pull request|PR)\s+#(\d+)\b", re.IGNORECASE)
_MERGE_PREFIX_RE = re.compile(r"^merge\s+(?:pull\s+request|pr)\s+#\d+(?:\s+from\s+\S+)?:?\s*", re.IGNORECASE)
_CONVENTIONAL_PREFIX_RE = re.compile(r"^[a-z]+(?:\([^)]*\))?!?:\s*", re.IGNORECASE)
_BACKTICK_ID_RE = re.compile(r"`([A-Za-z_$][A-Za-z0-9_.$-]{2,64})`")
_GENERIC_IDENTIFIERS = frozenset(
    {
        "omp",
        "git",
        "bun",
        "npm",
        "node",
        "cargo",
        "rustc",
        "pytest",
        "python",
        "bash",
        "zsh",
        "true",
        "false",
        "null",
        "none",
        "undefined",
        "main",
        "master",
        "head",
        "origin",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9_]{4,}")
_STOPWORDS = frozenset(
    {
        "this",
        "that",
        "with",
        "from",
        "when",
        "only",
        "into",
        "after",
        "before",
        "does",
        "have",
        "been",
        "more",
        "some",
        "them",
        "they",
        "were",
        "will",
        "also",
        "make",
        "made",
        "keep",
        "kept",
        "stop",
        "still",
        "same",
        "file",
        "files",
        "code",
        "test",
        "tests",
        "merge",
        "main",
    }
)


@dataclass(slots=True, frozen=True)
class FileHunk:
    """Line-level change summary for one code file in a fix commit."""

    path: str
    deleted_lines: tuple[int, ...]
    anchor_lines: tuple[int, ...]
    added_count: int


@dataclass(slots=True, frozen=True)
class BlamedCommit:
    """One blamed origin commit with metadata, overlapping diff, and optional pre-refactor ancestor."""

    sha: str
    author: str
    email: str
    timestamp: int
    age_days: float
    subject: str
    body: str
    lines_blamed: int
    files_changed: int
    is_roboomp: bool
    is_prior_fix: bool
    is_refactor_like: bool
    diff_excerpt: str
    stepped_back_from: str | None = None


@dataclass(slots=True, frozen=True)
class SupersededPrEvidence:
    """A closed-unmerged bot PR that a later landed fix likely superseded."""

    number: int
    title: str
    updated_at: str
    comments: tuple[tuple[str, str], ...]


@dataclass(slots=True, frozen=True)
class FixDossier:
    """Deterministic Stage-1 evidence package for one landed fix commit."""

    repo: str
    fix_sha: str
    fix_author: str
    fix_email: str
    fix_timestamp: int
    fix_subject: str
    fix_body: str
    fix_is_roboomp: bool
    code_files: tuple[str, ...]
    purely_additive: bool
    blamed_via_anchor: bool
    culprits: tuple[BlamedCommit, ...]
    masked_refactors: tuple[str, ...]
    follows_prs: tuple[int, ...]
    follows_roboomp_prs: tuple[tuple[int, str], ...]
    closing_issues: tuple[int, ...]
    merged_pr_number: int | None
    linked_issue_summary: str | None
    superseded_roboomp_prs: tuple[SupersededPrEvidence, ...]
    hotspot_recent_fixes: int
    fix_diff_excerpt: str
    trigger_reason: str | None


def _run_git(
    repo_dir: Path, args: Sequence[str], *, timeout: float = _GIT_TIMEOUT_SECONDS, slot_uid: int | None = None
) -> subprocess.CompletedProcess[str]:
    """Run git in the clone pool as its user, or in a checkout as `slot_uid`."""
    in_checkout = {"env": git_env(repo_dir), **_slot_subprocess_kwargs(slot_uid)}
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        **(in_checkout if slot_uid is not None else pool_run_kwargs(repo_dir)),
    )


def is_non_code_path(path: str) -> bool:
    """Return whether `path` is tests, docs, changelogs, lockfiles, or snapshots."""
    norm = path.strip().replace("\\", "/").lower()
    if not norm:
        return True
    name = norm.rsplit("/", 1)[-1]
    if (
        norm.startswith(("test/", "tests/", "__tests__/", "docs/", "doc/"))
        or "/test/" in norm
        or "/tests/" in norm
        or "/__tests__/" in norm
        or "/fixtures/" in norm
        or ".test." in name
        or ".spec." in name
        or name.endswith(("_test.go", "_test.rs", "_test.py", ".md", ".mdx", ".rst", ".txt", ".snap", ".lock"))
        or name in ("tests.rs", "changelog", "changelog.md", "package-lock.json", "bun.lock", "uv.lock", "cargo.lock")
        or "changelog" in name
    ):
        return True
    return False


def is_fix_commit(subject: str) -> bool:
    """Whether a commit subject describes a bug fix or revert worth inspecting."""
    return bool(_FIX_SUBJECT_RE.search(subject.strip()))


def is_refactor_subject(subject: str) -> bool:
    return bool(_REFACTOR_PREFIX_RE.match(subject.strip()))


def extract_follows_prs(text: str) -> tuple[int, ...]:
    return tuple(dict.fromkeys(int(m) for m in _FOLLOWS_PR_RE.findall(text)))


def extract_closing_issues(text: str) -> tuple[int, ...]:
    return tuple(dict.fromkeys(int(m) for m in _CLOSING_ISSUE_RE.findall(text)))


def extract_merged_pr_number(subject: str) -> int | None:
    match = _MERGE_PR_RE.search(subject)
    return int(match.group(1)) if match else None


def _author_matches_bot(author: str, email: str, bot_login: str) -> bool:
    bot = bot_login.strip().lower().removeprefix("@").removesuffix("[bot]")
    if not bot:
        return False
    return bot in author.strip().lower() or bot in email.strip().lower()


def _commit_meta(repo_dir: Path, sha: str) -> tuple[str, str, str, int, str, str] | None:
    proc = _run_git(repo_dir, ["show", "-s", "--format=%H%x1f%an%x1f%ae%x1f%ct%x1f%s%x1f%b", sha])
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    parts = proc.stdout.rstrip("\n").split("\x1f", 5)
    if len(parts) < 5:
        return None
    full_sha, author, email, raw_ts, subject = parts[:5]
    body = parts[5].strip() if len(parts) > 5 else ""
    try:
        ts = int(raw_ts.strip())
    except ValueError:
        ts = 0
    return full_sha.strip(), author.strip(), email.strip(), ts, subject.strip(), body


def _commit_has_parent(repo_dir: Path, sha: str) -> bool:
    proc = _run_git(repo_dir, ["rev-parse", "--verify", "--quiet", f"{sha}^1"])
    return proc.returncode == 0


def _commit_files_changed(repo_dir: Path, sha: str) -> int:
    proc = _run_git(repo_dir, ["diff-tree", "--no-commit-id", "--name-only", "-r", "-m", "--first-parent", sha])
    if proc.returncode != 0:
        return 0
    return len([line for line in proc.stdout.splitlines() if line.strip()])


def _file_exists_at(repo_dir: Path, rev: str, path: str) -> bool:
    proc = _run_git(repo_dir, ["cat-file", "-e", f"{rev}:{path}"])
    return proc.returncode == 0


def extract_code_hunks(repo_dir: Path, fix_sha: str) -> list[FileHunk]:
    """Return non-test/non-doc file hunks relative to `<fix_sha>^1`."""
    if not _commit_has_parent(repo_dir, fix_sha):
        return []
    proc = _run_git(repo_dir, ["diff", "-U0", f"{fix_sha}^1", fix_sha, "--"])
    if proc.returncode != 0:
        return []
    per_file: dict[str, tuple[set[int], set[int], int]] = {}
    cur_file: str | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("diff --git "):
            cur_file = None
        elif line.startswith("--- a/"):
            candidate = line[6:].strip()
            cur_file = None if is_non_code_path(candidate) else candidate
            if cur_file is not None and cur_file not in per_file:
                per_file[cur_file] = (set(), set(), 0)
        elif line.startswith(("--- /dev/null", "Binary files ")):
            if cur_file is not None:
                per_file.pop(cur_file, None)
            cur_file = None
        elif cur_file is not None and line.startswith("@@ "):
            m = _HUNK_RE.match(line)
            if not m:
                continue
            old_start = int(m.group(1))
            old_cnt = int(m.group(2)) if m.group(2) is not None else 1
            new_cnt = int(m.group(4)) if m.group(4) is not None else 1
            dels, anchors, added = per_file[cur_file]
            if old_cnt > 0:
                for ln in range(old_start, old_start + old_cnt):
                    dels.add(ln)
            elif old_start > 0:
                for ln in range(max(1, old_start - 1), old_start + 2):
                    anchors.add(ln)
            per_file[cur_file] = (dels, anchors, added + new_cnt)
    return [
        FileHunk(
            path=path,
            deleted_lines=tuple(sorted(dels)),
            anchor_lines=tuple(sorted(anchors)),
            added_count=added,
        )
        for path, (dels, anchors, added) in per_file.items()
        if dels or anchors or added > 0
    ]


def _coalesce_line_ranges(lines: Sequence[int], *, max_ranges: int = 8) -> list[tuple[int, int]]:
    if not lines:
        return []
    ordered = sorted({ln for ln in lines if ln > 0})
    if not ordered:
        return []
    ranges: list[tuple[int, int]] = []
    start = end = ordered[0]
    for ln in ordered[1:]:
        if ln <= end + 2:
            end = ln
        else:
            ranges.append((start, end))
            start = end = ln
    ranges.append((start, end))
    return ranges[:max_ranges]


def _blame_ranges(
    repo_dir: Path,
    rev: str,
    path: str,
    ranges: Sequence[tuple[int, int]],
) -> Counter[str]:
    """Run targeted `git blame -w --porcelain -L` on `path` at `rev`."""
    if not ranges:
        return Counter()
    # Clamp range ends against actual line count at `rev` so ±1 insertion anchors
    # at EOF never fail `git blame -L`.
    show = _run_git(repo_dir, ["show", f"{rev}:{path}"])
    if show.returncode != 0:
        return Counter()
    max_line = max(1, len(show.stdout.splitlines()))
    args = ["blame", "-w", "--porcelain", rev]
    added_any = False
    for start, end in ranges:
        s = max(1, min(start, max_line))
        e = max(s, min(end, max_line))
        args.extend(["-L", f"{s},{e}"])
        added_any = True
    if not added_any:
        return Counter()
    args.extend(["--", path])
    proc = _run_git(repo_dir, args)
    if proc.returncode != 0:
        return Counter()
    counts: Counter[str] = Counter()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and len(parts[0]) == 40 and all(c in "0123456789abcdef" for c in parts[0]):
            counts[parts[0]] += 1
    return counts


def _diff_excerpt(repo_dir: Path, sha: str, paths: Sequence[str], *, max_chars: int) -> str:
    if not _commit_has_parent(repo_dir, sha):
        return ""
    cmd = ["diff", "-U3", f"{sha}^1", sha, "--", *paths] if paths else ["diff", "-U3", f"{sha}^1", sha]
    proc = _run_git(repo_dir, cmd)
    if proc.returncode != 0:
        return ""
    text = proc.stdout.strip()
    if len(text) > max_chars:
        return text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"
    return text


def _count_hotspot_fixes(repo_dir: Path, fix_sha: str, paths: Sequence[str], *, days: int = 30) -> int:
    if not paths or not _commit_has_parent(repo_dir, fix_sha):
        return 0
    proc = _run_git(
        repo_dir,
        [
            "log",
            f"{fix_sha}^1",
            f"--since={days}.days.ago",
            "--first-parent",
            "-n",
            "30",
            "--format=%s",
            "--",
            *paths[:6],
        ],
    )
    if proc.returncode != 0:
        return 0
    return sum(1 for line in proc.stdout.splitlines() if is_fix_commit(line))


def _significant_tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS and not tok.isdigit()}


def _strip_commit_prefix(subject: str) -> str:
    text = _MERGE_PREFIX_RE.sub("", subject.strip())
    return _CONVENTIONAL_PREFIX_RE.sub("", text).strip()


def _has_issue_ref(text: str, number: int) -> bool:
    return bool(re.search(rf"(?<!\d)#{number}(?!\d)", text))


def _code_identifiers(text: str) -> set[str]:
    out: set[str] = set()
    for match in _BACKTICK_ID_RE.finditer(text):
        ident = match.group(1)
        if "/" in ident or ident.lower() in _GENERIC_IDENTIFIERS:
            continue
        out.add(ident.lower())
    return out


def _path_mentioned(path: str, normalized_text: str) -> bool:
    return bool(re.search(rf"(?<![A-Za-z0-9_./-]){re.escape(path)}(?![A-Za-z0-9_./-])", normalized_text))


def _find_superseded_roboomp_prs(
    db: Database,
    repo: str,
    *,
    bot_login: str,
    fix_subject: str,
    fix_body: str,
    code_files: Sequence[str],
    closing_issues: Sequence[int],
    fix_timestamp: int,
) -> tuple[SupersededPrEvidence, ...]:
    """Cross-link recently closed-unmerged bot PRs likely superseded by this fix.

    Matches only on high-precision evidence:
    1. Direct link: the unmerged PR tracked one of `closing_issues`, references
       one of `closing_issues` on a word boundary, or is cited by `fix_body`.
    2. Exact code-file overlap in the PR body paired with semantic confirmation
       (>=2 shared non-path subject tokens, or >=1 shared backticked identifier).
    """
    anchor = datetime.fromtimestamp(fix_timestamp, UTC) if fix_timestamp > 0 else datetime.now(UTC)
    since = (anchor - timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
    candidates = db.recent_unmerged_prs_by_author(repo, author=bot_login, since=since, limit=30)
    if not candidates:
        return ()

    closing_set = set(closing_issues)
    fix_ref_text = f"{fix_subject}\n{fix_body}"
    fix_subject_tokens = _significant_tokens(_strip_commit_prefix(fix_subject))
    fix_identifiers = _code_identifiers(fix_ref_text)
    norm_code_files = tuple(p.replace("\\", "/").strip() for p in code_files if p.strip())

    matches: list[SupersededPrEvidence] = []
    for pr in candidates:
        pr_text = f"{pr.title}\n{pr.body[:2500]}"
        origin = db.find_issue_by_pr(repo, pr.number)

        direct_link = bool(
            (origin is not None and origin.number in closing_set)
            or any(_has_issue_ref(pr_text, n) for n in closing_set)
            or _has_issue_ref(fix_ref_text, pr.number)
        )

        semantic_match = False
        if not direct_link and norm_code_files:
            pr_body_norm = pr.body[:2500].replace("\\", "/")
            matched_paths = [p for p in norm_code_files if _path_mentioned(p, pr_body_norm)]
            if matched_paths:
                path_tokens = _significant_tokens(" ".join(matched_paths))
                pr_title_tokens = _significant_tokens(_strip_commit_prefix(pr.title)) - path_tokens
                shared_subject = (fix_subject_tokens - path_tokens) & pr_title_tokens
                shared_ids = fix_identifiers & _code_identifiers(pr_text)
                semantic_match = len(shared_subject) >= 2 or bool(shared_ids)

        if not direct_link and not semantic_match:
            continue

        key = origin.key if origin is not None else f"{repo}#{pr.number}"
        comments = tuple(db.human_comments_for_issue(key, bot_login=bot_login, limit=4))
        matches.append(
            SupersededPrEvidence(
                number=pr.number,
                title=pr.title,
                updated_at=pr.updated_at,
                comments=comments,
            )
        )
        if len(matches) >= 3:
            break
    return tuple(matches)


def select_trigger_reason(
    *,
    follows_roboomp_prs: Sequence[tuple[int, str]],
    culprits: Sequence[BlamedCommit],
    superseded_roboomp_prs: Sequence[SupersededPrEvidence],
    hotspot_recent_fixes: int,
    recent_days_threshold: int,
    trigger_override: str | None = None,
) -> str | None:
    """Decide whether a fix commit merits Stage-2 synthesis and why."""
    if trigger_override is not None:
        return trigger_override
    if follows_roboomp_prs:
        return "roboomp_followup"
    if any(c.is_roboomp for c in culprits):
        return "roboomp_culprit"
    if superseded_roboomp_prs:
        return "superseded_roboomp_pr"
    if culprits and culprits[0].is_prior_fix:
        return "prior_fix"
    if culprits and culprits[0].age_days <= float(recent_days_threshold):
        return "recent_regression"
    if hotspot_recent_fixes >= 2:
        return "hotspot"
    return None


def build_fix_dossier(
    repo_dir: Path,
    repo: str,
    fix_sha: str,
    *,
    db: Database,
    bot_login: str,
    config: NotesConfig | None = None,
    trigger_override: str | None = None,
    max_files: int = 6,
) -> FixDossier | None:
    """Build a complete Stage-1 blame & cross-link dossier for `fix_sha`.

    Returns `None` when the commit cannot be inspected or touches only tests,
    docs, changelogs, or lockfiles.
    """
    cfg = config or NotesConfig()
    meta = _commit_meta(repo_dir, fix_sha)
    if meta is None:
        return None
    full_sha, fix_author, fix_email, fix_ts, fix_subject, fix_body = meta
    hunks = extract_code_hunks(repo_dir, full_sha)
    if not hunks:
        return None
    code_files = tuple(h.path for h in hunks)
    purely_additive = all(not h.deleted_lines for h in hunks)

    # Check if any commit in a merged PR range was authored by the bot.
    branch_authors = _run_git(repo_dir, ["log", f"{full_sha}^1..{full_sha}", "--format=%an%x1f%ae"])
    fix_is_roboomp = _author_matches_bot(fix_author, fix_email, bot_login)
    if not fix_is_roboomp and branch_authors.returncode == 0:
        for line in branch_authors.stdout.splitlines():
            parts = line.split("\x1f", 1)
            if len(parts) == 2 and _author_matches_bot(parts[0], parts[1], bot_login):
                fix_is_roboomp = True
                break

    # Blame deleted lines first; fall back to insertion anchors if purely additive.
    blamed_counts: Counter[str] = Counter()
    blamed_paths: dict[str, list[tuple[str, list[tuple[int, int]]]]] = {}
    blamed_via_anchor = False
    for hunk in hunks[:max_files]:
        if hunk.deleted_lines:
            ranges = _coalesce_line_ranges(hunk.deleted_lines)
            counts = _blame_ranges(repo_dir, f"{full_sha}^1", hunk.path, ranges)
            blamed_counts.update(counts)
            for csha in counts:
                blamed_paths.setdefault(csha, []).append((hunk.path, ranges))
    if not blamed_counts:
        blamed_via_anchor = True
        for hunk in hunks[:max_files]:
            if hunk.anchor_lines:
                ranges = _coalesce_line_ranges(hunk.anchor_lines)
                counts = _blame_ranges(repo_dir, f"{full_sha}^1", hunk.path, ranges)
                blamed_counts.update(counts)
                for csha in counts:
                    blamed_paths.setdefault(csha, []).append((hunk.path, ranges))

    # Build top culprit records, stepping back past mega-refactors/style commits.
    culprits: list[BlamedCommit] = []
    masked_refactors: list[str] = []
    seen_culprits: set[str] = set()

    def _make_culprit(csha: str, line_count: int, *, stepped_from: str | None = None) -> BlamedCommit | None:
        cmeta = _commit_meta(repo_dir, csha)
        if cmeta is None:
            return None
        cf_sha, c_an, c_ae, c_ts, c_sub, c_body = cmeta
        age = max(0.0, (fix_ts - c_ts) / 86400.0) if fix_ts > 0 and c_ts > 0 else 9999.0
        n_files = _commit_files_changed(repo_dir, cf_sha)
        refactor_like = n_files > cfg.refactor_file_threshold or is_refactor_subject(c_sub)
        overlapping = [p for p in code_files if _file_exists_at(repo_dir, cf_sha, p)]
        diff_text = _diff_excerpt(repo_dir, cf_sha, overlapping[:4], max_chars=3000)
        return BlamedCommit(
            sha=cf_sha,
            author=c_an,
            email=c_ae,
            timestamp=c_ts,
            age_days=round(age, 1),
            subject=c_sub,
            body=c_body[:1000],
            lines_blamed=line_count,
            files_changed=n_files,
            is_roboomp=_author_matches_bot(c_an, c_ae, bot_login),
            is_prior_fix=is_fix_commit(c_sub),
            is_refactor_like=refactor_like,
            diff_excerpt=diff_text,
            stepped_back_from=stepped_from,
        )

    for csha, count in blamed_counts.most_common(3):
        if csha in seen_culprits:
            continue
        seen_culprits.add(csha)
        entry = _make_culprit(csha, count)
        if entry is None:
            continue
        culprits.append(entry)
        # Step back up to 2 hops when blame stops at a mega-refactor or style commit.
        if entry.is_refactor_like:
            masked_refactors.append(f"{entry.sha[:10]} ({entry.files_changed} files): {entry.subject}")
            cursor = entry.sha
            for _depth in range(2):
                if not _commit_has_parent(repo_dir, cursor):
                    break
                deeper_counts: Counter[str] = Counter()
                for path, ranges in blamed_paths.get(csha, ())[:3]:
                    if _file_exists_at(repo_dir, f"{cursor}^1", path):
                        deeper_counts.update(_blame_ranges(repo_dir, f"{cursor}^1", path, ranges))
                if not deeper_counts:
                    break
                deeper_sha, deeper_cnt = deeper_counts.most_common(1)[0]
                if deeper_sha in seen_culprits:
                    break
                seen_culprits.add(deeper_sha)
                deeper_entry = _make_culprit(deeper_sha, deeper_cnt, stepped_from=cursor[:10])
                if deeper_entry is None:
                    break
                culprits.append(deeper_entry)
                if not deeper_entry.is_refactor_like:
                    break
                cursor = deeper_entry.sha

    full_msg = f"{fix_subject}\n{fix_body}"
    follows_prs = extract_follows_prs(full_msg)
    closing_issues = extract_closing_issues(full_msg)
    merged_pr = extract_merged_pr_number(fix_subject)

    follows_roboomp: list[tuple[int, str]] = []
    for pr_num in follows_prs:
        indexed = db.get_issue_index_entry(repo, pr_num)
        if indexed is not None and _author_matches_bot(indexed.author, "", bot_login):
            follows_roboomp.append((pr_num, indexed.title))
        else:
            tracked = db.find_issue_by_pr(repo, pr_num)
            if tracked is not None:
                title = indexed.title if indexed is not None else f"tracked bot PR #{pr_num}"
                follows_roboomp.append((pr_num, title))

    linked_issue_summary: str | None = None
    for issue_num in closing_issues[:1]:
        indexed = db.get_issue_index_entry(repo, issue_num)
        if indexed is not None:
            linked_issue_summary = f"#{indexed.number}: {indexed.title}\n{indexed.body[:1000]}".strip()

    superseded = ()
    if not fix_is_roboomp:
        superseded = _find_superseded_roboomp_prs(
            db,
            repo,
            bot_login=bot_login,
            fix_subject=fix_subject,
            fix_body=fix_body,
            code_files=code_files,
            closing_issues=closing_issues,
            fix_timestamp=fix_ts,
        )

    hotspot_fixes = _count_hotspot_fixes(repo_dir, full_sha, code_files)
    fix_diff = _diff_excerpt(repo_dir, full_sha, code_files[:max_files], max_chars=7000)

    trigger = select_trigger_reason(
        follows_roboomp_prs=follows_roboomp,
        culprits=culprits,
        superseded_roboomp_prs=superseded,
        hotspot_recent_fixes=hotspot_fixes,
        recent_days_threshold=cfg.recent_days_threshold,
        trigger_override=trigger_override,
    )

    return FixDossier(
        repo=repo,
        fix_sha=full_sha,
        fix_author=fix_author,
        fix_email=fix_email,
        fix_timestamp=fix_ts,
        fix_subject=fix_subject,
        fix_body=fix_body[:1500],
        fix_is_roboomp=fix_is_roboomp,
        code_files=code_files,
        purely_additive=purely_additive,
        blamed_via_anchor=blamed_via_anchor,
        culprits=tuple(culprits),
        masked_refactors=tuple(masked_refactors),
        follows_prs=follows_prs,
        follows_roboomp_prs=tuple(follows_roboomp),
        closing_issues=closing_issues,
        merged_pr_number=merged_pr,
        linked_issue_summary=linked_issue_summary,
        superseded_roboomp_prs=superseded,
        hotspot_recent_fixes=hotspot_fixes,
        fix_diff_excerpt=fix_diff,
        trigger_reason=trigger,
    )


def render_dossier_markdown(dossier: FixDossier, *, existing_notes: Sequence[RepoNoteRow] = ()) -> str:
    """Render a `FixDossier` + active path-overlapping notes into compact Markdown for Stage 2."""
    fix_date = (
        datetime.fromtimestamp(dossier.fix_timestamp, UTC).strftime("%Y-%m-%d")
        if dossier.fix_timestamp > 0
        else "unknown"
    )
    lines = [
        f"# Fix commit `{dossier.fix_sha[:12]}` on `{dossier.repo}`",
        f"- **Subject:** {dossier.fix_subject}",
        f"- **Author:** {dossier.fix_author} (`{'bot' if dossier.fix_is_roboomp else 'human'}`), **Date:** {fix_date}",
        f"- **Trigger:** `{dossier.trigger_reason or 'none'}` | **Hotspot 30d fixes:** {dossier.hotspot_recent_fixes}",
        f"- **Code files ({len(dossier.code_files)}):** {', '.join(f'`{p}`' for p in dossier.code_files[:10])}",
    ]
    if dossier.purely_additive:
        lines.append(
            "- **Blame caveat:** purely additive fix (0 deleted lines); blame used adjacent insertion anchors."
        )
    if dossier.follows_roboomp_prs:
        joined = "; ".join(f"PR #{n} ({title})" for n, title in dossier.follows_roboomp_prs)
        lines.append(f"- **Follows bot PR:** {joined}")
    if dossier.masked_refactors:
        lines.append(f"- **Refactor step-back:** stepped past {'; '.join(dossier.masked_refactors)}")
    if dossier.fix_body:
        lines.extend(["", "## Commit message body", dossier.fix_body])
    if dossier.linked_issue_summary:
        lines.extend(["", "## Linked issue", dossier.linked_issue_summary])

    lines.extend(["", "## Fix code diff", "```diff", dossier.fix_diff_excerpt or "(empty)", "```"])

    if dossier.culprits:
        lines.extend(["", "## Blamed origin commit(s)"])
        for idx, c in enumerate(dossier.culprits, start=1):
            flags = []
            if c.is_roboomp:
                flags.append("BOT")
            if c.is_prior_fix:
                flags.append("PRIOR_FIX")
            if c.is_refactor_like:
                flags.append(f"REFACTOR_LIKE({c.files_changed} files)")
            if c.stepped_back_from:
                flags.append(f"STEPPED_BACK_FROM:{c.stepped_back_from}")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            lines.append(
                f"### {idx}. `{c.sha[:12]}` ({c.age_days:.1f}d earlier, {c.author}, {c.lines_blamed} line(s)){flag_str}"
            )
            lines.append(f"**Subject:** {c.subject}")
            if c.body:
                lines.append(c.body)
            if c.diff_excerpt:
                lines.extend(["```diff", c.diff_excerpt, "```"])
    else:
        lines.extend(["", "## Blamed origin commit(s)", "(none found)"])

    if dossier.superseded_roboomp_prs:
        lines.extend(["", "## Recently closed-unmerged bot PR(s) superseded in this area"])
        for pr in dossier.superseded_roboomp_prs:
            lines.append(f"- **PR #{pr.number}** (closed {pr.updated_at[:10]}): {pr.title}")
            for author, body in pr.comments:
                snippet = " ".join(body.split())[:300]
                lines.append(f"  - @{author}: {snippet}")

    if existing_notes:
        lines.extend(["", "## Existing active notes on overlapping paths (prefer update/reinforce over duplicates)"])
        for note in existing_notes:
            paths = ", ".join(f"`{p}`" for p in note.paths) if note.paths else "(repo-wide)"
            lines.append(f"- **Note #{note.id}** [{note.kind}, reinforcements={note.reinforcements}] {note.title}")
            lines.append(f"  Paths: {paths}")
            lines.append(f"  {note.body}")
    else:
        lines.extend(["", "## Existing active notes on overlapping paths", "(none)"])

    return "\n".join(lines)


def changed_files_between(
    repo_dir: Path, base_ref: str, head_ref: str = "HEAD", *, triple_dot: bool = False, slot_uid: int | None = None
) -> tuple[str, ...]:
    """List repo-relative files changed between `base_ref` and `head_ref`; `slot_uid` owns a checkout."""
    sep = "..." if triple_dot else ".."
    proc = _run_git(repo_dir, ["diff", "--name-only", f"{base_ref}{sep}{head_ref}"], slot_uid=slot_uid)
    if proc.returncode != 0:
        return ()
    return tuple(dict.fromkeys(line.strip() for line in proc.stdout.splitlines() if line.strip()))


def existing_paths_at_ref(repo_dir: Path, ref: str, paths: Iterable[str]) -> set[str]:
    """Return the subset of `paths` (exact files or dir prefixes) that still exist at `ref`."""
    cleaned = [p.strip().lstrip("/") for p in paths if p and p.strip()]
    if not cleaned:
        return set()
    # Query git ls-tree once with all pathspecs (fast even in large monorepos).
    specs = [p.rstrip("/") for p in cleaned if p.rstrip("/")]
    if not specs:
        return set()
    proc = _run_git(repo_dir, ["ls-tree", "-r", "--name-only", ref, "--", *specs])
    if proc.returncode != 0:
        return set()
    tree_files = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    tree_set = set(tree_files)
    present: set[str] = set()
    for orig in cleaned:
        norm = orig.rstrip("/")
        if orig.endswith("/"):
            prefix = norm + "/"
            if any(f.startswith(prefix) for f in tree_files):
                present.add(orig)
        elif norm in tree_set or any(f.startswith(norm + "/") for f in tree_files):
            present.add(orig)
    return present


def recent_first_parent_commits(
    repo_dir: Path,
    rev: str,
    *,
    since_sha: str | None = None,
    limit: int = 100,
) -> list[tuple[str, str]]:
    """Return `(sha, subject)` pairs along `rev`'s first-parent history, newest first."""
    rev_range = f"{since_sha}..{rev}" if since_sha else rev
    proc = _run_git(repo_dir, ["log", rev_range, "--first-parent", "-n", str(limit), "--format=%H%x1f%s"])
    if proc.returncode != 0:
        return []
    out: list[tuple[str, str]] = []
    for line in proc.stdout.splitlines():
        if "\x1f" not in line:
            continue
        sha, subject = line.split("\x1f", 1)
        out.append((sha.strip(), subject.strip()))
    return out


def resolve_ref_sha(repo_dir: Path, ref: str) -> str | None:
    """Resolve `ref` to its 40-char commit SHA, or `None` if unknown."""
    proc = _run_git(repo_dir, ["rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"])
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha or None


__all__ = [
    "BlamedCommit",
    "FileHunk",
    "FixDossier",
    "SupersededPrEvidence",
    "build_fix_dossier",
    "changed_files_between",
    "existing_paths_at_ref",
    "extract_closing_issues",
    "extract_code_hunks",
    "extract_follows_prs",
    "extract_merged_pr_number",
    "is_fix_commit",
    "is_non_code_path",
    "is_refactor_subject",
    "recent_first_parent_commits",
    "render_dossier_markdown",
    "resolve_ref_sha",
    "select_trigger_reason",
]
