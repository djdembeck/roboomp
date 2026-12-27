from __future__ import annotations

import subprocess
from pathlib import Path

from robomp.follow import follow_repo
from robomp.repo_config import FollowSpec, RepoProfile, SharedCacheSpec, WorkspaceConfig


def _commit(repo: Path, name: str) -> None:
    (repo / name).write_text(name, encoding="utf-8")
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", *identity, "commit", "-qm", name], cwd=repo, check=True)


def test_follow_builds_each_commit_from_empty_build_directories(tmp_path: Path) -> None:
    upstream, target, store = tmp_path / "upstream", tmp_path / "target", tmp_path / "store"
    upstream.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "trunk"], cwd=upstream, check=True)
    _commit(upstream, "one")
    profile = RepoProfile(
        workspace=WorkspaceConfig(
            shared_caches=(
                SharedCacheSpec(name="target", path=str(target), env="TARGET", per_slot=True),
                # The agents' own store; `follow.env` points the builder at the shared one.
                SharedCacheSpec(name="store", path=str(tmp_path / "agents"), env="STORE", per_slot=True),
            ),
            env={"READ_FROM": str(store)},
            follow=FollowSpec(
                commands=(
                    'mkdir -p "$TARGET" "$STORE"; ls "$TARGET" >> "$STORE/left"; touch "$TARGET/built"',
                    "false",
                    'ls >> "$STORE/seen"; echo "from=$READ_FROM" >> "$STORE/seen"',
                ),
                env={"STORE": str(store), "READ_FROM": ""},
            ),
        )
    )

    def round_() -> bool:
        return follow_repo(
            "o/r",
            profile,
            url=str(upstream),
            root=tmp_path / "root",
            toolchains_root=tmp_path / "toolchains",
            every=1,
            once=True,
        )

    # The failing command is reported and does not stop the ones after it.
    assert round_() is False
    _commit(upstream, "two")
    assert round_() is False

    assert (store / "seen").read_text(encoding="utf-8").split() == ["one", "from=", "one", "two", "from="]
    assert (store / "left").read_text(encoding="utf-8") == ""
    assert not (tmp_path / "agents").exists()
