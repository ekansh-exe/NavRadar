"""Tests for the scan orchestrator."""

import os
import threading
from pathlib import Path

import pytest
from conftest import ODD_NAMES, GitRepoFactory

from navradar import scanner
from navradar.config import CacheConfig, NavRadarConfig, ScanConfig
from navradar.exporters import export_json, export_markdown
from navradar.git_inspector import GitNotFoundError
from navradar.models import RepoState, ScanSummary
from navradar.paths import get_cache_db_path
from navradar.scanner import scan_workspace

HEALTHY = {"README.md": "x", "LICENSE": "x", ".gitignore": "x"}


@pytest.fixture(autouse=True)
def cache_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "xdg-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(path))
    return path


@pytest.fixture
def root(git_repo_factory: GitRepoFactory) -> Path:
    """A workspace with a clean healthy, a dirty and a broken repository."""
    clean = git_repo_factory("ws/clean", files=HEALTHY)
    dirty = git_repo_factory("ws/group/dirty", files={"README.md": "x"})
    (dirty / "new.txt").write_text("x")
    (clean.parent / "broken" / ".git").mkdir(parents=True)
    return clean.parent.resolve()


def test_scans_all_repos_and_summarizes(root: Path) -> None:
    summary = scan_workspace([root], NavRadarConfig())
    assert [repo.path for repo in summary.repos] == [
        root / "broken",
        root / "clean",
        root / "group" / "dirty",
    ]
    assert [repo.name for repo in summary.repos] == ["broken", "clean", "dirty"]
    assert [repo.git.state for repo in summary.repos] == [
        RepoState.ERROR,
        RepoState.CLEAN,
        RepoState.DIRTY,
    ]
    assert summary.roots == [root]
    assert summary.total_repos == 3
    assert summary.dirty_repos == 1
    assert summary.unhealthy_repos == 2
    assert summary.average_health == 44.3  # (0 + 100 + 33) / 3
    assert summary.total_bytes == sum(repo.disk.total_bytes for repo in summary.repos) > 0
    assert summary.duration_ms >= 0


def test_empty_workspace(tmp_path: Path) -> None:
    summary = scan_workspace([tmp_path], NavRadarConfig())
    assert summary.repos == []
    assert summary.average_health == 0.0


def test_scan_settings_are_applied(root: Path) -> None:
    config = NavRadarConfig(scan=ScanConfig(max_depth=1, ignore_dirs={"broken"}, workers=1))
    assert [repo.name for repo in scan_workspace([root], config).repos] == ["clean"]


def test_second_scan_hits_the_cache(root: Path) -> None:
    first = scan_workspace([root], NavRadarConfig())
    second = scan_workspace([root], NavRadarConfig())
    assert not any(repo.from_cache for repo in first.repos)
    assert all(repo.from_cache for repo in second.repos)
    assert second.total_bytes == first.total_bytes
    assert second.dirty_repos == first.dirty_repos


def test_changed_repo_is_rescanned(root: Path) -> None:
    scan_workspace([root], NavRadarConfig())
    (root / "clean" / ".git" / "HEAD").write_text("ref: refs/heads/other\n")
    repos = {repo.name: repo for repo in scan_workspace([root], NavRadarConfig()).repos}
    assert not repos["clean"].from_cache
    assert repos["clean"].git.branch == "other"
    assert repos["dirty"].from_cache


def test_no_cache_rescans_and_refreshes_the_cache(root: Path) -> None:
    scan_workspace([root], NavRadarConfig())
    (root / "clean" / "new.txt").write_text("x")  # not noticed by the cache

    fresh = scan_workspace([root], NavRadarConfig(), use_cache=False)
    assert not any(repo.from_cache for repo in fresh.repos)
    assert fresh.dirty_repos == 2
    cached = scan_workspace([root], NavRadarConfig())
    assert all(repo.from_cache for repo in cached.repos)
    assert cached.dirty_repos == 2


def test_disabled_cache_is_never_created(root: Path) -> None:
    config = NavRadarConfig(cache=CacheConfig(enabled=False))
    scan_workspace([root], config)
    assert not any(repo.from_cache for repo in scan_workspace([root], config).repos)
    assert not get_cache_db_path().exists()


def test_unusable_cache_does_not_fail_the_scan(root: Path, cache_home: Path) -> None:
    cache_home.write_text("a file where the directory should be")
    assert scan_workspace([root], NavRadarConfig()).total_repos == 3


def test_progress_callback(root: Path) -> None:
    calls: list[tuple[int, int]] = []
    threads: set[int] = set()

    def on_progress(done: int, total: int) -> None:
        calls.append((done, total))
        threads.add(threading.get_ident())

    scan_workspace([root], NavRadarConfig(), on_progress=on_progress)
    assert calls == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert threads == {threading.get_ident()}

    calls.clear()
    scan_workspace([root], NavRadarConfig(), on_progress=on_progress)
    assert calls == [(3, 3)]


def test_missing_git_is_raised(root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(GitNotFoundError):
        scan_workspace([root], NavRadarConfig())


def test_interrupt_cancels_queued_work(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inspected: list[Path] = []
    real = scanner._inspect_repo

    def record(path: Path, config: NavRadarConfig) -> object:
        inspected.append(path)
        return real(path, config)

    def interrupt(done: int, total: int) -> None:
        if done:
            raise KeyboardInterrupt

    paths = [root / "clean"] * 200
    monkeypatch.setattr(scanner, "discover_repos", lambda *args, **kwargs: paths)
    monkeypatch.setattr(scanner, "_inspect_repo", record)
    config = NavRadarConfig(scan=ScanConfig(workers=1))
    with pytest.raises(KeyboardInterrupt):
        scan_workspace([root], config, on_progress=interrupt)
    assert len(inspected) < 200


def test_odd_directory_names(git_repo_factory: GitRepoFactory) -> None:
    paths = [git_repo_factory(f"ws/{name}") for name in ODD_NAMES]
    root = paths[0].parent
    first = scan_workspace([root], NavRadarConfig())
    assert {repo.path for repo in first.repos} == {path.resolve() for path in paths}
    assert all(repo.git.state is RepoState.CLEAN for repo in first.repos)

    # Everything but the name that is not UTF-8 can be cached.
    second = scan_workspace([root], NavRadarConfig())
    assert [repo.name for repo in second.repos if not repo.from_cache] == ["caf\ufffd"]

    # Reports must always be encodable, and keep one table row per repository.
    parsed = ScanSummary.model_validate_json(export_json(first).encode())
    assert [repo.name for repo in parsed.repos] == [repo.name for repo in first.repos]
    markdown = export_markdown(first).encode().decode()
    assert "\x1b" not in markdown
    assert sum(line.startswith("|") for line in markdown.splitlines()) == 3 + 2 + len(paths)


def test_undecodable_root(git_repo_factory: GitRepoFactory) -> None:
    root = git_repo_factory(os.fsdecode(b"r\xe9/repo")).parent
    summary = scan_workspace([root], NavRadarConfig())
    assert summary.total_repos == 1
    export_json(summary).encode()
    export_markdown(summary).encode()


def test_empty_bare_and_damaged_repos(git_repo_factory: GitRepoFactory, tmp_path: Path) -> None:
    git_repo_factory("ws/empty", commit=False)
    # A common worktree layout: a bare repository behind a ".git" file.
    git_repo_factory("ws/hub/.bare", bare=True, commit=False)
    (tmp_path / "ws" / "hub" / ".git").write_text("gitdir: ./.bare\n")
    (git_repo_factory("ws/bad-index") / ".git" / "index").write_text("garbage")
    (git_repo_factory("ws/bad-head") / ".git" / "HEAD").write_text("garbage")
    dangling = tmp_path / "ws" / "dangling"
    dangling.mkdir()
    (dangling / ".git").write_text("gitdir: /no/such/dir\n")

    summary = scan_workspace([tmp_path / "ws"], NavRadarConfig())
    states = {repo.name: repo.git.state for repo in summary.repos}
    assert states == {
        "empty": RepoState.CLEAN,
        "hub": RepoState.BARE,
        "bad-index": RepoState.ERROR,
        "bad-head": RepoState.ERROR,
        "dangling": RepoState.ERROR,
    }
    for repo in summary.repos:
        assert bool(repo.git.error_message) == (repo.git.state is RepoState.ERROR)
    assert summary.total_repos == 5
    assert summary.unhealthy_repos == 4
    assert summary.average_health == 0.0


def test_repo_deleted_during_the_scan(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gone = root / "gone"
    monkeypatch.setattr(scanner, "discover_repos", lambda *args, **kwargs: [root / "clean", gone])
    summary = scan_workspace([root], NavRadarConfig())
    assert [repo.git.state for repo in summary.repos] == [RepoState.CLEAN, RepoState.ERROR]


def test_bare_repos_do_not_change_health_totals(mixed_bare_workspace: Path) -> None:
    summary = scan_workspace([mixed_bare_workspace], NavRadarConfig())
    assert summary.total_repos == 3
    assert summary.unhealthy_repos == 1
    assert summary.average_health == 50.0
    bare = next(repo for repo in summary.repos if repo.name == "hub")
    assert bare.git.state is RepoState.BARE
    assert bare.health.score == 0
    assert ScanSummary.model_validate_json(export_json(summary)) == summary
    assert summary.total_bytes == sum(repo.disk.total_bytes for repo in summary.repos)

    all_bare = scan_workspace([mixed_bare_workspace / "hub"], NavRadarConfig())
    assert all_bare.total_repos == 1
    assert all_bare.unhealthy_repos == 0
    assert all_bare.average_health == 0.0
