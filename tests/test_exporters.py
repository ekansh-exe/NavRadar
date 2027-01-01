"""Tests for the report exporters and the shared formatting."""

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from navradar.exporters import export_json, export_markdown, format_age, format_size
from navradar.models import DiskUsage, GitStatus, HealthCheck, RepoInfo, RepoState, ScanSummary

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def make_repo(name: str, git: GitStatus) -> RepoInfo:
    return RepoInfo(
        name=name,
        path=Path("/dev") / name,
        git=git,
        disk=DiskUsage(total_bytes=2048, git_dir_bytes=512, artifacts={"dist": 1000, "build": 24}),
        health=HealthCheck(
            has_readme=True,
            has_license=False,
            has_gitignore=False,
            missing_items=["LICENSE", ".gitignore"],
            score=33,
        ),
        scanned_at=NOW,
    )


def make_summary(*repos: RepoInfo) -> ScanSummary:
    return ScanSummary(
        roots=[Path("/dev")],
        repos=list(repos),
        total_repos=len(repos),
        dirty_repos=1,
        unhealthy_repos=len(repos),
        total_bytes=2048 * len(repos),
        average_health=33.0,
        duration_ms=5,
        scanned_at=NOW,
    )


@pytest.fixture
def summary() -> ScanSummary:
    committed = NOW.astimezone(timezone(timedelta(hours=5, minutes=30)))
    dirty = GitStatus(
        state=RepoState.DIRTY,
        branch="feat/x",
        untracked_count=1,
        ahead=2,
        behind=1,
        last_commit_at=committed,
    )
    return make_summary(
        make_repo("web", dirty),
        make_repo("broken", GitStatus(state=RepoState.ERROR, error_message="fatal:\n a|b")),
    )


def split_row(line: str) -> list[str]:
    cells = line.replace("\\|", "").split("|")
    assert cells[0] == cells[-1] == ""
    return [cell.strip() for cell in cells[1:-1]]


def test_json_schema_and_round_trip(summary: ScanSummary) -> None:
    text = export_json(summary)
    assert ScanSummary.model_validate_json(text) == summary
    data = json.loads(text)
    assert set(data) == set(ScanSummary.model_fields)
    assert set(data["repos"][0]) == set(RepoInfo.model_fields)


def test_json_indent(summary: ScanSummary) -> None:
    assert export_json(summary).splitlines()[1].startswith('  "roots"')
    assert export_json(summary, indent=4).splitlines()[1].startswith('    "roots"')


def test_markdown_tables_are_well_formed(summary: ScanSummary) -> None:
    lines = export_markdown(summary).splitlines()
    blocks: list[list[str]] = [[]]
    for line in lines:
        if line.startswith("|"):
            blocks[-1].append(line)
        elif blocks[-1]:
            blocks.append([])
    tables = [block for block in blocks if block]
    assert [len(table) for table in tables] == [3, 4]
    for table in tables:
        assert len({len(split_row(row)) for row in table}) == 1
        assert all(set(cell) <= {"-", ":"} for cell in split_row(table[1]))


def test_markdown_content(summary: ScanSummary) -> None:
    text = export_markdown(summary)
    assert "- **Generated:** 2026-01-02 03:04 UTC" in text
    assert "| 2 | 1 | 2 | 4.00 KB | 33% |" in text
    assert (
        "| web | feat/x | DIRTY\\* | 2/1 | 2.00 KB | 1.00 KB | 2026-01-02 03:04 UTC | 33% "
        "| LICENSE, .gitignore | /dev/web |"
    ) in text
    assert "| broken | - | ERROR | 0/0 |" in text
    assert "- **broken:** fatal: a\\|b" in text


def test_markdown_escapes_names() -> None:
    git = GitStatus(state=RepoState.CLEAN, branch="a|b")
    row = export_markdown(make_summary(make_repo("my_[x]*\n<b>", git))).splitlines()[-1]
    assert row.startswith(r"| my\_\[x\]\* \<b\> | a\|b | CLEAN |")


def test_markdown_bare_repo_shows_dash_for_health() -> None:
    bare = make_repo("hub", GitStatus(state=RepoState.BARE))
    row = export_markdown(make_summary(bare)).splitlines()[-1]
    assert "| hub | - | BARE | 0/0 | 2.00 KB | 1.00 KB | never | - |" in row


def test_markdown_empty_workspace() -> None:
    text = export_markdown(make_summary())
    assert text.endswith("No Git repositories found.")
    assert "| 0 |" in text


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (0, "0 B"),
        (1023, "1023 B"),
        (1024, "1.00 KB"),
        (int(14.2 * 1024**2), "14.2 MB"),
        (892 * 1024**2, "892 MB"),
        (5000 * 1024**4, "5000 TB"),
    ],
)
def test_format_size(size: int, expected: str) -> None:
    assert format_size(size) == expected


@pytest.mark.parametrize(
    ("age", "expected"),
    [
        (timedelta(seconds=-5), "just now"),
        (timedelta(minutes=14), "14m ago"),
        (timedelta(hours=2), "2h ago"),
        (timedelta(days=3), "3d ago"),
        (timedelta(days=65), "2mo ago"),
        (timedelta(days=800), "2y ago"),
    ],
)
def test_format_age(age: timedelta, expected: str) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    assert format_age(now - age, now) == expected
    assert format_age(None) == "never"
