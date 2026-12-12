"""Run the workflow's actual Bash/Python step with fixture GitHub responses."""

import base64
import copy
import json
import os
import subprocess
from pathlib import Path
from textwrap import dedent

import pytest

GITHUB = Path(__file__).resolve().parents[2]
WORKFLOW = (GITHUB / "workflows/pr-description-check.yml").read_text()
STEP = dedent(WORKFLOW.split("run: |\n", 1)[1])
BASE = "a" * 40
HEAD = "b" * 40
BODY = "HUMAN:\n\nAGENT:\n\n## Why\nFixture\n## Summary\nFixture\n## How to Test\nFixture\n\nFixes #123\n"


def run_check(
    tmp_path,
    *,
    event_updates=None,
    before_updates=None,
    after_updates=None,
    files=(),
    counts=None,
    labels=("ready-for-dev",),
    bad_validator=False,
):
    pr = {
        "number": 42,
        "state": "open",
        "body": BODY,
        "draft": True,
        "user": {"id": 123, "type": "User"},
        "head": {"sha": HEAD, "ref": "feature", "repo": {"full_name": "org/repo"}},
        "base": {"sha": BASE, "ref": "main", "repo": {"full_name": "org/repo"}},
        "changed_files": len(files) if counts is None else counts,
    }
    pr.update(event_updates or {})
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"number": 42, "pull_request": pr}))
    queue = [
        ("pulls/42", {**copy.deepcopy(pr), **(before_updates or {})}),
    ]
    if not before_updates and pr["user"]["type"] != "Bot":
        for start in range(0, len(files), 100):
            queue.append(
                (
                    f"pulls/42/files?per_page=100&page={start // 100 + 1}",
                    [{"filename": f} for f in files[start : start + 100]],
                )
            )
        for name in ("check_pr_description.py", "markdown_sections.py"):
            data = (GITHUB / "scripts" / name).read_bytes()
            if bad_validator:
                data += b'\nraise AssertionError("unexpected code")\n'
            queue.append(
                (
                    f"contents/.github/scripts/{name}?ref={BASE}",
                    {
                        "type": "file",
                        "encoding": "base64",
                        "content": base64.b64encode(data).decode(),
                    },
                )
            )
        queue.extend(
            [
                ("issues/123/labels", [{"name": label} for label in labels]),
                ("pulls/42", {**copy.deepcopy(pr), **(after_updates or {})}),
            ]
        )
    # Keep Python's isolated mode and run the extracted shell step verbatim,
    # except for injecting the HTTP fixture into its Python process.
    mock = f"""
        import io, json, urllib.request
        queue = {queue!r}
        def mock_open(req, **kwargs):
            path, payload = queue.pop(0)
            assert req.full_url == f'https://api.github.com/repos/org/repo/{{path}}'
            assert req.get_header('Authorization') == 'Bearer fixture'
            return io.BytesIO(json.dumps(payload).encode())
        urllib.request.urlopen = mock_open
    """
    step = STEP.replace("<<'PY'\n", "<<'PY'\n" + dedent(mock), 1)
    step = step.replace("\nPY\n", "\nassert not queue\nPY\n", 1)
    return subprocess.run(
        ["bash", "-e", "-c", step],
        check=False,
        timeout=10,
        text=True,
        capture_output=True,
        cwd=tmp_path,
        env={
            **os.environ,
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_REPOSITORY": "org/repo",
            "GITHUB_TOKEN": "fixture",
        },
    )


def test_same_repo_draft_passes_without_note(tmp_path):
    result = run_check(tmp_path, files=["README.md"])
    assert result.returncode == 0, result.stderr


def test_fork_against_stacked_base_downloads_reviewed_bytes_at_base(tmp_path):
    result = run_check(
        tmp_path,
        event_updates={
            "head": {"sha": HEAD, "ref": "feature", "repo": {"full_name": "fork/repo"}},
            "base": {"sha": BASE, "ref": "stack", "repo": {"full_name": "org/repo"}},
        },
    )
    assert result.returncode == 0, result.stderr


def test_ready_requires_author_note(tmp_path):
    result = run_check(tmp_path, event_updates={"draft": False})
    assert result.returncode == 1
    assert "human-written note" in result.stdout


def test_bot_authors_remain_exempt(tmp_path):
    result = run_check(
        tmp_path, event_updates={"user": {"id": 456, "type": "Bot"}, "body": None}
    )
    assert result.returncode == 0, result.stderr
    assert "exempts bot authors" in result.stdout


def test_evidence_is_required_for_frontend_in_second_page(tmp_path):
    result = run_check(
        tmp_path, files=[f"doc-{i}.md" for i in range(100)] + ["src/App.tsx"]
    )
    assert result.returncode == 1
    assert "screenshot or video" in result.stdout


def test_issue_labels_are_checked_live(tmp_path):
    result = run_check(tmp_path, labels=[])
    assert result.returncode == 1
    assert "ready-for-dev" in result.stdout


@pytest.mark.parametrize(
    "updates",
    [
        {"body": "edited body"},
        {"draft": False},
        {
            "head": {
                "sha": "c" * 40,
                "ref": "feature",
                "repo": {"full_name": "org/repo"},
            }
        },
        {"base": {"sha": BASE, "ref": "retargeted", "repo": {"full_name": "org/repo"}}},
    ],
)
@pytest.mark.parametrize("when", ["before_updates", "after_updates"])
def test_stale_event_does_not_pass(tmp_path, when, updates):
    result = run_check(tmp_path, **{when: updates})
    assert result.returncode != 0
    assert "no longer matches this event" in result.stderr


@pytest.mark.parametrize(
    ("files", "count", "message"),
    [
        (["README.md"], 3001, "split the PR"),
        (["README.md"], 2, "complete PR file list"),
        (["README.md", "README.md"], 2, "duplicate PR file"),
    ],
)
def test_oversized_or_incomplete_list_fails_closed(tmp_path, files, count, message):
    result = run_check(tmp_path, files=files, counts=count)
    assert result.returncode != 0
    assert message in result.stderr


def test_unreviewed_validator_is_not_executed(tmp_path):
    result = run_check(tmp_path, bad_validator=True)
    assert result.returncode != 0
    assert "Base validator differs" in result.stderr
    assert "AssertionError: unexpected code" not in result.stderr
