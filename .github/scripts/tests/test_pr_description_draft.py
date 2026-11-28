"""Tests for check_pr_description.py — PR description validation logic.

The body used here carries its human note on its own line rather than behind the
template's opening fence: an opening fence masks every heading under it up to
the closing one, so only bodies that omit the fence have their sections read.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# A bug fix that touches no frontend path: no opening fence, an issue link, a
# screenshot with a raw URL. The note is stripped again for the cases about its
# absence, so a passing run shows the note and nothing else.
HUMAN_NOTE = "I reproduced it by hand twice and checked the exit status after."

NONVISUAL_BUG_BODY = f"""HUMAN:

{HUMAN_NOTE}

AGENT:

## Why

#20102 describes the recovery gate as a dialog that can't be left, and never says why.

## Summary

- The gate now renders the reason.

The gate itself is unchanged: no close control, no Escape, no backdrop dismissal.

## How to Test

Open the mock dev server, press "Skip" on the welcome screen and wait.

Before: heading only, no reason, button "Add Backend".
After: the reason is under the heading, and the button reads "Add Backend to Continue".

Unit tests: `npx vitest run __tests__/components/backends/manage-backends-modal.test.tsx` — 43 passed.

## Issue Number

Fixes #20102

## Video/Screenshots

![Recovery gate after](https://raw.githubusercontent.com/lx3133584/OpenHands/2779c60e/.pr/20102/after-recovery-gate.png)

## Type

- [x] Bug fix
"""

NOTE_ERROR = "Add a short human-written note"


def _note_errors(result) -> list[str]:
    """The note error alone, so the other template errors can't stand in for it."""
    return [line for line in result.stdout.splitlines() if NOTE_ERROR in line]


def _without_note() -> str:
    return NONVISUAL_BUG_BODY.replace(HUMAN_NOTE, "", 1)


def _run_cli(tmp_path: Path, body: str, draft: bool | None, action: str = "edited"):
    pull_request = {"body": body}
    if draft is not None:
        pull_request["draft"] = draft
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps({"action": action, "pull_request": pull_request}))
    files_path = tmp_path / "files.txt"
    files_path.write_text("scripts/launcher.cjs\n")
    return subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parent.parent / "check_pr_description.py"),
            "--event-path",
            str(event_path),
            "--files-file",
            str(files_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("draft", "action", "expected_code"),
    [
        (True, "opened", 0),
        (True, "synchronize", 0),
        (True, "edited", 0),
        (True, "reopened", 0),
        # A draft sent to review is the moment the note is due.
        (True, "ready_for_review", 1),
        (False, "ready_for_review", 1),
        (False, "edited", 1),
        (False, "opened", 1),
        # An event with no `draft` key must not be read as a draft.
        (None, "edited", 1),
        (None, "ready_for_review", 1),
    ],
)
def test_the_note_waits_only_while_the_pr_is_a_draft(
    tmp_path, draft, action, expected_code
):
    result = _run_cli(tmp_path, _without_note(), draft, action)
    assert result.returncode == expected_code, result.stdout + result.stderr
    assert bool(_note_errors(result)) is bool(expected_code)


@pytest.mark.parametrize(
    ("draft", "action"),
    [
        (True, "opened"),
        (True, "ready_for_review"),
        (False, "ready_for_review"),
        (False, "synchronize"),
        (None, "edited"),
    ],
)
def test_a_note_the_draft_carried_passes_once_ready(tmp_path, draft, action):
    result = _run_cli(tmp_path, NONVISUAL_BUG_BODY, draft, action)
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_body_file_run_asks_for_the_note(tmp_path):
    """`--body-file` has no event, so nothing there can defer the note."""
    body_path = tmp_path / "body.md"
    body_path.write_text(_without_note())
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parent.parent / "check_pr_description.py"),
            "--body-file",
            str(body_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout
    assert _note_errors(result)


@pytest.mark.parametrize("draft", [True, None])
def test_a_draft_still_needs_the_other_template_fields(tmp_path, draft):
    body = _without_note().replace("## Summary", "## Overview")
    result = _run_cli(tmp_path, body, draft, "opened")
    assert result.returncode == 1, result.stdout
    assert "Keep the `## Summary` section from the PR template." in result.stdout
    assert bool(_note_errors(result)) is (draft is None)