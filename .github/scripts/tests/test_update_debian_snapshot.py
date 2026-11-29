"""Tests for update_debian_snapshot.py's Dockerfile rewrite."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from update_debian_snapshot import update_dockerfile


def test_update_dockerfile_preserves_lf_line_endings(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_bytes(
        b"FROM scratch\nARG DEBIAN_SNAPSHOT=20260101T000000Z\nRUN true\n"
    )

    assert update_dockerfile(dockerfile, "20260202T000000Z") is True

    assert dockerfile.read_bytes() == (
        b"FROM scratch\nARG DEBIAN_SNAPSHOT=20260202T000000Z\nRUN true\n"
    )
