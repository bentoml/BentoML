from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from bentoml._internal.container import podman


@pytest.mark.parametrize(
    ("raw_output", "expected"),
    [
        (b'"Running"\n', True),
        (b'"Running"\r\n', True),
        (b'"running"\r\n', True),
        (b"Running\n", True),
        (b'"Stopped"\r\n', False),
        (b'"Currently stopped"\n', False),
    ],
)
def test_podman_health_parses_machine_state(raw_output: bytes, expected: bool) -> None:
    with (
        patch.object(podman, "find_binary", return_value="/usr/bin/podman"),
        patch.object(podman.psutil, "WINDOWS", True),
        patch.object(podman.psutil, "MACOS", False),
        patch.object(subprocess, "check_output", return_value=raw_output),
    ):
        assert podman.health() is expected
