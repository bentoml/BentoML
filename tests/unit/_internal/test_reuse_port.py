from __future__ import annotations

import collections
import os
import socket
import subprocess
import sys
import textwrap
import time
import typing as t
from pathlib import Path

import httpx
import pytest

from _bentoml_impl.server import serving
from _bentoml_impl.worker.service import create_reuse_port_socket
from bentoml._internal.configuration.containers import BentoMLContainer

requires_reuse_port = pytest.mark.skipif(
    not hasattr(socket, "SO_REUSEPORT"), reason="SO_REUSEPORT is not available"
)
linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="SO_REUSEPORT only balances connections on Linux",
)


@pytest.mark.parametrize(
    "platform, enabled, num_workers, expected",
    [
        ("linux", True, 4, True),
        ("linux", True, 1, False),
        ("linux", False, 4, False),
        ("darwin", True, 4, False),
        ("win32", True, 4, False),
    ],
)
def test_should_reuse_port(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    enabled: bool,
    num_workers: int,
    expected: bool,
):
    http_config = BentoMLContainer.config.api_server.http.get()
    monkeypatch.setitem(http_config, "reuse_port", enabled)
    monkeypatch.setattr(serving.sys, "platform", platform)
    assert serving._should_reuse_port(num_workers) is expected


@linux_only
def test_workers_share_reserved_port():
    with serving._reserve_reuse_port("127.0.0.1", 0, socket.AF_INET) as reserved:
        port = reserved.getsockname()[1]
        with create_reuse_port_socket("127.0.0.1", port) as worker_1:
            with create_reuse_port_socket("127.0.0.1", port) as worker_2:
                assert worker_1.getsockname() == worker_2.getsockname()
                # Nobody is listening yet, neither the reserved socket nor the workers
                with pytest.raises(ConnectionRefusedError):
                    socket.create_connection(("127.0.0.1", port), timeout=5)
                worker_1.listen()
                socket.create_connection(("127.0.0.1", port), timeout=5).close()


@requires_reuse_port
def test_reserve_port_in_use():
    with create_reuse_port_socket("127.0.0.1", 0) as other_server:
        other_server.listen()
        port = other_server.getsockname()[1]
        with pytest.raises(OSError):
            serving._reserve_reuse_port("127.0.0.1", port, socket.AF_INET)


@linux_only
def test_connections_are_distributed_between_workers(tmp_path: Path):
    tmp_path.joinpath("service.py").write_text(
        textwrap.dedent(
            """
            import os
            import bentoml

            @bentoml.service(workers=2, http={"reuse_port": True})
            class PidService:
                @bentoml.api
                def pid(self) -> int:
                    return os.getpid()
            """
        )
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    process = subprocess.Popen(
        [sys.executable, "-m", "bentoml", "serve", "service:PidService"]
        + ["--host", "127.0.0.1", "--port", str(port)],
        cwd=tmp_path,
        env={**os.environ, "BENTOML_HOME": str(tmp_path / "home")},
    )
    counter: t.Counter[str] = collections.Counter()
    try:
        deadline = time.monotonic() + 60
        # Workers start to listen at different times
        while len(counter) < 2 and time.monotonic() < deadline:
            assert process.poll() is None
            try:
                counter[httpx.post(f"{url}/pid", json={}).text] += 1
            except httpx.TransportError:
                time.sleep(0.2)
        assert len(counter) == 2

        counter.clear()
        for _ in range(200):
            counter[httpx.post(f"{url}/pid", json={}).text] += 1
    finally:
        process.terminate()
        process.wait(30)
    # It is random, but the probability to fail is less than 1e-8
    assert min(counter.values()) >= 60
