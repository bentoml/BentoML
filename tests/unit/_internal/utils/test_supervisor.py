from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
import typing as t

import psutil
import pytest

from bentoml._internal.utils import supervisor

WORKER = """
import signal, sys, time
from bentoml._internal.utils import supervisor

supervisor.CHECK_INTERVAL = 0.05
supervisor.GRACEFUL_TIMEOUT = 0.5

def on_sigterm(*_):
    print("sigterm", flush=True)
    if {graceful}:
        sys.exit(0)

signal.signal(signal.SIGTERM, on_sigterm)
supervisor.exit_with_supervisor()
print("ready", flush=True)
while True:
    time.sleep(0.05)
"""

# Start the worker with the supervisor PID, then wait to be killed
SUPERVISOR = """
import os, subprocess, sys, time

env = {{**os.environ, "BENTOML_SUPERVISOR_PID": str(os.getpid())}}
worker = subprocess.Popen([sys.executable, "-c", {worker!r}], env=env)
print(worker.pid, flush=True)
time.sleep(60)
"""


def start_supervisor(graceful: bool) -> tuple[subprocess.Popen[str], psutil.Process]:
    worker = textwrap.dedent(WORKER).format(graceful=graceful)
    process = subprocess.Popen(
        [sys.executable, "-c", SUPERVISOR.format(worker=worker)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    worker_pid = int(process.stdout.readline())
    assert process.stdout.readline().strip() == "ready"
    return process, psutil.Process(worker_pid)


def wait_gone(process: psutil.Process, timeout: float = 10) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # an orphan may stay as a zombie if the init process doesn't reap it
        if not supervisor._is_alive(process):
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("graceful", [True, False], ids=["graceful", "hanging"])
def test_worker_exits_after_supervisor_is_killed(graceful: bool):
    process, worker = start_supervisor(graceful)
    try:
        time.sleep(0.5)
        assert supervisor._is_alive(worker), "worker must run along with its supervisor"
        process.kill()
        # Don't reap the supervisor yet: a zombie supervisor is also dead
        assert wait_gone(worker)
        assert process.stdout is not None
        assert process.stdout.read().split() == ["sigterm"]
    finally:
        process.kill()
        process.wait()
        if supervisor._is_alive(worker):
            worker.kill()


def test_not_started_by_supervisor(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(supervisor.SUPERVISOR_PID_ENV, raising=False)

    def fail(*_: t.Any, **__: t.Any) -> t.NoReturn:
        raise AssertionError("the watcher should not start")

    monkeypatch.setattr(supervisor.threading, "Thread", fail)
    supervisor.exit_with_supervisor()


def test_get_supervisor_ignores_reused_pid():
    # A process that is newer than the current one can't be its supervisor
    with subprocess.Popen(
        [sys.executable, "-c", "input()"], stdin=subprocess.PIPE
    ) as p:
        try:
            assert supervisor._get_supervisor(p.pid) is None
        finally:
            p.kill()
    assert supervisor._get_supervisor(p.pid) is None
    # while one that is not newer can be
    process = supervisor._get_supervisor(os.getpid())
    assert process is not None and process.pid == os.getpid()


def test_watcher_passes_supervisor_pid():
    from bentoml.serving import create_watcher

    watcher = create_watcher(name="test", args=[], env={"FOO": "bar"})
    assert watcher.env[supervisor.SUPERVISOR_PID_ENV] == str(os.getpid())
    assert watcher.env["FOO"] == "bar"
