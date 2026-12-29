from __future__ import annotations

import asyncio
import signal
import sys
from socket import socket

import anyio
import pytest

from _bentoml_impl.server import proxy
from bentoml import Service
from bentoml.exceptions import BentoMLConfigException


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", ["unhealthy", "cancelled", "scope_cancelled", "healthy", "exited"]
)
async def test_custom_command_process_is_reaped(monkeypatch, outcome):
    service = Service(
        "TestProxy",
        cmd=[
            sys.executable,
            "-c",
            "pass" if outcome == "exited" else "import time; time.sleep(60)",
        ],
        config={"workers": 1},
    )
    monkeypatch.setattr(proxy, "get_current_service", service)
    monkeypatch.setattr(proxy.server_context, "worker_index", 1)
    processes = []
    open_process = anyio.open_process
    checking_health = asyncio.Event()

    async def capture_process(*args, **kwargs):
        process = await open_process(*args, **kwargs)
        processes.append(process)
        return process

    async def check_health(*args):
        checking_health.set()
        if outcome == "unhealthy":
            raise BentoMLConfigException("Health endpoint was not found")
        if outcome in {"cancelled", "scope_cancelled"}:
            await asyncio.Event().wait()
        if outcome == "exited":
            await processes[0].wait()
            return False
        return True

    monkeypatch.setattr(proxy.anyio, "open_process", capture_process)
    monkeypatch.setattr(proxy, "_check_health", check_health)
    app = proxy.create_proxy_app(service)
    lifespan = app.router.lifespan_context(app)

    try:
        if outcome == "unhealthy":
            with pytest.raises(BentoMLConfigException):
                await lifespan.__aenter__()
        elif outcome == "cancelled":
            task = asyncio.create_task(lifespan.__aenter__())
            await asyncio.wait_for(checking_health.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif outcome == "scope_cancelled":
            async with anyio.create_task_group() as group:
                group.start_soon(lifespan.__aenter__)
                await checking_health.wait()
                group.cancel_scope.cancel()
        elif outcome == "exited":
            with pytest.raises(RuntimeError, match="exited before becoming healthy"):
                await lifespan.__aenter__()
        else:
            async with lifespan:
                assert processes[0].returncode is None
        assert len(processes) == 1
        assert processes[0].returncode is not None
    finally:
        for process in processes:
            if process.returncode is None:
                process.kill()
                await process.wait()


@pytest.mark.asyncio
async def test_custom_command_health_404_reaps_real_http_server(monkeypatch, tmp_path):
    with socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    service = Service(
        "TestHttpProxy",
        cmd=[
            sys.executable,
            "-m",
            "http.server",
            str(port),
            "--bind",
            "127.0.0.1",
            "--directory",
            str(tmp_path),
        ],
        config={
            "workers": 1,
            "http": {"proxy_port": port},
            "endpoints": {"livez": "/missing-health"},
        },
    )
    monkeypatch.setattr(proxy, "get_current_service", service)
    monkeypatch.setattr(proxy.server_context, "worker_index", 1)
    processes = []
    open_process = anyio.open_process

    async def capture_process(*args, **kwargs):
        process = await open_process(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(proxy.anyio, "open_process", capture_process)
    app = proxy.create_proxy_app(service)

    try:
        with pytest.raises(BentoMLConfigException, match="404"):
            await asyncio.wait_for(app.router.lifespan_context(app).__aenter__(), 10)
        assert len(processes) == 1
        assert processes[0].returncode is not None
    finally:
        for process in processes:
            if process.returncode is None:
                process.kill()
                await process.wait()


@pytest.mark.asyncio
async def test_proxy_other_worker_does_not_start_process(monkeypatch):
    service = Service(
        "OtherWorkerProxy",
        cmd=[sys.executable, "-c", "raise AssertionError"],
        config={"workers": 2},
    )
    monkeypatch.setattr(proxy, "get_current_service", service)
    monkeypatch.setattr(proxy.server_context, "worker_index", 2)

    async def unexpected_process(*args, **kwargs):
        pytest.fail("Worker 2 does not own the custom command")

    async def healthy(*args):
        return True

    monkeypatch.setattr(proxy.anyio, "open_process", unexpected_process)
    monkeypatch.setattr(proxy, "_check_health", healthy)
    app = proxy.create_proxy_app(service)
    async with app.router.lifespan_context(app) as state:
        assert state["proc"] is None


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM handling is POSIX-only")
async def test_startup_failure_kills_unresponsive_process(monkeypatch, tmp_path):
    ready = tmp_path / "ready"
    service = Service(
        "UnresponsiveProxy",
        cmd=[
            sys.executable,
            "-c",
            "import pathlib, signal, sys, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "pathlib.Path(sys.argv[1]).touch(); time.sleep(60)",
            str(ready),
        ],
        config={"workers": 1},
    )
    monkeypatch.setattr(proxy, "get_current_service", service)
    monkeypatch.setattr(proxy.server_context, "worker_index", 1)
    processes = []
    open_process = anyio.open_process
    wait_for = asyncio.wait_for

    async def capture_process(*args, **kwargs):
        process = await open_process(*args, **kwargs)
        processes.append(process)
        return process

    async def short_wait_for(awaitable, timeout):
        return await wait_for(awaitable, min(timeout, 0.1))

    async def check_health(*args):
        with anyio.fail_after(5):
            while not ready.exists():
                await anyio.sleep(0.01)
        raise BentoMLConfigException("Health endpoint was not found")

    monkeypatch.setattr(proxy.anyio, "open_process", capture_process)
    monkeypatch.setattr(proxy.asyncio, "wait_for", short_wait_for)
    monkeypatch.setattr(proxy, "_check_health", check_health)
    app = proxy.create_proxy_app(service)

    try:
        with pytest.raises(BentoMLConfigException):
            await app.router.lifespan_context(app).__aenter__()
        assert processes[0].returncode == -signal.SIGKILL
    finally:
        for process in processes:
            if process.returncode is None:
                process.kill()
                await process.wait()


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM handling is POSIX-only")
@pytest.mark.parametrize("outcome", ["unhealthy", "cancelled", "normal_exit"])
async def test_repeated_native_cancellation_during_cleanup(
    monkeypatch, tmp_path, outcome
):
    ready = tmp_path / "ready"
    service = Service(
        "RepeatedCancellationProxy",
        cmd=[
            sys.executable,
            "-c",
            "import pathlib, signal, sys, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "pathlib.Path(sys.argv[1]).touch(); time.sleep(60)",
            str(ready),
        ],
        config={"workers": 1},
    )
    monkeypatch.setattr(proxy, "get_current_service", service)
    monkeypatch.setattr(proxy.server_context, "worker_index", 1)
    processes = []
    open_process = anyio.open_process
    wait_for = asyncio.wait_for
    health_started = asyncio.Event()
    cleanup_waiting = asyncio.Event()

    async def capture_process(*args, **kwargs):
        process = await open_process(*args, **kwargs)
        processes.append(process)
        return process

    async def short_wait_for(awaitable, timeout):
        cleanup_waiting.set()
        return await wait_for(awaitable, min(timeout, 0.3))

    async def check_health(*args):
        with anyio.fail_after(5):
            while not ready.exists():
                await anyio.sleep(0.01)
        health_started.set()
        if outcome == "unhealthy":
            raise BentoMLConfigException("original health failure")
        if outcome == "cancelled":
            await asyncio.Event().wait()
        return True

    monkeypatch.setattr(proxy.anyio, "open_process", capture_process)
    monkeypatch.setattr(proxy.asyncio, "wait_for", short_wait_for)
    monkeypatch.setattr(proxy, "_check_health", check_health)
    app = proxy.create_proxy_app(service)

    async def run_lifespan():
        async with app.router.lifespan_context(app):
            pass

    task = asyncio.create_task(run_lifespan())
    cleanup_started = asyncio.create_task(cleanup_waiting.wait())

    try:
        await wait_for(health_started.wait(), 5)
        if outcome == "cancelled":
            task.cancel("original cancellation")
        done, _ = await asyncio.wait(
            (cleanup_started, task), timeout=5, return_when=asyncio.FIRST_COMPLETED
        )
        assert done, "Lifespan did not enter cleanup or finish"
        if cleanup_started in done:
            task.cancel("first cleanup cancellation")
            await asyncio.sleep(0)
            task.cancel("second cleanup cancellation")

        error = None
        try:
            await wait_for(task, 5)
        except (BentoMLConfigException, asyncio.CancelledError) as exc:
            error = exc

        assert processes[0].returncode == -signal.SIGKILL, repr(error)
        if outcome == "unhealthy":
            assert isinstance(error, BentoMLConfigException)
            assert str(error) == "original health failure"
        else:
            assert isinstance(error, asyncio.CancelledError)
            expected = (
                "original cancellation"
                if outcome == "cancelled"
                else "first cleanup cancellation"
            )
            assert str(error) == expected
    finally:
        cleanup_started.cancel()
        await asyncio.gather(cleanup_started, return_exceptions=True)
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        for process in processes:
            if process.returncode is None:
                process.kill()
                await process.wait()
