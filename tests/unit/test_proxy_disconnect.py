from __future__ import annotations

import asyncio
import typing as t

import aiohttp
import pytest
from aiohttp import web

from _bentoml_impl.server.proxy import create_proxy_app


class _DummyService:
    def __init__(self) -> None:
        self.config: dict[str, t.Any] = {"http": {"proxy_port": 8000}}

    def has_custom_command(self) -> bool:
        return True


def _build_app(session: aiohttp.ClientSession):
    app = create_proxy_app(_DummyService())  # type: ignore[arg-type]
    app.state.client = session
    return app


async def _start_upstream() -> tuple[web.AppRunner, str, dict[str, asyncio.Event]]:
    events = {
        "post_started": asyncio.Event(),
        "post_cancelled": asyncio.Event(),
        "post_completed": asyncio.Event(),
        "get_started": asyncio.Event(),
        "get_cancelled": asyncio.Event(),
        "get_completed": asyncio.Event(),
        "stream_started": asyncio.Event(),
        "stream_cancelled": asyncio.Event(),
        "upload_started": asyncio.Event(),
        "upload_cancelled": asyncio.Event(),
    }

    async def slow_post(request: web.Request) -> web.Response:
        await request.read()
        events["post_started"].set()
        for _ in range(75):
            if request.transport is None or request.transport.is_closing():
                events["post_cancelled"].set()
                raise asyncio.CancelledError
            await asyncio.sleep(0.02)
        events["post_completed"].set()
        return web.json_response({"content": "done"})

    async def fast_post(request: web.Request) -> web.Response:
        body = await request.read()
        return web.json_response({"echo": body.decode("utf-8")})

    async def slow_get(request: web.Request) -> web.Response:
        events["get_started"].set()
        for _ in range(75):
            if request.transport is None or request.transport.is_closing():
                events["get_cancelled"].set()
                raise asyncio.CancelledError
            await asyncio.sleep(0.02)
        events["get_completed"].set()
        return web.Response(text="ok")

    async def fast_get(request: web.Request) -> web.Response:
        return web.Response(text="hello")

    async def stream_post(request: web.Request) -> web.StreamResponse:
        await request.read()
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/plain"})
        await resp.prepare(request)
        events["stream_started"].set()
        try:
            await resp.write(b"chunk1\n")
            for _ in range(30):
                await asyncio.sleep(0.05)
                await resp.write(b"chunk\n")
        except (asyncio.CancelledError, ConnectionResetError):
            events["stream_cancelled"].set()
            raise
        return resp

    async def slow_upload(request: web.Request) -> web.Response:
        events["upload_started"].set()
        try:
            async for _ in request.content.iter_any():
                pass
        except (asyncio.CancelledError, ConnectionResetError):
            events["upload_cancelled"].set()
            raise
        return web.Response(text="uploaded")

    upstream = web.Application()
    upstream.router.add_post("/slow", slow_post)
    upstream.router.add_post("/fast", fast_post)
    upstream.router.add_get("/slow-get", slow_get)
    upstream.router.add_get("/fast-get", fast_get)
    upstream.router.add_post("/stream", stream_post)
    upstream.router.add_post("/upload", slow_upload)

    runner = web.AppRunner(upstream)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}", events


async def _run_asgi_disconnect_before_headers(
    app,
    *,
    method: str,
    path: str,
    body: bytes,
    started_event: asyncio.Event,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[list[dict[str, t.Any]], asyncio.Task[None]]:
    sent: list[dict[str, t.Any]] = []
    body_sent = False
    disconnect_ready = asyncio.Event()

    async def receive() -> dict[str, t.Any]:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect_ready.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, t.Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers or [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(started_event.wait(), timeout=2.0)
    disconnect_ready.set()
    return sent, task


async def _run_asgi_normal(
    app,
    *,
    method: str,
    path: str,
    body: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, bytes]:
    body_sent = False
    status = 0
    chunks: list[bytes] = []
    done = asyncio.Event()

    async def receive() -> dict[str, t.Any]:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await done.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, t.Any]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                done.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers or [],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=2.0)
    return status, b"".join(chunks)


@pytest.mark.asyncio
async def test_proxy_cancels_upstream_post_on_disconnect_before_headers():
    runner, base_url, events = await _start_upstream()
    try:
        async with aiohttp.ClientSession(base_url=base_url) as session:
            app = _build_app(session)
            sent, task = await _run_asgi_disconnect_before_headers(
                app,
                method="POST",
                path="/slow",
                body=b'{"prompt":"hi"}',
                started_event=events["post_started"],
            )
            await asyncio.wait_for(task, timeout=0.8)
            await asyncio.wait_for(events["post_cancelled"].wait(), timeout=0.8)
            assert not events["post_completed"].is_set()
            assert sent[0]["status"] == 499
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_proxy_cancels_upstream_get_on_disconnect_before_headers():
    runner, base_url, events = await _start_upstream()
    try:
        async with aiohttp.ClientSession(base_url=base_url) as session:
            app = _build_app(session)
            sent, task = await _run_asgi_disconnect_before_headers(
                app,
                method="GET",
                path="/slow-get",
                body=b"",
                started_event=events["get_started"],
                headers=[],
            )
            await asyncio.wait_for(task, timeout=0.8)
            await asyncio.wait_for(events["get_cancelled"].wait(), timeout=0.8)
            assert not events["get_completed"].is_set()
            assert sent[0]["status"] == 499
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_proxy_cancels_upstream_post_content_length_zero_on_disconnect():
    runner, base_url, events = await _start_upstream()
    try:
        async with aiohttp.ClientSession(base_url=base_url) as session:
            app = _build_app(session)
            sent, task = await _run_asgi_disconnect_before_headers(
                app,
                method="POST",
                path="/slow",
                body=b"",
                started_event=events["post_started"],
                headers=[(b"content-length", b"0")],
            )
            await asyncio.wait_for(task, timeout=0.8)
            await asyncio.wait_for(events["post_cancelled"].wait(), timeout=0.8)
            assert not events["post_completed"].is_set()
            assert sent[0]["status"] == 499
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_proxy_normal_post_and_get():
    runner, base_url, _ = await _start_upstream()
    try:
        async with aiohttp.ClientSession(base_url=base_url) as session:
            app = _build_app(session)
            status, body = await _run_asgi_normal(
                app,
                method="POST",
                path="/fast",
                body=b"ping",
                headers=[(b"content-type", b"text/plain")],
            )
            assert status == 200
            assert b'"ping"' in body

            status, body = await _run_asgi_normal(app, method="GET", path="/fast-get")
            assert status == 200
            assert body == b"hello"
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_proxy_streaming_cancels_upstream_on_disconnect():
    runner, base_url, events = await _start_upstream()
    try:
        async with aiohttp.ClientSession(base_url=base_url) as session:
            app = _build_app(session)
            body_sent = False
            got_chunk = asyncio.Event()
            disconnect_ready = asyncio.Event()

            async def receive() -> dict[str, t.Any]:
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": b"{}", "more_body": False}
                await disconnect_ready.wait()
                return {"type": "http.disconnect"}

            async def send(message: dict[str, t.Any]) -> None:
                if message["type"] == "http.response.body" and message.get("body"):
                    got_chunk.set()

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/stream",
                "raw_path": b"/stream",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 8000),
            }
            task = asyncio.create_task(app(scope, receive, send))
            await asyncio.wait_for(got_chunk.wait(), timeout=2.0)
            disconnect_ready.set()
            await asyncio.wait_for(task, timeout=0.8)
            await asyncio.wait_for(events["stream_cancelled"].wait(), timeout=0.8)
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_proxy_external_cancellation_propagates():
    runner, base_url, events = await _start_upstream()
    try:
        async with aiohttp.ClientSession(base_url=base_url) as session:
            app = _build_app(session)
            body_sent = False
            never = asyncio.Event()

            async def receive() -> dict[str, t.Any]:
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": b"{}", "more_body": False}
                await never.wait()
                return {"type": "http.disconnect"}

            async def send(message: dict[str, t.Any]) -> None:
                pass

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/slow",
                "raw_path": b"/slow",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 8000),
            }
            task = asyncio.create_task(app(scope, receive, send))
            await asyncio.wait_for(events["post_started"].wait(), timeout=2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=0.8)
            await asyncio.wait_for(events["post_cancelled"].wait(), timeout=0.8)
            assert not events["post_completed"].is_set()
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_proxy_disconnect_during_body_upload_returns_499():
    runner, base_url, events = await _start_upstream()
    try:
        async with aiohttp.ClientSession(base_url=base_url) as session:
            app = _build_app(session)
            sent: list[dict[str, t.Any]] = []
            step = 0

            async def receive() -> dict[str, t.Any]:
                nonlocal step
                step += 1
                if step == 1:
                    return {"type": "http.request", "body": b"part1", "more_body": True}
                await asyncio.wait_for(events["upload_started"].wait(), timeout=2.0)
                return {"type": "http.disconnect"}

            async def send(message: dict[str, t.Any]) -> None:
                sent.append(message)

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/upload",
                "raw_path": b"/upload",
                "query_string": b"",
                "headers": [(b"content-type", b"application/octet-stream")],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 8000),
            }
            await asyncio.wait_for(app(scope, receive, send), timeout=1.0)
            await asyncio.wait_for(events["upload_cancelled"].wait(), timeout=0.8)
            assert sent[0]["status"] == 499
    finally:
        await runner.cleanup()
