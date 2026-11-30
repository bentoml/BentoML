import asyncio
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from bentoml._internal.configuration.containers import BentoMLContainer
from bentoml.legacy import Runnable
from bentoml.legacy import Runner


@asynccontextmanager
async def remote_stream(first_chunk, remaining):
    resume = asyncio.Event()

    async def respond(request):
        await request.read()
        response = web.StreamResponse(
            headers={"Content-Type": "text/plain; charset=utf-8"}
        )
        await response.prepare(request)
        await response.write(first_chunk)
        # Keep the first HTTP read separate without relying on a timed delay.
        await resume.wait()
        try:
            await response.write(remaining)
            await response.write_eof()
        except ConnectionResetError:
            pass
        return response

    class StreamingRunnable(Runnable):
        @Runnable.method
        def generate(self, text):
            yield text

    app = web.Application()
    app.router.add_post("/generate", respond)
    async with TestServer(app) as server:
        runner = Runner(StreamingRunnable, name="streaming_runner")
        previous_mapping = BentoMLContainer.remote_runner_mapping.get()
        BentoMLContainer.remote_runner_mapping.set(
            {runner.name: f"tcp://{server.host}:{server.port}"}
        )
        runner.init_client()
        stream = runner.generate.async_stream("input")
        try:
            yield stream, resume
        finally:
            resume.set()
            await stream.aclose()
            await runner._runner_handle._reset_client()
            BentoMLContainer.remote_runner_mapping.set(previous_mapping)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_chunk,remaining,expected",
    [
        (b"prefix \xc3", b"\xa9 done", "é done"),
        (b"prefix \xe7", b"\x95\x8c done", "界 done"),
        (b"prefix \xe7\x95", b"\x8c done", "界 done"),
        (b"prefix \xf0", b"\x9f\x99\x82 done", "🙂 done"),
        (b"prefix \xf0\x9f", b"\x99\x82 done", "🙂 done"),
        (b"prefix \xf0\x9f\x99", b"\x82 done", "🙂 done"),
        (b"prefix ", b"ASCII done", "ASCII done"),
    ],
)
async def test_remote_stream_preserves_split_utf8(first_chunk, remaining, expected):
    async with remote_stream(first_chunk, remaining) as (stream, resume):
        assert await asyncio.wait_for(stream.__anext__(), timeout=5) == "prefix "
        resume.set()
        assert "".join([chunk async for chunk in stream]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("remaining", [b"\xff", b"\xf0\x9f"])
async def test_remote_stream_rejects_invalid_or_truncated_utf8(remaining):
    async with remote_stream(b"prefix ", remaining) as (stream, resume):
        assert await asyncio.wait_for(stream.__anext__(), timeout=5) == "prefix "
        resume.set()
        with pytest.raises(UnicodeDecodeError):
            await asyncio.wait_for(stream.__anext__(), timeout=5)


@pytest.mark.asyncio
async def test_remote_stream_can_close_with_buffered_utf8():
    async with remote_stream(b"prefix \xf0", b"\x9f\x99\x82 done") as (stream, _):
        assert await asyncio.wait_for(stream.__anext__(), timeout=5) == "prefix "
        await stream.aclose()


@pytest.mark.asyncio
async def test_remote_stream_empty_response():
    async with remote_stream(b"", b"") as (stream, resume):
        resume.set()
        assert [chunk async for chunk in stream] == []
