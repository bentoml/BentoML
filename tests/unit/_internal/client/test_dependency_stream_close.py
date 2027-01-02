from __future__ import annotations

import asyncio
import typing as t

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

import bentoml
from _bentoml_impl.client.proxy2 import AsyncClient


@bentoml.service
class LLM:
    @bentoml.api
    async def generate(self) -> t.AsyncGenerator[str, None]:
        yield "token"


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["aclose", "break", "cancel"])
async def test_connection_is_closed_when_reader_stops(how: str) -> None:
    disconnected = asyncio.Event()

    async def generate(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse()
        await resp.prepare(request)
        await resp.write(b"token")
        try:
            while request.transport is not None:
                await asyncio.sleep(0.01)
        finally:  # the handler can also be cancelled when the client disconnects
            disconnected.set()
        return resp

    app = web.Application()
    app.router.add_post("/generate", generate)
    async with TestServer(app) as server:
        client = AsyncClient(
            str(server.make_url("/")), service=LLM, server_ready_timeout=0
        )
        async with client:
            stream = client.call("generate")
            if how == "aclose":
                assert await stream.__anext__() == "token"
                await stream.aclose()
            elif how == "break":
                async for token in stream:
                    assert token == "token"
                    break
                del stream
            else:
                assert await stream.__anext__() == "token"
                task = asyncio.ensure_future(stream.__anext__())
                await asyncio.sleep(0.05)  # the task is waiting for the next token
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            # The client is still open, only the connection of the stream is closed
            await asyncio.wait_for(disconnected.wait(), 2)


@pytest.mark.asyncio
async def test_connection_is_reused_when_stream_is_exhausted() -> None:
    peers: list[t.Any] = []

    async def generate(request: web.Request) -> web.StreamResponse:
        assert request.transport is not None
        peers.append(request.transport.get_extra_info("peername"))
        resp = web.StreamResponse()
        await resp.prepare(request)
        await resp.write(b"token")
        return resp

    app = web.Application()
    app.router.add_post("/generate", generate)
    async with TestServer(app) as server:
        client = AsyncClient(
            str(server.make_url("/")), service=LLM, server_ready_timeout=0
        )
        async with client:
            for _ in range(2):
                assert [x async for x in client.call("generate")] == ["token"]
    assert peers[0] == peers[1]
