import asyncio
from collections.abc import AsyncIterator
from collections.abc import Iterator

import httpx
import pytest
from aiohttp import web

import bentoml
from _bentoml_impl.client.http import HTTPClient
from _bentoml_impl.client.proxy2 import AsyncClient as DependencyClient

TEXT = "before € after"
CHUNKS = (b"before \xe2", b"\x82", b"\xac after")


@bentoml.service
class TextStreamService:
    @bentoml.api
    def text_stream(self) -> Iterator[str]:
        yield TEXT

    @bentoml.api
    def binary_stream(self) -> Iterator[bytes]:
        yield from CHUNKS


class ChunkStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    def __iter__(self) -> Iterator[bytes]:
        yield from self.chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk


@pytest.fixture
def wire_chunks() -> list[bytes]:
    return list(CHUNKS)


@pytest.fixture
def httpx_text_transport(
    monkeypatch: pytest.MonkeyPatch, wire_chunks: list[bytes]
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/schema.json":
            return httpx.Response(200, json=TextStreamService.schema())
        assert request.url.path in {"/text_stream", "/binary_stream"}
        return httpx.Response(200, stream=ChunkStream(wire_chunks))

    def make_client(client_cls, url, headers, timeout, app=None):
        return client_cls(
            base_url=url,
            headers=headers,
            timeout=timeout,
            transport=httpx.MockTransport(handle),
        )

    monkeypatch.setattr(HTTPClient, "_make_client", staticmethod(make_client))


def test_sync_http_text_stream_decodes_split_character(httpx_text_transport) -> None:
    with bentoml.SyncHTTPClient("http://localhost", server_ready_timeout=0) as client:
        assert list(client.text_stream()) == ["before ", "€ after"]


@pytest.mark.asyncio
async def test_async_http_text_stream_decodes_split_character(
    httpx_text_transport,
) -> None:
    async with bentoml.AsyncHTTPClient(
        "http://localhost", server_ready_timeout=0
    ) as client:
        assert [part async for part in client.text_stream()] == ["before ", "€ after"]


def test_sync_http_binary_stream_keeps_split_bytes(httpx_text_transport) -> None:
    with bentoml.SyncHTTPClient("http://localhost", server_ready_timeout=0) as client:
        assert list(client.binary_stream()) == list(CHUNKS)


def test_sync_http_text_stream_rejects_incomplete_utf8_at_eof(
    httpx_text_transport, wire_chunks: list[bytes]
) -> None:
    wire_chunks[:] = [CHUNKS[0]]
    with bentoml.SyncHTTPClient("http://localhost", server_ready_timeout=0) as client:
        with pytest.raises(UnicodeDecodeError):
            list(client.text_stream())


@pytest.mark.asyncio
async def test_dependency_text_stream_decodes_split_character(
    unused_tcp_port: int,
) -> None:
    continue_stream = asyncio.Event()

    async def stream_handler(request: web.Request) -> web.StreamResponse:
        await request.read()
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(CHUNKS[0])
        await asyncio.wait_for(continue_stream.wait(), timeout=5)
        for chunk in CHUNKS[1:]:
            await response.write(chunk)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/text_stream", stream_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", unused_tcp_port)
        await site.start()
        async with DependencyClient(
            f"http://127.0.0.1:{unused_tcp_port}",
            service=TextStreamService,
            server_ready_timeout=0,
        ) as client:
            stream = client.text_stream()
            try:
                part = await asyncio.wait_for(stream.__anext__(), timeout=5)
            finally:
                continue_stream.set()
            parts = [part, *[value async for value in stream]]
            assert parts == ["before ", "€ after"]
    finally:
        await runner.cleanup()
