from __future__ import annotations

import asyncio
import pickle
import typing as t

import numpy as np
import pydantic
import pytest

import bentoml
from _bentoml_impl.client.proxy2 import AsyncClient
from _bentoml_impl.serde import JSONSerde
from _bentoml_impl.serde import PickleSerde

PICKLE = "application/vnd.bentoml+pickle"


class Item(pydantic.BaseModel):
    index: int


@bentoml.service(metrics={"enabled": False})
class Streams:
    @bentoml.api
    async def ints(self) -> t.AsyncGenerator[int, None]:
        for i in range(5):
            yield i

    @bentoml.api
    def models(self) -> t.Generator[Item, None, None]:
        for i in range(5):
            yield Item(index=i)

    @bentoml.api
    async def arrays(self) -> t.AsyncGenerator[np.ndarray, None]:
        for i in range(3):
            yield np.full((100, 100), i)

    @bentoml.api
    def sync_arrays(self) -> t.Generator[np.ndarray, None, None]:
        for i in range(3):
            yield np.full((100, 100), i)


async def read_stream(
    name: str, chunks: list[bytes], media_type: str = PICKLE, write_size: int = 1 << 20
) -> list[t.Any]:
    """Serve the chunks with full control of how the bytes are split into writes"""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        await reader.readuntil(b"\r\n\r\n")
        body = b"".join(b"%X\r\n%b\r\n" % (len(c), c) for c in chunks)
        writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
        for start in range(0, len(body), write_size):
            writer.write(body[start : start + write_size])
            await writer.drain()
            await asyncio.sleep(0)
        writer.write(b"0\r\n\r\n")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    host, port = server.sockets[0].getsockname()
    client = AsyncClient(
        f"http://{host}:{port}",
        service=Streams,
        media_type=media_type,
        server_ready_timeout=0,
    )
    async with server, client:
        return [item async for item in client.call(name)]


@pytest.mark.asyncio
@pytest.mark.parametrize("write_size", [1 << 20, 7], ids=["merged", "split"])
async def test_items_are_independent_of_reads(write_size: int) -> None:
    pickled = [pickle.dumps(i) for i in range(50)]
    assert await read_stream("ints", pickled, write_size=write_size) == list(range(50))
    encoded = [str(i).encode() for i in range(50)]
    assert await read_stream(
        "ints", encoded, "application/json", write_size=write_size
    ) == list(range(50))


@pytest.mark.asyncio
async def test_items_larger_than_a_read() -> None:
    arrays = [np.full((300, 300), i) for i in range(3)]
    result = await read_stream("arrays", [pickle.dumps(a, protocol=5) for a in arrays])
    assert len(result) == 3
    for actual, expected in zip(result, arrays):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("serde", [PickleSerde(), JSONSerde()])
@pytest.mark.parametrize("name", ["arrays", "sync_arrays"])
async def test_server_sends_one_chunk_per_item(
    name: str, serde: PickleSerde | JSONSerde
) -> None:
    spec = Streams.apis[name].output_spec
    response = await spec.to_http_response(getattr(Streams.inner(), name)(), serde)
    chunks = [chunk async for chunk in response.body_iterator]  # type: ignore
    assert len(chunks) == 3
    for i, item in enumerate(await read_stream("arrays", chunks, serde.media_type)):
        np.testing.assert_array_equal(item, np.full((100, 100), i))


@pytest.mark.asyncio
@pytest.mark.parametrize("media_type", [PICKLE, "application/json"])
async def test_streams_of_service(media_type: str) -> None:
    app = Streams.to_asgi(is_main=False)
    async with app.router.lifespan_context(app):
        client = AsyncClient(
            "http://127.0.0.1:3000", service=Streams, app=app, media_type=media_type
        )
        async with client:
            assert [i async for i in client.call("ints")] == list(range(5))
            models = [m.index async for m in client.call("models")]
            assert models == list(range(5))
            for name in ("arrays", "sync_arrays"):
                arrays = [a async for a in client.call(name)]
                assert [a[0, 0] for a in arrays] == [0, 1, 2]
