from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from bentoml._internal.server.runner_app import stream_encoder
from bentoml.io import SSE

if TYPE_CHECKING:
    from typing import AsyncGenerator
    from typing import AsyncIterator


async def reverse_proxy(
    iterator: AsyncIterator[bytes],
    chunk_size: int = 5,
) -> AsyncGenerator[bytes, None]:
    """
    A function that will split the data into chunks. This is a mimic of a
    real HTTP reverse proxy that will split the data into chunks.
    """
    async for data in iterator:
        if len(data) > chunk_size:
            while data:
                yield data[:chunk_size]
                data = data[chunk_size:]
        else:
            yield data


async def stream_decoder(
    iterator: AsyncIterator[bytes],
) -> AsyncGenerator[str, None]:
    """
    Converting bytes to string
    """
    async for data in iterator:
        yield data.decode("utf-8")


@pytest.mark.asyncio  # type: ignore
async def test_sse():
    # \n\n is a forbidden sequence in SSE
    test_datas = [
        SSE(data=""),
        SSE(data=" "),
        SSE(data=":"),
        SSE(data="long data i am longer than buffer"),
        SSE(data="my data", event="my event"),
        SSE(data="my data", id="a123cbx"),
        SSE(data="my data", retry=123),
        SSE(data="my data", event="my event", id="a123cbx", retry=123),
        SSE(data="my data\nanother line", event="my event", id="a123cbx", retry=123),
        SSE(
            data="my data\nanother line\nand another line",
            event="my event",
            id="a123cbx",
            retry=123,
        ),
    ]

    async def runner_func():
        for data in test_datas:
            yield data.marshal()

    runner_iterator = stream_decoder(
        reverse_proxy(stream_encoder(runner_func()), chunk_size=5)
    )

    async def api_server_func() -> AsyncGenerator[SSE, None]:
        async for data in SSE.from_iterator(runner_iterator):
            yield data

    results = [data async for data in api_server_func()]
    expected_results = [data for data in test_datas]
    assert results == expected_results


async def _collect_sse(chunks: list[str]) -> list[SSE]:
    async def iterator() -> AsyncIterator[str]:
        for chunk in chunks:
            yield chunk

    return [event async for event in SSE.from_iterator(iterator())]


@pytest.mark.asyncio  # type: ignore
async def test_sse_from_iterator_multiple_events_in_one_chunk():
    # A proxy may coalesce several events into a single chunk; none of
    # them may be dropped.
    chunk = SSE(data="first").marshal() + SSE(data="second").marshal()
    results = await _collect_sse([chunk, SSE(data="third").marshal()])
    assert results == [SSE(data="first"), SSE(data="second"), SSE(data="third")]


@pytest.mark.asyncio  # type: ignore
async def test_sse_from_iterator_crlf_and_split_chunks():
    # CRLF line endings, including a "\r\n" split across two chunks.
    results = await _collect_sse(["data: hello\r", "\n\r\n", "data: world\r\n\r\n"])
    assert results == [SSE(data="hello"), SSE(data="world")]


@pytest.mark.asyncio  # type: ignore
async def test_sse_from_iterator_char_by_char():
    payload = SSE(data="a\nb", event="greeting", id="1", retry=100).marshal()
    payload += SSE(data="").marshal()
    results = await _collect_sse(list(payload))
    assert results == [
        SSE(data="a\nb", event="greeting", id="1", retry=100),
        SSE(data=""),
    ]


@pytest.mark.asyncio  # type: ignore
async def test_sse_from_iterator_ignores_comments_and_unknown_fields():
    results = await _collect_sse(
        [": heartbeat\n\n", "unknown: field\ndata:hello\nretry: soon\n\n"]
    )
    assert results == [SSE(data="hello")]


def test_sse_marshal_rejects_newline_in_id():
    with pytest.raises(Exception, match="SSE id should not contain new line"):
        SSE(data="hello", id="a\ndata: injected").marshal()
