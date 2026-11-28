from typing import AsyncIterator

import httpx
import pytest

from bentoml import AsyncHTTPClient


class TrackedStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"first"
        yield b"second"

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_early", [True, False], ids=["close-early", "exhaust"])
async def test_async_http_client_closes_stream(stop_early: bool) -> None:
    body = TrackedStream()

    async def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/schema.json":
            return httpx.Response(
                200,
                json={
                    "routes": [
                        {
                            "name": "stream_data",
                            "route": "/stream_data",
                            "input": {"type": "object", "properties": {}},
                            "output": {"type": "string", "is_stream": True},
                        }
                    ]
                },
            )
        assert request.url.path == "/stream_data"
        return httpx.Response(200, stream=body, headers={"content-type": "text/plain"})

    client = AsyncHTTPClient("http://testserver", server_ready_timeout=0)
    client.client = httpx.AsyncClient(
        base_url=client.url, transport=httpx.MockTransport(respond)
    )
    async with client:
        stream = client.stream_data()
        assert await stream.__anext__() == "first"
        assert not body.closed
        if stop_early:
            await stream.aclose()
        else:
            assert [chunk async for chunk in stream] == ["second"]
        assert body.closed
