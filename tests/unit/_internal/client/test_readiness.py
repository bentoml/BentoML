import asyncio
from http import HTTPStatus

import pytest

from _bentoml_impl.client.proxy2 import AsyncClient


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "ready"),
    [(HTTPStatus.OK, True), (HTTPStatus.SERVICE_UNAVAILABLE, False)],
)
async def test_is_ready_releases_unread_response(status: HTTPStatus, ready: bool):
    closed = asyncio.Event()

    async def handle_request(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            await reader.readuntil(b"\r\n\r\n")
            # The probe only needs the status. Leave part of the body pending to
            # ensure the connection is released without waiting for the rest.
            writer.write(
                (
                    f"HTTP/1.1 {status.value} {status.phrase}\r\n"
                    "Content-Length: 12\r\n\r\n"
                    "partial"
                ).encode("ascii")
            )
            await writer.drain()
            await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()
            closed.set()

    server = await asyncio.start_server(handle_request, "127.0.0.1", 0)
    async with server:
        port = server.sockets[0].getsockname()[1]
        client = AsyncClient(f"http://127.0.0.1:{port}", server_ready_timeout=0)
        try:
            assert await client.is_ready(timeout=5) is ready
            await asyncio.wait_for(closed.wait(), timeout=1)
        finally:
            await client.close()
            await asyncio.wait_for(closed.wait(), timeout=1)
