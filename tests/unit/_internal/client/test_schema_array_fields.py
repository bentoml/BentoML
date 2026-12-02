from __future__ import annotations

import typing as t

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from _bentoml_impl.client.http import AsyncHTTPClient
from _bentoml_impl.client.http import SyncHTTPClient
from _bentoml_impl.client.proxy2 import AsyncClient

# JSON schema of ``def add(self, pt: Tuple[int, int]) -> int``. Pydantic emits
# ``prefixItems`` (and no ``items``) for a fixed-length tuple.
ADD_SCHEMA: dict[str, t.Any] = {
    "routes": [
        {
            "name": "add",
            "route": "/add",
            "input": {
                "properties": {
                    "pt": {
                        "maxItems": 2,
                        "minItems": 2,
                        "prefixItems": [{"type": "integer"}, {"type": "integer"}],
                        "title": "Pt",
                        "type": "array",
                    }
                },
                "required": ["pt"],
                "title": "Input",
                "type": "object",
            },
            "output": {"title": "Output", "type": "integer"},
        }
    ]
}


def make_app() -> Starlette:
    async def schema(request: Request) -> JSONResponse:
        return JSONResponse(ADD_SCHEMA)

    async def add(request: Request) -> JSONResponse:
        body = await request.json()
        return JSONResponse(sum(body["pt"]))

    return Starlette(
        routes=[
            Route("/schema.json", schema),
            Route("/add", add, methods=["POST"]),
        ]
    )


def test_sync_http_client_tuple_argument() -> None:
    with SyncHTTPClient("http://127.0.0.1:3000", app=make_app()) as client:
        assert client.add(pt=(1, 2)) == 3


@pytest.mark.asyncio
async def test_async_http_client_tuple_argument() -> None:
    async with AsyncHTTPClient("http://127.0.0.1:3000", app=make_app()) as client:
        assert await client.add(pt=(1, 2)) == 3


@pytest.mark.asyncio
async def test_aiohttp_async_client_tuple_argument() -> None:
    async with AsyncClient("http://127.0.0.1:3000", app=make_app()) as client:
        assert await client.add(pt=(1, 2)) == 3
