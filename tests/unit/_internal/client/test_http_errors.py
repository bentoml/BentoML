from http import HTTPStatus

import pytest
from aiohttp import web
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

import bentoml
from _bentoml_impl.client.http import AsyncHTTPClient
from _bentoml_impl.client.http import SyncHTTPClient
from _bentoml_impl.client.proxy2 import AsyncClient
from bentoml.exceptions import BentoMLException
from bentoml.exceptions import NotFound

SCHEMA = {
    "routes": [
        {
            "name": name,
            "route": f"/{name}",
            "input": {"properties": {}},
            "output": {},
        }
        for name in ("predict", "missing")
    ]
}
GATEWAY_ERROR = "Upstream response rejected by gateway"


@pytest.fixture
def error_app() -> Starlette:
    async def schema(_: Request) -> JSONResponse:
        return JSONResponse(SCHEMA)

    async def proxy_error(_: Request) -> PlainTextResponse:
        return PlainTextResponse(GATEWAY_ERROR, status_code=520)

    async def missing(_: Request) -> PlainTextResponse:
        return PlainTextResponse("Model not found", status_code=404)

    return Starlette(
        routes=[
            Route("/schema.json", schema),
            Route("/predict", proxy_error, methods=["POST"]),
            Route("/missing", missing, methods=["POST"]),
        ]
    )


def test_sync_client_preserves_custom_error_status(error_app: Starlette) -> None:
    with SyncHTTPClient("http://localhost", app=error_app) as client:
        with pytest.raises(BentoMLException, match=GATEWAY_ERROR) as proxy_error:
            client.call("predict")
        with pytest.raises(NotFound, match="Model not found") as missing:
            client.call("missing")

    assert proxy_error.value.error_code == 520
    assert missing.value.error_code is HTTPStatus.NOT_FOUND


@pytest.mark.asyncio
async def test_async_client_preserves_custom_error_status(
    error_app: Starlette,
) -> None:
    async with AsyncHTTPClient("http://localhost", app=error_app) as client:
        await check_async_errors(client)


@pytest.mark.asyncio
async def test_aiohttp_proxy_preserves_custom_error_status() -> None:
    async def schema(_: web.Request) -> web.Response:
        return web.json_response(SCHEMA)

    async def proxy_error(_: web.Request) -> web.Response:
        return web.Response(text=GATEWAY_ERROR, status=520)

    async def missing(_: web.Request) -> web.Response:
        return web.Response(text="Model not found", status=404)

    app = web.Application()
    app.add_routes(
        [
            web.get("/schema.json", schema),
            web.post("/predict", proxy_error),
            web.post("/missing", missing),
        ]
    )
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        host, port = runner.addresses[0]
        async with AsyncClient(
            f"http://{host}:{port}", server_ready_timeout=0
        ) as client:
            await check_async_errors(client)
    finally:
        await runner.cleanup()


async def check_async_errors(client: AsyncHTTPClient | AsyncClient) -> None:
    with pytest.raises(BentoMLException, match=GATEWAY_ERROR) as proxy_error:
        await client.call("predict")
    with pytest.raises(NotFound, match="Model not found") as missing:
        await client.call("missing")

    assert proxy_error.value.error_code == 520
    assert missing.value.error_code is HTTPStatus.NOT_FOUND


def test_service_preserves_custom_bento_error_status() -> None:
    @bentoml.service(metrics={"enabled": False})
    class Gateway:
        @bentoml.api
        def predict(self) -> str:
            raise BentoMLException(GATEWAY_ERROR, error_code=520)

    with TestClient(Gateway.to_asgi()) as client:
        assert client.post("/predict", json={}).status_code == 520
