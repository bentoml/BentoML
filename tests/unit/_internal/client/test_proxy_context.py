import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from _bentoml_impl.client import RemoteProxy
from bentoml.exceptions import BentoMLException


@pytest.fixture
def proxy() -> RemoteProxy:
    async def schema(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "routes": [
                    {
                        "name": "predict",
                        "route": "/predict",
                        "input": {"properties": {}},
                        "output": {"type": "string"},
                    }
                ]
            }
        )

    async def predict(_: Request) -> PlainTextResponse:
        return PlainTextResponse("prediction")

    app = Starlette(
        routes=[
            Route("/schema.json", schema),
            Route("/predict", predict, methods=["POST"]),
        ]
    )
    return RemoteProxy("http://127.0.0.1:3000", app=app, media_type="application/json")


@pytest.mark.asyncio
@pytest.mark.parametrize("body_raises", [False, True])
async def test_remote_proxy_closes_session_on_context_exit(
    proxy: RemoteProxy, body_raises: bool
) -> None:
    manager = proxy.to_async._session_manager

    async def use_proxy() -> None:
        async with proxy as entered:
            assert entered is proxy
            assert await entered.to_async.call("predict") == "prediction"
            assert manager._session is not None
            assert not manager._session.closed
            if body_raises:
                raise RuntimeError("consumer failed")

    try:
        if body_raises:
            with pytest.raises(RuntimeError, match="consumer failed"):
                await use_proxy()
        else:
            await use_proxy()

        assert manager._session is None
    finally:
        await proxy.close()


@pytest.mark.asyncio
async def test_remote_proxy_closes_session_on_failed_startup() -> None:
    async def rejected_schema(_: Request) -> PlainTextResponse:
        return PlainTextResponse("temporarily unavailable", status_code=503)

    app = Starlette(routes=[Route("/schema.json", rejected_schema)])
    proxy = RemoteProxy("http://127.0.0.1:3000", app=app, media_type="application/json")
    try:
        # Service startup itself calls __aenter__ directly for dependencies.
        with pytest.raises(BentoMLException, match="Failed to fetch schema"):
            await proxy.__aenter__()
        assert proxy.to_async._session_manager._session is None
    finally:
        await proxy.close()
