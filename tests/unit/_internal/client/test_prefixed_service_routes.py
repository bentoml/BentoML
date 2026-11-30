import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

import bentoml
from _bentoml_impl.client.http import AsyncHTTPClient
from _bentoml_impl.client.http import SyncHTTPClient
from bentoml.container import BentoMLContainer


@bentoml.service(path_prefix="/text", metrics={"enabled": False})
class TextWorker:
    @bentoml.api(route="/predict")
    async def generate(self, text: str) -> str:
        return text

    @bentoml.api
    async def through_self_proxy(self, text: str) -> str:
        return await self.to_async.generate(text=text)


@pytest.fixture
def upstream_app(service_root: str) -> Starlette:
    async def predict(request: Request) -> PlainTextResponse:
        return PlainTextResponse((await request.json())["text"])

    async def ready(_: Request) -> PlainTextResponse:
        return PlainTextResponse("ready")

    return Starlette(
        routes=[
            Route(f"{service_root}/predict", predict, methods=["POST"]),
            Route(f"{service_root}/readyz", ready),
        ]
    )


@pytest.mark.parametrize(
    ("base_path", "service_root"),
    [
        ("", "/text"),
        ("/text", "/text"),
        ("/proxy", "/proxy/text"),
        ("/proxy/text/", "/proxy/text"),
        ("/notext", "/notext/text"),
    ],
)
def test_synchronous_known_service_client_uses_prefixed_route(
    base_path: str, upstream_app: Starlette
) -> None:
    with SyncHTTPClient(
        f"http://localhost{base_path}", service=TextWorker, app=upstream_app
    ) as client:
        assert client.call("generate", text="generated text") == "generated text"
        assert client.is_ready()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_path", "service_root"),
    [("", "/text"), ("/proxy/text", "/proxy/text")],
)
async def test_asynchronous_known_service_client_uses_prefixed_route(
    base_path: str, upstream_app: Starlette
) -> None:
    async with AsyncHTTPClient(
        f"http://localhost{base_path}", service=TextWorker, app=upstream_app
    ) as client:
        assert await client.call("generate", text="generated text") == "generated text"
        assert await client.is_ready()


def test_prefixed_service_can_call_its_own_api() -> None:
    config = BentoMLContainer.config.get()
    try:
        with TestClient(TextWorker.to_asgi()) as client:
            response = client.post(
                "/text/through_self_proxy", json={"text": "generated text"}
            )
        assert response.status_code == 200
        assert response.text == "generated text"
    finally:
        BentoMLContainer.config.set(config)
