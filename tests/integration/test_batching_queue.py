from __future__ import annotations

import asyncio
from http import HTTPStatus

import httpx
import pytest

import bentoml
from _bentoml_impl.client.proxy2 import SessionManager
from bentoml._internal.container import BentoMLContainer
from bentoml.exceptions import BatchQueueFull
from bentoml.exceptions import BatchQueueTimeout


@pytest.mark.asyncio
async def test_batching_through_dependency_and_async_http_client(monkeypatch):
    sizes: list[int] = []

    class BaseModel:
        def __init_subclass__(cls) -> None:
            super().__init_subclass__()
            cls.predict = bentoml.api(
                batchable=True,
                max_batch_size=16,
                max_latency_ms=1,
                max_batch_wait_ms=0,
                queue_policy="wait",
                max_queue_items=64,
            )(cls.predict)

        async def predict(self, images: list[str]) -> list[str]:
            sizes.append(len(images))
            await asyncio.sleep(0)
            return [image.upper() for image in images]

    @bentoml.service(metrics={"namespace": "batching_test_model"})
    class Model(BaseModel):
        @bentoml.api(
            batchable=True,
            max_batch_size=16,
            max_batch_wait_ms=1000,
            queue_policy="wait",
            queue_timeout_ms=10,
            max_queue_items=64,
        )
        async def expires(self, images: list[str]) -> list[str]:
            raise AssertionError(
                "A partial batch should expire before its window closes"
            )

    @bentoml.service(metrics={"namespace": "batching_test_wrapper"})
    class Wrapper:
        model = bentoml.depends(Model)

        @bentoml.api
        async def predict(self, images: list[str]) -> list[str]:
            return await self.model.to_async.predict(images)

        @bentoml.api
        async def expires(self, images: list[str]) -> list[str]:
            return await self.model.to_async.expires(images)

    model_app = Model.to_asgi(is_main=False)
    wrapper_app = Wrapper.to_asgi()
    make_client = SessionManager._make_client

    def route_model_requests(manager: SessionManager):
        if manager._parsed_url.hostname == "model.test":
            manager._app = model_app
        return make_client(manager)

    # Use both HTTP transports via ASGI rather than opening network ports.
    monkeypatch.setattr(SessionManager, "_make_client", route_model_requests)
    with BentoMLContainer.remote_runner_mapping.patch({"Model": "http://model.test"}):
        async with (
            model_app.router.lifespan_context(model_app),
            wrapper_app.router.lifespan_context(wrapper_app),
        ):
            client = bentoml.AsyncHTTPClient(
                "http://wrapper.test", server_ready_timeout=0
            )
            client.app = wrapper_app
            async with client:
                results = await asyncio.gather(
                    *(client.predict(images=[f"image-{index}"]) for index in range(16))
                )
                assert results == [[f"IMAGE-{index}"] for index in range(16)]
                assert sum(sizes) == 16

                images = [f"image-{index}" for index in range(35)]
                assert await client.predict(images=images) == [
                    s.upper() for s in images
                ]
                assert sizes[-3:] == [16, 16, 3]

                with pytest.raises(BatchQueueFull) as full:
                    await client.predict(images=["image"] * 65)
                assert full.value.error_code == HTTPStatus.TOO_MANY_REQUESTS
                assert full.value.reason == "batch_queue_full"

                with pytest.raises(BatchQueueTimeout) as timeout:
                    await client.expires(images=["image"])
                assert timeout.value.error_code == HTTPStatus.GATEWAY_TIMEOUT
                assert timeout.value.reason == "batch_queue_timeout"

            transport = httpx.ASGITransport(app=model_app)
            async with httpx.AsyncClient(
                base_url="http://model.test", transport=transport
            ) as schema_client:
                response = await schema_client.get("/schema.json")
                response.raise_for_status()
                routes = response.json()["routes"]

    batching = next(route["batching"] for route in routes if route["name"] == "predict")
    assert batching == {
        "batch_dim": [0, 0],
        "max_batch_size": 16,
        "max_latency_ms": 1,
        "max_batch_wait_ms": 0,
        "queue_policy": "wait",
        "queue_timeout_ms": None,
        "max_queue_items": 64,
    }
