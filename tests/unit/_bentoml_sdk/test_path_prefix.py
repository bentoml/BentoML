from __future__ import annotations

import asyncio
import logging
import typing as t

import httpx
import pytest

import bentoml
from bentoml._internal.configuration.containers import BentoMLContainer
from bentoml._internal.server.metrics.prometheus import PrometheusClient

SYSTEM_ENDPOINTS = ["/metrics", "/healthz", "/livez", "/readyz"]


@pytest.fixture(autouse=True)
def metrics_client() -> t.Iterator[PrometheusClient]:
    """The same metrics can't be registered twice in the global registry"""
    client = PrometheusClient(multiproc=False)
    client._registry = client.prometheus_client.CollectorRegistry()
    BentoMLContainer.metrics_client.set(client)
    yield client
    BentoMLContainer.metrics_client.reset()


@pytest.mark.parametrize("path_prefix", ["", "/model_1", "/models/v1/"])
def test_system_endpoints_with_path_prefix(
    path_prefix: str,
    metrics_client: PrometheusClient,
    caplog: pytest.LogCaptureFixture,
):
    @bentoml.service(path_prefix=path_prefix, traffic={"max_concurrency": 1})
    class PrefixService:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.finish = asyncio.Event()

        @bentoml.api
        async def block(self) -> str:
            self.started.set()
            await self.finish.wait()
            return "done"

    prefix = path_prefix.rstrip("/")

    async def run() -> tuple[dict[str, int], int]:
        app: t.Any = PrefixService.to_asgi()
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                instance = bentoml.get_current_service()
                assert instance is not None
                blocked = asyncio.create_task(client.post(f"{prefix}/block", json={}))
                await asyncio.wait_for(instance.started.wait(), timeout=10)

                # The only slot is taken: APIs are rejected, but not the system endpoints
                rejected = await client.post(f"{prefix}/block", json={})
                statuses = {
                    path: (await client.get(f"{prefix}{path}")).status_code
                    for path in SYSTEM_ENDPOINTS
                }
                instance.finish.set()
                assert (await blocked).text == "done"
        return statuses, rejected.status_code

    # the logger doesn't propagate if the logging of BentoML is configured
    access_logger = logging.getLogger("bentoml.access")
    access_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="bentoml.access"):
            statuses, rejected_status = asyncio.run(run())
    finally:
        access_logger.removeHandler(caplog.handler)

    assert rejected_status == 429
    assert statuses == dict.fromkeys(SYSTEM_ENDPOINTS, 200)
    metrics = metrics_client.prometheus_client.generate_latest(
        metrics_client.registry
    ).decode()
    # Scraping the metrics should not be counted as traffic
    assert f'endpoint="{prefix}/block"' in metrics
    assert f'endpoint="{prefix}/metrics"' not in metrics
    # nor should any of the system endpoints be logged
    assert f"path={prefix}/block" in caplog.text
    for path in SYSTEM_ENDPOINTS:
        assert f"path={prefix}{path}" not in caplog.text
