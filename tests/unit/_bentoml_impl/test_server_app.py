from __future__ import annotations

import pytest

import bentoml
from _bentoml_impl.server.app import ServiceAppFactory


@bentoml.service
class ThreadsUnitService:
    @bentoml.api
    def predict(self) -> str:
        return "ok"


def make_factory(threads_config: dict) -> ServiceAppFactory:
    service_config = {
        "traffic": {"timeout": 60.0},
        "workers": 1,
        **threads_config,
    }
    return ServiceAppFactory(
        ThreadsUnitService,
        services={ThreadsUnitService.name: service_config},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("threads_config", "expected_tokens"),
    [({}, 1.0), ({"threads": 4}, 4.0)],
)
async def test_sync_api_threads_follow_resolved_service_config(
    threads_config: dict, expected_tokens: float
):
    factory = make_factory(threads_config)

    await factory._to_thread(lambda: None)

    assert factory._limiter is not None
    assert factory._limiter.total_tokens == expected_tokens
