import pytest

import bentoml


def _make_service(**api_kwargs):
    @bentoml.service
    class Service:
        @bentoml.api(**api_kwargs)
        def predict(self, x: int) -> int:
            return x

    return Service


@pytest.mark.parametrize(
    "api_kwargs",
    [
        {"batchable": True, "max_batch_size": 2.5},
        {"batchable": True, "max_latency_ms": 0},
        {"batchable": True, "max_latency_ms": -5},
        {"batchable": True, "max_latency_ms": 1.5},
        {"batchable": True, "batch_dim": (0,)},
        {"batchable": True, "batch_dim": (0, 0, 0)},
        {"batchable": True, "batch_dim": "x"},
        {"batchable": True, "batch_dim": (0, "x")},
    ],
)
def test_api_rejects_invalid_batching_parameters(api_kwargs):
    with pytest.raises(ValueError):
        _make_service(**api_kwargs)


@pytest.mark.parametrize(
    "api_kwargs",
    [
        {},
        {"batchable": True},
        {"batchable": True, "max_batch_size": 2, "max_latency_ms": 1},
        {"batchable": True, "batch_dim": 0},
        {"batchable": True, "batch_dim": (1, 0)},
    ],
)
def test_api_accepts_valid_batching_parameters(api_kwargs):
    assert _make_service(**api_kwargs) is not None
