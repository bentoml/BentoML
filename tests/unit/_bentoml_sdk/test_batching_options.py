from __future__ import annotations

import pytest

import bentoml


@pytest.mark.parametrize("decorator", [bentoml.api, bentoml.task])
@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"batchable": False, "max_batch_wait_ms": 0}, "batchable=True"),
        ({"queue_policy": "other"}, "queue_policy"),
        ({"queue_policy": "wait"}, "requires max_queue_items"),
        ({"queue_timeout_ms": 1}, "requires queue_policy"),
        ({"max_batch_wait_ms": -1}, "max_batch_wait_ms"),
        ({"max_batch_wait_ms": float("inf")}, "max_batch_wait_ms"),
        ({"max_batch_wait_ms": True}, "max_batch_wait_ms"),
        ({"max_queue_items": 0}, "max_queue_items"),
        ({"max_queue_items": 2.5}, "max_queue_items"),
        ({"max_queue_items": True}, "max_queue_items"),
        (
            {"queue_policy": "wait", "max_queue_items": 16, "queue_timeout_ms": 0},
            "queue_timeout_ms",
        ),
        (
            {
                "queue_policy": "wait",
                "max_queue_items": 16,
                "queue_timeout_ms": float("nan"),
            },
            "queue_timeout_ms",
        ),
    ],
)
def test_invalid_batching_options(decorator, options, error):
    async def predict(self, items: list[int]) -> list[int]:
        return items

    with pytest.raises(ValueError, match=error):
        decorator(**{"batchable": True, **options})(predict)


def test_batching_defaults_and_legacy_queue_limit():
    @bentoml.api(batchable=True)
    async def predict(self, items: list[int]) -> list[int]:
        return items

    assert predict.queue_policy == "legacy"
    assert predict.max_batch_wait_ms is None
    assert predict.queue_timeout_ms is None
    assert predict.max_queue_items is None

    limited = bentoml.api(batchable=True, max_queue_items=100)(predict.func)
    assert limited.queue_policy == "legacy"
    assert limited.max_queue_items == 100
