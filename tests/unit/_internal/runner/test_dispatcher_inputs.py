from __future__ import annotations

import asyncio
from functools import partial
from unittest.mock import AsyncMock
from unittest.mock import Mock

import numpy as np
import pytest

from bentoml._internal.marshal.dispatcher import CorkDispatcher
from bentoml._internal.runner.container import AutoContainer


@pytest.mark.asyncio
@pytest.mark.parametrize("training", [True, False])
async def test_input_split_failure_does_not_stall_dispatcher(training, monkeypatch):
    dispatcher = CorkDispatcher(
        max_latency_in_ms=1000,
        max_batch_size=2,
        fallback=lambda: None,
        # A custom size function can succeed even when the split fails.
        get_batch_size=len,
        batch_dim=(1, 1),
    )
    if not training:
        monkeypatch.setattr(dispatcher, "train_optimizer", AsyncMock())

    calls = []

    @dispatcher
    async def predict(inputs):
        calls.append(len(inputs))
        return inputs

    try:
        # len() succeeds, but a list cannot be split on axis 1.
        with pytest.raises(AssertionError, match="batch_dim"):
            await asyncio.wait_for(predict([1, 2, 3]), timeout=2)
        assert not dispatcher._sema.is_locked()
        assert calls == []

        # A bad job in the middle must not strand already selected neighbors.
        left, right = np.array([[1]]), np.array([[2]])
        results = await asyncio.wait_for(
            asyncio.gather(
                predict(left), predict([1, 2]), predict(right), return_exceptions=True
            ),
            timeout=2,
        )
        assert results[0] is left
        assert isinstance(results[1], AssertionError)
        assert results[2] is right
        assert calls == [2]
        assert not dispatcher._sema.is_locked()
    finally:
        dispatcher.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_index", [0, 1, 2])
@pytest.mark.parametrize(
    ("bad_input", "error"), [(np.array([1, 2]), ValueError), ([1, 2], AssertionError)]
)
async def test_input_with_missing_batch_axis_runs_alone(bad_index, bad_input, error):
    dispatcher = CorkDispatcher(
        max_latency_in_ms=1000,
        max_batch_size=4,
        fallback=lambda: None,
        get_batch_size=partial(AutoContainer.get_batch_size, batch_dim=1),
        batch_dim=(1, 1),
    )

    @dispatcher
    async def predict(inputs):
        batch, indices = AutoContainer.batches_to_batch(inputs, batch_dim=1)
        return AutoContainer.batch_to_batches(batch * 2, indices, batch_dim=1)

    # The empty input is valid and must also be isolated from the bad one.
    inputs = [np.empty((1, 0)), np.array([[3, 4]])]
    inputs.insert(bad_index, bad_input)
    try:
        results = await asyncio.wait_for(
            asyncio.gather(*(predict(x) for x in inputs), return_exceptions=True),
            timeout=2,
        )
        for i, result in enumerate(results):
            if i == bad_index:
                assert isinstance(result, error)
            else:
                np.testing.assert_array_equal(result, inputs[i] * 2)
    finally:
        dispatcher.shutdown()


@pytest.mark.asyncio
async def test_unsized_input_can_still_succeed():
    measure = Mock(side_effect=len)
    dispatcher = CorkDispatcher(
        max_latency_in_ms=1000,
        max_batch_size=4,
        fallback=lambda: None,
        get_batch_size=measure,
    )
    batches = []

    @dispatcher
    async def predict(inputs):
        batches.append(inputs)
        return inputs

    try:
        results = await asyncio.wait_for(
            asyncio.gather(predict([1]), predict(2), predict([3])), timeout=2
        )
        assert results == [[1], 2, [3]]
        assert batches == [([1],), (2,), ([3],)]
        assert measure.call_count == 3
    finally:
        dispatcher.shutdown()
