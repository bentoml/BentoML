from __future__ import annotations

import asyncio
from functools import partial
from unittest.mock import AsyncMock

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
        get_batch_size=partial(AutoContainer.get_batch_size, batch_dim=1),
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
        # Lists report their length but cannot be split on axis 1.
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
