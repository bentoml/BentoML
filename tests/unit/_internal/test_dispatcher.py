from __future__ import annotations

import asyncio
import time

import pytest

from bentoml._internal.marshal.dispatcher import CorkDispatcher
from bentoml._internal.marshal.dispatcher import Job


def _dispatcher() -> CorkDispatcher[int, int]:
    dispatcher: CorkDispatcher[int, int] = CorkDispatcher(
        max_latency_in_ms=60000,
        max_batch_size=32,
        fallback=lambda: 0,
        get_batch_size=lambda x: 1,
    )

    async def callback(xs):
        return [2 * x for x in xs]

    dispatcher.callback = callback
    # past the optimizer's initial skipped samples
    dispatcher.optimizer.outbound_counter = 10
    return dispatcher


@pytest.mark.asyncio
async def test_wait_excludes_time_queued_behind_running_batch():
    # Regression test for #5922: during a burst the first request of a batch
    # may have arrived long before the server became free. That queueing
    # time must not be learned as deliberate batching wait, otherwise later
    # single requests are held back on an idle server.
    dispatcher = _dispatcher()
    now = time.time()
    dispatcher._server_free_since = now - 0.01
    job = Job(
        enqueue_time=now - 5.0, data=1, future=asyncio.get_event_loop().create_future()
    )
    dispatcher._sema.acquire()
    await dispatcher.outbound_call((job,))
    assert job.future.result() == 2
    dispatcher.optimizer.trigger_refresh()
    assert dispatcher.optimizer.wait < 0.1


@pytest.mark.asyncio
async def test_wait_counts_deliberate_wait_on_idle_server():
    # When the server was already free before the request arrived, the time
    # spent corking the batch is real batching wait and is still recorded.
    dispatcher = _dispatcher()
    now = time.time()
    dispatcher._server_free_since = now - 10.0
    job = Job(
        enqueue_time=now - 0.3, data=1, future=asyncio.get_event_loop().create_future()
    )
    dispatcher._sema.acquire()
    await dispatcher.outbound_call((job,))
    dispatcher.optimizer.trigger_refresh()
    assert dispatcher.optimizer.wait == pytest.approx(0.3, abs=0.1)
