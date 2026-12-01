from __future__ import annotations

import asyncio
import typing as t

import numpy as np
import pytest
import pytest_asyncio

from bentoml._internal.marshal.dispatcher import CorkDispatcher
from bentoml._internal.marshal.dispatcher import NonBlockSema
from bentoml._internal.runner.container import AutoContainer
from bentoml.exceptions import BatchQueueFull
from bentoml.exceptions import BatchQueueTimeout
from bentoml.exceptions import ServiceUnavailable


def fallback() -> t.NoReturn:
    raise ServiceUnavailable("dispatcher fallback")


class ControlledDispatcher(CorkDispatcher[list[int], list[int]]):
    def __init__(self, **options: t.Any) -> None:
        super().__init__(5, 16, fallback=fallback, get_batch_size=len, **options)
        self.now = 0.0
        self.parks: asyncio.Queue[float | None] = asyncio.Queue()
        self.batches: asyncio.Queue[list[int]] = asyncio.Queue()
        self.release: asyncio.Queue[Exception | None] = asyncio.Queue()

    def _now(self) -> float:
        return self.now

    async def _wait_for_change(self, deadline: float | None = None) -> None:
        self.parks.put_nowait(deadline)
        await super()._wait_for_change()

    def advance_to(self, when: float) -> None:
        assert when >= self.now
        self.now = when
        self._wake_event.set()

    async def wait_until_parked(self, deadline: float | None) -> None:
        while await asyncio.wait_for(self.parks.get(), 2) != deadline:
            pass

    async def infer(self, jobs: t.Sequence[list[int]]) -> t.Sequence[list[int]]:
        self.batches.put_nowait([item for job in jobs for item in job])
        if error := await self.release.get():
            raise error
        return jobs

    async def assert_batch(self, expected: t.Iterable[int]) -> None:
        assert await asyncio.wait_for(self.batches.get(), 2) == list(expected)


@pytest_asyncio.fixture
async def make_dispatcher():
    dispatchers: list[ControlledDispatcher] = []

    def make(**options: t.Any) -> ControlledDispatcher:
        dispatcher = ControlledDispatcher(**options)
        dispatchers.append(dispatcher)
        return dispatcher

    yield make

    for dispatcher in dispatchers:
        dispatcher.shutdown()
        await dispatcher.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_size", [1, 16])
async def test_fixed_window_after_large_requests(make_dispatcher, tail_size):
    dispatcher = make_dispatcher(
        max_batch_wait_ms=10, queue_policy="wait", max_queue_items=256
    )
    call = dispatcher(dispatcher.infer)
    for _ in range(2):
        large = asyncio.create_task(call(list(range(256))))
        for start in range(0, 256, 16):
            await dispatcher.assert_batch(range(start, start + 16))
            assert dispatcher._queued_items == 240 - start
            dispatcher.release.put_nowait(None)
        assert await large == list(range(256))

    dispatcher.optimizer.wait = 10
    tail = list(range(tail_size))
    request = asyncio.create_task(call(tail))
    if tail_size == 1:
        await dispatcher.wait_until_parked(0.01)
        assert dispatcher.batches.empty()
        dispatcher.advance_to(0.01)
    await dispatcher.assert_batch(tail)
    dispatcher.release.put_nowait(None)
    assert await request == tail


@pytest.mark.asyncio
async def test_fixed_window_coalesces_concurrent_calls_during_warmup(make_dispatcher):
    dispatcher = make_dispatcher(
        max_batch_wait_ms=10, queue_policy="wait", max_queue_items=32
    )
    call = dispatcher(dispatcher.infer)
    requests = [asyncio.create_task(call([0]))]
    await dispatcher.wait_until_parked(0.01)
    assert dispatcher.batches.empty()
    requests.extend(asyncio.create_task(call([item])) for item in range(1, 16))
    await dispatcher.assert_batch(range(16))
    dispatcher.release.put_nowait(None)
    assert await asyncio.gather(*requests) == [[item] for item in range(16)]


@pytest.mark.asyncio
async def test_new_jobs_do_not_extend_window(make_dispatcher):
    dispatcher = make_dispatcher(
        max_batch_wait_ms=10, queue_policy="wait", max_queue_items=32
    )
    call = dispatcher(dispatcher.infer)
    first = asyncio.create_task(call([1]))
    await dispatcher.wait_until_parked(0.01)
    dispatcher.advance_to(0.006)
    second = asyncio.create_task(call([2]))
    await asyncio.sleep(0)
    assert dispatcher.batches.empty()
    dispatcher.advance_to(0.01)
    await dispatcher.assert_batch([1, 2])
    dispatcher.release.put_nowait(None)
    assert await asyncio.gather(first, second) == [[1], [2]]


@pytest.mark.asyncio
async def test_zero_window_coalesces_available_jobs(make_dispatcher):
    dispatcher = make_dispatcher(max_batch_wait_ms=0)
    call = dispatcher(dispatcher.infer)
    first = asyncio.create_task(call([1]))
    second = asyncio.create_task(call([2]))
    await dispatcher.assert_batch([1, 2])
    dispatcher.release.put_nowait(None)
    assert await asyncio.gather(first, second) == [[1], [2]]


@pytest.mark.asyncio
async def test_window_expires_while_executor_is_busy(make_dispatcher):
    dispatcher = make_dispatcher(
        max_batch_wait_ms=10, queue_policy="wait", max_queue_items=32
    )
    call = dispatcher(dispatcher.infer)
    active = asyncio.create_task(call(list(range(16))))
    await dispatcher.assert_batch(range(16))
    queued = asyncio.create_task(call([64]))
    await asyncio.sleep(0)
    dispatcher.advance_to(10)
    assert not queued.done()
    dispatcher.release.put_nowait(None)
    assert await active == list(range(16))
    await dispatcher.assert_batch([64])
    dispatcher.release.put_nowait(None)
    assert await queued == [64]


@pytest.mark.asyncio
async def test_adaptive_wait_never_rejects_for_latency(make_dispatcher):
    dispatcher = make_dispatcher(queue_policy="wait", max_queue_items=32)
    call = dispatcher(dispatcher.infer)
    dispatcher.optimizer.o_a = 1
    dispatcher.optimizer.o_b = 1

    # Cover both the warmup and the normal adaptive controller.
    for _ in range(12):
        active = asyncio.create_task(call([0]))
        # Advance through a possible adaptive collection window.
        await asyncio.sleep(0)
        dispatcher.advance_to(dispatcher.now + 1)
        await dispatcher.assert_batch([0])
        queued = [asyncio.create_task(call([1])), asyncio.create_task(call([2]))]
        await asyncio.sleep(0)
        dispatcher.advance_to(dispatcher.now + 1)
        assert all(not request.done() for request in queued)
        dispatcher.release.put_nowait(None)
        assert await active == [0]
        await dispatcher.assert_batch([1, 2])
        dispatcher.release.put_nowait(None)
        assert await asyncio.gather(*queued) == [[1], [2]]


@pytest.mark.asyncio
@pytest.mark.parametrize("fixed_window", [None, 0])
async def test_legacy_rejects_while_executor_is_busy(make_dispatcher, fixed_window):
    dispatcher = make_dispatcher(max_batch_wait_ms=fixed_window)
    call = dispatcher(dispatcher.infer)
    active = asyncio.create_task(call([0]))
    await dispatcher.assert_batch([0])
    queued = [asyncio.create_task(call([1])), asyncio.create_task(call([2]))]
    await asyncio.sleep(0)
    dispatcher.advance_to(0.020)
    with pytest.raises(ServiceUnavailable):
        await queued[0]
    dispatcher.release.put_nowait(None)
    assert await active == [0]
    if fixed_window is None:
        await dispatcher.assert_batch([2])
        dispatcher.release.put_nowait(None)
        assert await queued[1] == [2]
    else:
        with pytest.raises(ServiceUnavailable):
            await queued[1]


@pytest.mark.asyncio
async def test_queue_timeout_keeps_active_batch_and_expires_tail(make_dispatcher):
    dispatcher = make_dispatcher(
        max_batch_wait_ms=0,
        queue_policy="wait",
        queue_timeout_ms=10,
        max_queue_items=40,
    )
    call = dispatcher(dispatcher.infer)
    active = asyncio.create_task(call([99]))
    await dispatcher.assert_batch([99])
    split = asyncio.create_task(call(list(range(36))))
    await dispatcher.wait_until_parked(0.01)
    dispatcher.advance_to(0.005)
    dispatcher.release.put_nowait(None)
    assert await active == [99]
    await dispatcher.assert_batch(range(16))
    assert dispatcher._queued_items == 20
    dispatcher.advance_to(0.009)
    dispatcher.release.put_nowait(None)
    await dispatcher.assert_batch(range(16, 32))
    assert dispatcher._queued_items == 4
    dispatcher.advance_to(0.01)
    with pytest.raises(BatchQueueTimeout):
        await split
    assert dispatcher._queued_items == 0
    assert dispatcher._sema.is_locked()

    last = asyncio.create_task(call([42]))
    dispatcher.release.put_nowait(None)
    await dispatcher.assert_batch([42])
    dispatcher.advance_to(1)
    assert not last.done()
    dispatcher.release.put_nowait(None)
    assert await last == [42]


@pytest.mark.asyncio
@pytest.mark.parametrize("fixed_window", [0, None])
async def test_native_timer_expires_without_arrival_or_executor_release(fixed_window):
    semaphore = NonBlockSema(0)
    dispatcher: CorkDispatcher[list[int], list[int]] = CorkDispatcher(
        5,
        16,
        shared_sema=semaphore,
        fallback=fallback,
        get_batch_size=len,
        max_batch_wait_ms=fixed_window,
        queue_policy="wait",
        queue_timeout_ms=15,
        max_queue_items=16,
    )

    @dispatcher
    async def infer(jobs: t.Sequence[list[int]]) -> t.Sequence[list[int]]:
        pytest.fail("The executor is occupied")

    try:
        with pytest.raises(BatchQueueTimeout):
            await asyncio.wait_for(infer([1]), 2)
        assert dispatcher._queued_items == 0
    finally:
        dispatcher.shutdown()
        await dispatcher.wait_closed()


@pytest.mark.asyncio
async def test_queue_admission_cancellation_and_batch_error(make_dispatcher):
    dispatcher = make_dispatcher(
        max_batch_wait_ms=0, queue_policy="wait", max_queue_items=30
    )
    call = dispatcher(dispatcher.infer)
    active = asyncio.create_task(call([0]))
    await dispatcher.assert_batch([0])
    admitted = asyncio.create_task(call(list(range(30))))
    overflow = asyncio.create_task(call([101]))
    with pytest.raises(BatchQueueFull):
        await overflow
    assert dispatcher._queued_items == 30
    admitted.cancel()
    with pytest.raises(asyncio.CancelledError):
        await admitted
    assert dispatcher._queued_items == 0

    split = asyncio.create_task(call(list(range(17))))
    unaffected = asyncio.create_task(call([102]))
    dispatcher.release.put_nowait(None)
    assert await active == [0]
    await dispatcher.assert_batch(range(16))
    assert dispatcher._queued_items == 2
    dispatcher.release.put_nowait(ValueError("failed inference"))
    with pytest.raises(ValueError, match="failed inference"):
        await split
    await dispatcher.assert_batch([102])
    dispatcher.release.put_nowait(None)
    assert await unaffected == [102]
    assert dispatcher._queued_items == 0


@pytest.mark.asyncio
async def test_cancel_one_active_client_and_shutdown(make_dispatcher):
    dispatcher = make_dispatcher(
        max_batch_wait_ms=0, queue_policy="wait", max_queue_items=32
    )
    call = dispatcher(dispatcher.infer)
    cancelled = asyncio.create_task(call([1]))
    other = asyncio.create_task(call([2]))
    await dispatcher.assert_batch([1, 2])
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    dispatcher.release.put_nowait(None)
    assert await other == [2]

    active = asyncio.create_task(call([3]))
    await dispatcher.assert_batch([3])
    pending = asyncio.create_task(call([4]))
    await asyncio.sleep(0)
    dispatcher.shutdown()
    await dispatcher.wait_closed()
    for request in (active, pending):
        with pytest.raises(ServiceUnavailable):
            await request
    assert dispatcher._queued_items == 0
    assert not dispatcher._active
    with pytest.raises(ServiceUnavailable):
        await call([5])


@pytest.mark.asyncio
async def test_split_reassembles_on_configured_batch_dimensions():
    dispatcher: CorkDispatcher[np.ndarray, np.ndarray] = CorkDispatcher(
        5,
        4,
        fallback=fallback,
        get_batch_size=lambda data: AutoContainer.get_batch_size(data, 1),
        batch_dim=(1, 0),
        max_batch_wait_ms=0,
        queue_policy="wait",
        max_queue_items=12,
    )
    sizes: list[int] = []

    @dispatcher
    async def infer(jobs: t.Sequence[np.ndarray]) -> t.Sequence[np.ndarray]:
        batch, indices = AutoContainer.batches_to_batch(jobs, 1)
        sizes.append(batch.shape[1])
        return AutoContainer.batch_to_batches(batch.T, indices, 0)

    try:
        data = np.arange(22).reshape((2, 11))
        np.testing.assert_array_equal(await infer(data), data.T)
        assert sizes == [4, 4, 3]
        assert dispatcher._queued_items == 0
    finally:
        dispatcher.shutdown()
        await dispatcher.wait_closed()
