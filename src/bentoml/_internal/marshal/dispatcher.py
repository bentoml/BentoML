from __future__ import annotations

import asyncio
import collections
import functools
import logging
import typing as t
from contextlib import contextmanager
from functools import cached_property

import attr
import numpy as np
from starlette.concurrency import run_in_threadpool

from bentoml.exceptions import BatchQueueFull
from bentoml.exceptions import BatchQueueTimeout
from bentoml.exceptions import InvalidArgument

from ..utils import is_async_callable
from ..utils.alg import TokenBucket
from .config import QueuePolicy
from .config import validate_batching_options

logger = logging.getLogger(__name__)


class NonBlockSema:
    def __init__(self, count: int):
        self.sema = count
        self._release_events: set[asyncio.Event] = set()

    def acquire(self):
        if self.sema < 1:
            return False
        self.sema -= 1
        return True

    def is_locked(self):
        return self.sema < 1

    def release(self):
        self.sema += 1
        for event in self._release_events:
            event.set()

    @contextmanager
    def notify_on_release(self, event: asyncio.Event) -> t.Iterator[None]:
        self._release_events.add(event)
        try:
            yield
        finally:
            self._release_events.remove(event)


class Optimizer:
    """
    Analyse historical data to optimize CorkDispatcher.
    """

    N_KEPT_SAMPLE = 50  # amount of outbound info kept for inferring params
    N_SKIPPED_SAMPLE = 2  # amount of outbound info skipped after init
    INTERVAL_REFRESH_PARAMS = 5  # seconds between each params refreshing

    def __init__(self, max_latency: float):
        """
        assume the outbound duration follows duration = o_a * n + o_b
        (all in seconds)
        """
        self.o_stat: collections.deque[tuple[int, float, float]] = collections.deque(
            maxlen=self.N_KEPT_SAMPLE
        )  # to store outbound stat data
        self.o_a = min(2, max_latency * 2.0 / 30)
        self.o_b = min(1, max_latency * 1.0 / 30)

        self.wait = 0  # the avg wait time before outbound called

        self._refresh_tb = TokenBucket(2)  # to limit params refresh interval
        self.outbound_counter = 0

    def log_outbound(self, n: int, wait: float, duration: float):
        if self.outbound_counter <= self.N_SKIPPED_SAMPLE + 4:
            self.outbound_counter += 1
            # skip inaccurate info at beginning
            if self.outbound_counter <= self.N_SKIPPED_SAMPLE:
                return

        self.o_stat.append((n, duration, wait))

        if self._refresh_tb.consume(1, 1.0 / self.INTERVAL_REFRESH_PARAMS, 1):
            self.trigger_refresh()

    def trigger_refresh(self):
        if not self.o_stat:
            logger.debug(
                "o_stat is empty, skip dynamic batching optimizer params update"
            )
            return

        x = tuple((i, 1) for i, _, _ in self.o_stat)
        y = tuple(i for _, i, _ in self.o_stat)

        _factors: tuple[float, float] = np.linalg.lstsq(x, y, rcond=None)[0]  # type: ignore
        _o_a, _o_b = _factors
        _o_w = sum(w for _, _, w in self.o_stat) * 1.0 / len(self.o_stat)

        self.o_a, self.o_b = max(0.000001, _o_a), max(0, _o_b)
        self.wait = max(0, _o_w)
        logger.debug(
            "Dynamic batching optimizer params updated: o_a: %.6f, o_b: %.6f, wait: %.6f",
            _o_a,
            _o_b,
            _o_w,
        )


T_IN = t.TypeVar("T_IN")
T_OUT = t.TypeVar("T_OUT")


@attr.define
class _Request(t.Generic[T_OUT]):
    future: asyncio.Future[T_OUT | Exception]
    remaining_parts: int = 1
    outputs: dict[int, T_OUT] = attr.field(factory=dict)


@attr.define
class Job(t.Generic[T_IN, T_OUT]):
    enqueue_time: float
    data: T_IN
    size: int
    request: _Request[T_OUT]
    offset: int = 0


class _DispatchCancelled(Exception):
    """Use the dispatcher's fallback for a request rejected by the scheduler."""


class CorkDispatcher(t.Generic[T_IN, T_OUT]):
    """Collect calls to a batch function and distribute its results."""

    callback: t.Callable[[t.Sequence[T_IN]], t.Coroutine[None, None, t.Sequence[T_OUT]]]
    # Keep the original scheduler's look-ahead in its adaptive readiness formula.
    TICKET_INTERVAL = 0.001

    def __init__(
        self,
        max_latency_in_ms: int,
        max_batch_size: int,
        *,
        shared_sema: NonBlockSema | None = None,
        fallback: t.Callable[[], T_OUT],
        get_batch_size: t.Callable[[T_IN], int] = lambda x: x.sample.batch_size,
        batch_dim: tuple[int, int] = (0, 0),
        max_batch_wait_ms: float | None = None,
        queue_policy: QueuePolicy = "legacy",
        queue_timeout_ms: float | None = None,
        max_queue_items: int | None = None,
        name: str = "",
    ) -> None:
        validate_batching_options(
            batchable=True,
            max_batch_wait_ms=max_batch_wait_ms,
            queue_policy=queue_policy,
            queue_timeout_ms=queue_timeout_ms,
            max_queue_items=max_queue_items,
        )
        self.max_latency = max_latency_in_ms / 1000.0
        self.max_batch_size = int(max_batch_size)
        self.max_batch_wait = (
            None if max_batch_wait_ms is None else max_batch_wait_ms / 1000.0
        )
        self.queue_policy = queue_policy
        self.queue_timeout = (
            None if queue_timeout_ms is None else queue_timeout_ms / 1000.0
        )
        self.max_queue_items = max_queue_items
        self.fallback = fallback
        self.optimizer = Optimizer(self.max_latency)
        self.get_batch_size = get_batch_size
        self.batch_dim = batch_dim
        self.name = name

        # Each request has at most one waiting fragment. Its key stays in order
        # when it is replaced by a smaller tail, preserving the original deadline.
        self._queue: collections.OrderedDict[
            asyncio.Future[T_OUT | Exception], Job[T_IN, T_OUT]
        ] = collections.OrderedDict()
        self._queued_items = 0
        self._controller: asyncio.Task[None] | None = None
        self._active: dict[asyncio.Task[None], tuple[Job[T_IN, T_OUT], ...]] = {}
        self._closed = False
        self._sema = shared_sema if shared_sema else NonBlockSema(1)

    def shutdown(self) -> None:
        self._closed = True
        if self._controller is not None:
            self._controller.cancel()
        for job in tuple(self._queue.values()):
            self._finish(job, _DispatchCancelled())
        for task, jobs in self._active.items():
            task.cancel()
            for job in jobs:
                self._finish(job, _DispatchCancelled())
        self._log_queue("shutdown", self._now() if self._controller else 0)

    async def wait_closed(self) -> None:
        tasks = list(self._active)
        if self._controller is not None:
            tasks.append(self._controller)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    @cached_property
    def _loop(self) -> asyncio.AbstractEventLoop:
        return asyncio.get_running_loop()

    @cached_property
    def _wake_event(self) -> asyncio.Event:
        return asyncio.Event()

    def _now(self) -> float:
        return self._loop.time()

    @property
    def _oldest_job(self) -> Job[T_IN, T_OUT]:
        return self._queue[next(iter(self._queue))]

    def _log_queue(self, event: str, now: float) -> None:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Batch queue dispatcher=%s event=%s pending_jobs=%d pending_items=%d oldest_age_ms=%.3f",
                self.name,
                event,
                len(self._queue),
                self._queued_items,
                (now - self._oldest_job.enqueue_time) * 1000 if self._queue else 0,
            )

    def __call__(
        self,
        callback: t.Callable[
            [t.Sequence[T_IN]], t.Coroutine[None, None, t.Sequence[T_OUT]]
        ],
    ) -> t.Callable[[T_IN], t.Coroutine[None, None, T_OUT]]:
        if is_async_callable(callback):
            self.callback = callback
        else:
            self.callback = functools.partial(run_in_threadpool, callback)

        @functools.wraps(callback)
        async def _func(data: T_IN) -> T_OUT:
            if self._closed:
                return self.fallback()
            if self._controller is None:
                self._controller = self._loop.create_task(self.controller())
            try:
                result = await self.inbound_call(data)
            except asyncio.CancelledError:
                if self.queue_policy == "legacy":
                    return self.fallback()
                raise
            if isinstance(result, _DispatchCancelled):
                return self.fallback()
            if isinstance(result, Exception):
                raise result
            return result

        return _func

    async def _wait_for_change(self, deadline: float | None = None) -> None:
        # The controller inspects the queue and clears the event without yielding.
        self._wake_event.clear()
        if deadline is None:
            await self._wake_event.wait()
            return
        delay = deadline - self._now()
        if delay > 0:
            timer = self._loop.call_later(delay, self._wake_event.set)
            try:
                await self._wake_event.wait()
            finally:
                timer.cancel()

    def _remove_waiting(self, future: asyncio.Future[T_OUT | Exception]) -> None:
        if (job := self._queue.pop(future, None)) is not None:
            self._queued_items -= job.size
            self._wake_event.set()

    def _reject(self, job: Job[T_IN, T_OUT], error: Exception, reason: str) -> None:
        self._finish(job, error)
        self._log_queue(reason, self._now())

    def _queue_deadline(self) -> float | None:
        if self.queue_timeout is None or not self._queue:
            return None
        return self._oldest_job.enqueue_time + self.queue_timeout

    def _expire_waiting(self, now: float) -> None:
        # The same timeout applies to all jobs, so only expired head jobs are visited.
        while (deadline := self._queue_deadline()) is not None and deadline <= now:
            self._reject(
                self._oldest_job,
                BatchQueueTimeout("The request expired while waiting for a batch"),
                BatchQueueTimeout.reason,
            )

    async def train_optimizer(
        self,
        num_required_reqs: int,
        num_reqs_to_train: int,
        training_batch_size: int,
    ) -> None:
        training_batch_size = min(self.max_batch_size, training_batch_size)
        wait = min(
            self.max_latency * 0.95,
            (training_batch_size * 2 + 1) * self.optimizer.o_a + self.optimizer.o_b,
        )

        req_count = 0
        while req_count < num_reqs_to_train:
            now = self._now()
            self._expire_waiting(now)
            if not self._queue:
                await self._wait_for_change()
                continue

            oldest = self._oldest_job
            count = len(self._queue)
            deadline = self._queue_deadline()
            if self.queue_policy == "legacy" and count > num_required_reqs - req_count:
                deadline = oldest.enqueue_time + self.max_latency
                if deadline <= now:
                    self._reject(oldest, _DispatchCancelled(), "legacy_latency")
                    continue

            if self._sema.is_locked():
                await self._wait_for_change(deadline)
                continue

            if 1 < training_batch_size and count < training_batch_size:
                processing_time = (
                    training_batch_size * self.optimizer.o_a + self.optimizer.o_b
                )
                ready_at = oldest.enqueue_time + wait - processing_time
                if now < ready_at:
                    await self._wait_for_change(
                        ready_at if deadline is None else min(ready_at, deadline)
                    )
                    continue

            if self._dispatch("adaptive", training=True):
                req_count += 1

    async def controller(self) -> None:
        """Wake on arrivals, available execution capacity or the next deadline."""
        with self._sema.notify_on_release(self._wake_event):
            if self.max_batch_wait is None:
                await self._train()
            await self._dispatch_batches()

    async def _train(self) -> None:
        logger.debug("Starting dispatcher optimizer training")
        skipped = self.optimizer.N_SKIPPED_SAMPLE
        await self.train_optimizer(skipped, skipped + 6, 1)
        for required, batch_size in ((6, 1), (5, 2), (3, 3)):
            await self.train_optimizer(required, 1, batch_size)
            self.optimizer.trigger_refresh()

        if (
            self.queue_policy == "legacy"
            and self.optimizer.o_a + self.optimizer.o_b >= self.max_latency
        ):
            logger.warning(
                "BentoML has detected that a service has a max latency that is likely too low for serving. If many 503 errors are encountered, try raising the 'runner.max_latency' in your BentoML configuration YAML file."
            )
        logger.debug("Dispatcher optimizer training complete")

    async def _dispatch_batches(self) -> None:
        while True:
            now = self._now()
            self._expire_waiting(now)
            if not self._queue:
                await self._wait_for_change()
                continue

            oldest = self._oldest_job
            count = len(self._queue)
            busy = self._sema.is_locked()
            deadline = self._queue_deadline()
            if self.queue_policy == "legacy":
                deadline = self._legacy_deadline(oldest, count, busy)
                if deadline is not None and deadline <= now:
                    self._reject(oldest, _DispatchCancelled(), "legacy_latency")
                    continue
            if busy:
                await self._wait_for_change(deadline)
                continue

            reason, ready_at = self._batch_readiness()
            if ready_at is not None and now < ready_at:
                await self._wait_for_change(
                    ready_at if deadline is None else min(ready_at, deadline)
                )
                continue
            self._dispatch(reason)

    def _legacy_deadline(
        self, oldest: Job[T_IN, T_OUT], count: int, busy: bool
    ) -> float | None:
        if count > 1:
            return (
                oldest.enqueue_time
                + self.max_latency
                - (self.optimizer.o_a * count + self.optimizer.o_b)
            )
        if busy:
            return oldest.enqueue_time + self.max_latency
        return None

    def _batch_readiness(self) -> tuple[str, float | None]:
        if self.max_batch_wait is not None:
            if self._queued_items >= self.max_batch_size:
                return "full", None
            if self.max_batch_wait == 0:
                return "no_wait", None
            return "window_elapsed", self._oldest_job.enqueue_time + self.max_batch_wait

        count = len(self._queue)
        if count >= self.max_batch_size:
            return "adaptive", None
        newest = self._queue[next(reversed(self._queue))]
        return (
            "adaptive",
            newest.enqueue_time
            + self.optimizer.wait * 0.95 / count
            - self.TICKET_INTERVAL
            - self.optimizer.o_a,
        )

    async def inbound_call(self, data: T_IN) -> T_OUT | Exception:
        try:
            size = self.get_batch_size(data)
        except Exception:
            if self.max_queue_items is not None:
                raise
            logger.exception(
                "error in batch-size aware batching, falling back to regular batching method"
            )
            size = 1

        now = self._now()
        self._expire_waiting(now)
        if self.max_queue_items is not None:
            if size <= 0:
                raise InvalidArgument(
                    "A request to a bounded batch queue must contain items"
                )
            if self._queued_items + size > self.max_queue_items:
                self._log_queue(BatchQueueFull.reason, now)
                raise BatchQueueFull(
                    "The request would exceed the batch queue item limit"
                )

        future: asyncio.Future[T_OUT | Exception] = self._loop.create_future()
        request = _Request(future)
        self._queue[future] = Job(now, data, size, request)
        self._queued_items += size
        self._log_queue("enqueue", now)
        self._wake_event.set()
        try:
            # Handle caller cancellation explicitly so its queued fragment is
            # removed immediately. Active jobs can still serve the other callers.
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            future.cancel()
            self._remove_waiting(future)
            request.outputs.clear()
            self._log_queue("cancelled", self._now())
            raise

    def _dispatch(self, reason: str, *, training: bool = False) -> bool:
        jobs = tuple(self._get_inputs())
        if not jobs:
            return False
        self._sema.acquire()
        task = self._loop.create_task(
            self.outbound_call(jobs, reason, training=training)
        )
        self._active[task] = jobs
        task.add_done_callback(self._outbound_done)
        return True

    def _outbound_done(self, task: asyncio.Task[None]) -> None:
        jobs = self._active.pop(task)
        if task.cancelled():
            for job in jobs:
                if not job.request.future.done():
                    self._reject(job, _DispatchCancelled(), "cancelled")
        self._sema.release()

    async def outbound_call(
        self, jobs: tuple[Job[T_IN, T_OUT], ...], reason: str, *, training: bool
    ) -> None:
        start = self._now()
        self._log_queue("dispatch", start)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Batch dispatch dispatcher=%s reason=%s batch_size=%d jobs=%d oldest_wait_ms=%.3f",
                self.name,
                reason,
                sum(job.size for job in jobs),
                len(jobs),
                (start - jobs[0].enqueue_time) * 1000,
            )
        try:
            outputs = await self.callback(tuple(job.data for job in jobs))
            assert len(outputs) == len(jobs)
            for job, output in zip(jobs, outputs):
                self._finish(job, output)
        except Exception as exc:  # noqa: BLE001
            for job in jobs:
                self._finish(job, exc)
        else:
            try:
                self.optimizer.log_outbound(
                    n=len(jobs),
                    wait=0 if training else start - jobs[0].enqueue_time,
                    duration=self._now() - start,
                )
            except Exception:
                logger.exception("Error updating the batch optimizer")

    def _finish(self, job: Job[T_IN, T_OUT], result: T_OUT | Exception) -> None:
        request = job.request
        if request.future.done():
            return
        if isinstance(result, Exception):
            self._remove_waiting(request.future)
            request.outputs.clear()
            request.future.set_result(result)
            return
        if not request.outputs and request.remaining_parts == 1 and job.offset == 0:
            request.future.set_result(result)
            return

        request.remaining_parts -= 1
        request.outputs[job.offset] = result
        if request.remaining_parts == 0:
            from ..runner.container import AutoContainer

            try:
                outputs = [
                    request.outputs[offset] for offset in sorted(request.outputs)
                ]
                result, _ = AutoContainer.batches_to_batch(outputs, self.batch_dim[1])
            except Exception as exc:  # noqa: BLE001
                result = exc
            request.outputs.clear()
            request.future.set_result(result)

    def _get_inputs(self) -> t.Iterator[Job[T_IN, T_OUT]]:
        batch_size = 0
        while self._queue and batch_size < self.max_batch_size:
            job = self._oldest_job
            available = self.max_batch_size - batch_size
            if job.size <= available:
                self._remove_waiting(job.request.future)
            else:
                try:
                    job = self._split_job(job, available)
                except Exception as exc:  # noqa: BLE001
                    self._finish(job, exc)
                    continue
            batch_size += job.size
            yield job

    def _split_job(self, job: Job[T_IN, T_OUT], size: int) -> Job[T_IN, T_OUT]:
        from ..runner.container import AutoContainer

        first, rest = AutoContainer.batch_to_batches(
            job.data, [0, size, job.size], self.batch_dim[0]
        )
        job.request.remaining_parts += 1
        self._queue[job.request.future] = attr.evolve(
            job, data=rest, size=job.size - size, offset=job.offset + size
        )
        self._queued_items -= size
        return attr.evolve(job, data=first, size=size)
