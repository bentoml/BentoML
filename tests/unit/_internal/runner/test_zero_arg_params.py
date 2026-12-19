from __future__ import annotations

from bentoml._internal.marshal.dispatcher import CorkDispatcher
from bentoml._internal.runner.container import ParamsContainer
from bentoml._internal.runner.utils import Params
from bentoml._internal.runner.utils import payload_paramss_to_batch_params


def test_empty_params_all_equal_and_iter():
    empty = Params()
    assert empty.all_equal() is True
    assert list(empty.iter()) == []

    assert Params(1, 1).all_equal() is True
    assert Params(1, 2).all_equal() is False


def test_payload_paramss_to_batch_params_zero_args():
    batched, indices = payload_paramss_to_batch_params([Params(), Params()], 0)
    assert batched.args == ()
    assert batched.kwargs == {}
    assert indices == [0, 1, 2]

    empty_batched, empty_indices = payload_paramss_to_batch_params([], 0)
    assert empty_batched.args == ()
    assert empty_batched.kwargs == {}
    assert empty_indices == []


def test_params_container_zero_args():
    assert ParamsContainer.get_batch_size(Params(), 0) == 1
    batched, indices = ParamsContainer.batches_to_batch([Params(), Params()], 0)
    assert batched.args == ()
    assert batched.kwargs == {}
    assert indices == [0, 1, 2]


def test_cork_dispatcher_default_get_batch_size_zero_args():
    dispatcher = CorkDispatcher(
        max_latency_in_ms=100,
        max_batch_size=4,
        fallback=lambda: None,
    )
    assert dispatcher.get_batch_size(Params()) == 1


def test_cork_dispatcher_does_not_coalesce_zero_arg_requests():
    import asyncio

    from bentoml._internal.marshal.dispatcher import Job

    dispatcher = CorkDispatcher(
        max_latency_in_ms=100,
        max_batch_size=4,
        fallback=lambda: None,
    )
    loop = asyncio.new_event_loop()
    try:
        j1 = Job(0.0, Params(), loop.create_future())
        j2 = Job(0.0, Params(), loop.create_future())
        dispatcher._queue.extend([j1, j2])

        batch1 = list(dispatcher._get_inputs())
        assert batch1 == [j1]

        batch2 = list(dispatcher._get_inputs())
        assert batch2 == [j2]
    finally:
        loop.close()
