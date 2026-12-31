from __future__ import annotations

import asyncio
import time
import typing as t

import httpx
import pytest

import bentoml
from bentoml._internal.marshal.dispatcher import CorkDispatcher
from bentoml._internal.marshal.dispatcher import Job


def fallback() -> t.NoReturn:
    raise RuntimeError("overloaded")


def make_dispatcher(
    max_batch_size: int = 10, **kwargs: t.Any
) -> CorkDispatcher[list[str], list[str]]:
    return CorkDispatcher(
        max_latency_in_ms=10000,
        max_batch_size=max_batch_size,
        fallback=fallback,
        get_batch_size=len,
        **kwargs,
    )


def enqueue(
    dispatcher: CorkDispatcher[list[str], list[str]], *inputs: list[str]
) -> None:
    for i, data in enumerate(inputs):
        key = dispatcher.get_batch_key(data) if dispatcher.get_batch_key else None
        dispatcher._queue.append(
            Job(float(i), data, dispatcher._loop.create_future(), batch_key=key)
        )


def first_letter(data: list[str]) -> str:
    return data[0][0]


@pytest.mark.asyncio
async def test_inputs_are_batched_together_without_batch_key():
    dispatcher = make_dispatcher()
    enqueue(dispatcher, ["a1"], ["b1"], ["a2"])
    assert dispatcher._next_batch_info() == (3, 2.0)
    assert [job.data for job in dispatcher._get_inputs()] == [["a1"], ["b1"], ["a2"]]
    assert not dispatcher._queue


@pytest.mark.asyncio
async def test_batch_only_contains_inputs_with_the_key_of_the_first_one():
    dispatcher = make_dispatcher(get_batch_key=first_letter)
    enqueue(dispatcher, ["a1"], ["b1"], ["a2"], ["c1"], ["b2"])

    assert dispatcher._next_batch_info() == (2, 2.0)
    batches: list[list[list[str]]] = []
    while dispatcher._queue:
        batches.append([job.data for job in dispatcher._get_inputs()])
    # The remaining requests keep their order, so the oldest one is always served first
    assert batches == [[["a1"], ["a2"]], [["b1"], ["b2"]], [["c1"]]]


@pytest.mark.asyncio
async def test_split_input_keeps_its_key_and_position():
    dispatcher = make_dispatcher(max_batch_size=3, get_batch_key=first_letter)
    enqueue(dispatcher, ["a1", "a2"], ["b1"], ["a3", "a4"], ["b2"])

    assert [job.data for job in dispatcher._get_inputs()] == [["a1", "a2"], ["a3"]]
    assert [job.data for job in dispatcher._queue] == [["b1"], ["a4"], ["b2"]]
    assert [job.batch_key for job in dispatcher._queue] == ["b", "a", "b"]


@pytest.mark.asyncio
async def test_batch_key_under_concurrent_requests():
    dispatcher = make_dispatcher(max_batch_size=4, get_batch_key=first_letter)
    batches: list[list[str]] = []

    async def infer(inputs: t.Sequence[list[str]]) -> list[list[str]]:
        batches.append([item for data in inputs for item in data])
        await asyncio.sleep(0.005)
        return [[item.upper() for item in data] for data in inputs]

    call = dispatcher(infer)
    inputs = [[f"{letter}{i}"] for i in range(20) for letter in "abc"]
    try:
        results = await asyncio.wait_for(
            asyncio.gather(*(call(data) for data in inputs)), timeout=20
        )
    finally:
        dispatcher.shutdown()

    assert results == [[data[0].upper()] for data in inputs]
    assert all(len({item[0] for item in batch}) == 1 for batch in batches)
    assert max(map(len, batches)) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "batch_key, error",
    [(lambda data: {}[data[0]], KeyError), (lambda data: list(data), TypeError)],
    ids=["raises", "unhashable"],
)
async def test_invalid_batch_key_only_fails_its_own_request(
    batch_key: t.Callable[[list[str]], t.Any], error: type[Exception]
):
    def get_batch_key(data: list[str]) -> t.Hashable:
        return "good" if data == ["good"] else batch_key(data)

    dispatcher = make_dispatcher(get_batch_key=get_batch_key)

    async def infer(inputs: t.Sequence[list[str]]) -> t.Sequence[list[str]]:
        return inputs

    call = dispatcher(infer)
    try:
        good, bad = await asyncio.wait_for(
            asyncio.gather(call(["good"]), call(["bad"]), return_exceptions=True),
            timeout=10,
        )
    finally:
        dispatcher.shutdown()
    assert good == ["good"]
    assert isinstance(bad, error)


@pytest.mark.asyncio
async def test_batch_key_not_equal_to_itself():
    dispatcher = make_dispatcher(get_batch_key=lambda _: float("nan"))

    async def infer(inputs: t.Sequence[list[str]]) -> t.Sequence[list[str]]:
        return inputs

    call = dispatcher(infer)
    try:
        results = await asyncio.wait_for(
            asyncio.gather(call(["a"]), call(["b"])), timeout=10
        )
    finally:
        dispatcher.shutdown()
    assert results == [["a"], ["b"]]


def test_batch_key_of_service_api():
    batches: list[list[str]] = []

    @bentoml.service
    class Embedding:
        @bentoml.api(batchable=True, batch_key=lambda texts: len(texts[0]))
        def embed(self, texts: t.List[str]) -> t.List[int]:
            batches.append(texts)
            time.sleep(0.01)
            return [len(text) for text in texts]

    async def run() -> list[t.Any]:
        app = Embedding.to_asgi()
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                responses = await asyncio.gather(
                    *(
                        client.post("/embed", json={"texts": ["x" * (i % 3 + 1)]})
                        for i in range(30)
                    )
                )
        return [response.json() for response in responses]

    assert asyncio.run(run()) == [[i % 3 + 1] for i in range(30)]
    assert all(len({len(text) for text in batch}) == 1 for batch in batches)
    assert max(map(len, batches)) > 1


def test_batch_key_must_be_callable():
    with pytest.raises(TypeError):

        @bentoml.api(batchable=True, batch_key="length")  # type: ignore
        def embed(self: t.Any, texts: t.List[str]) -> t.List[int]: ...
