from contextlib import nullcontext

import anyio
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.responses import PlainTextResponse
from starlette.responses import Response
from starlette.routing import Route

import bentoml
from _bentoml_impl.client import AsyncTask
from _bentoml_impl.client import RemoteProxy
from _bentoml_impl.client import Task
from _bentoml_impl.tasks import ResultStatus
from bentoml.container import BentoMLContainer
from bentoml.exceptions import BentoMLException


@bentoml.service
class TextWorker:
    @bentoml.task
    def generate_sync(self, text: str) -> str:
        return text

    @bentoml.task
    async def generate_async(self, text: str) -> str:
        return text


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    ("operation", "route", "method", "expected"),
    [
        ("get_status", "status", "GET", ResultStatus.COMPLETED),
        ("get", "get", "GET", "generated text"),
        ("cancel", "cancel", "PUT", None),
        ("retry", "retry", "POST", "retried-task"),
    ],
)
async def test_remote_task_endpoint_dispatch(
    is_async: bool, operation: str, route: str, method: str, expected: object
) -> None:
    name = "generate_async" if is_async else "generate_sync"
    endpoint = TextWorker.apis[name]
    requests_seen: list[str] = []

    async def task_operation(request: Request) -> Response:
        requests_seen.append(request.query_params["task_id"])
        if operation == "get_status":
            return JSONResponse({"status": "completed"})
        if operation == "get":
            return PlainTextResponse("generated text")
        if operation == "retry":
            return JSONResponse({"task_id": "retried-task"})
        return JSONResponse(
            {"error": "task cancellation is not supported in local development server"},
            status_code=400,
        )

    app = Starlette(
        routes=[Route(f"{endpoint.route}/{route}", task_operation, methods=[method])]
    )
    configuration = BentoMLContainer.config.get()
    TextWorker.inject_config()
    try:
        proxy = RemoteProxy(
            "http://127.0.0.1:3000",
            service=TextWorker,
            app=app,
            media_type="application/json",
        )
        try:
            await proxy.__aenter__()
            invoke = getattr(getattr(proxy, name), operation)
            result = None
            outcome = (
                pytest.raises(
                    BentoMLException, match="task cancellation is not supported"
                )
                if operation == "cancel"
                else nullcontext()
            )
            with outcome:
                if is_async:
                    result = await invoke("original-task")
                else:
                    result = await anyio.to_thread.run_sync(invoke, "original-task")
        finally:
            await proxy.close()

        assert requests_seen == ["original-task"]
        if operation == "retry":
            assert isinstance(result, AsyncTask if is_async else Task)
            assert result.id == expected
        else:
            assert result == expected
    finally:
        BentoMLContainer.config.set(configuration)
