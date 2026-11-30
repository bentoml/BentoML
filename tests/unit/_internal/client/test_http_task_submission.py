import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount
from starlette.routing import Route

import bentoml
from _bentoml_impl.client.http import HTTPClient
from _bentoml_impl.client.http import _task_submit_url
from _bentoml_impl.tasks import ResultStatus


@bentoml.service
class TaskService:
    @bentoml.task
    async def generate(self, prompt: str) -> str:
        return prompt


def task_app(prefix: str) -> Starlette:
    async def schema(request: Request) -> JSONResponse:
        return JSONResponse(TaskService.schema())

    async def submit(request: Request) -> JSONResponse:
        assert await request.json() == {"prompt": "test"}
        return JSONResponse({"task_id": "test-id"})

    async def status(request: Request) -> JSONResponse:
        assert request.query_params["task_id"] == "test-id"
        return JSONResponse({"status": "completed"})

    app = Starlette(
        routes=[
            Route("/schema.json", schema),
            Route("/generate/submit", submit, methods=["POST"]),
            Route("/generate/status", status),
        ]
    )
    return Starlette(routes=[Mount(prefix, app)]) if prefix else app


@pytest.fixture(params=["", "/deployment"])
def task_url(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    prefix = request.param
    task_server = task_app(prefix)
    make_client = HTTPClient._make_client

    def make_in_process_client(client_cls, url, headers, timeout, app=None):
        return make_client(client_cls, url, headers, timeout, app=task_server)

    monkeypatch.setattr(
        HTTPClient, "_make_client", staticmethod(make_in_process_client)
    )
    return f"http://localhost{prefix}"


@pytest.mark.asyncio
async def test_async_http_task_submission(task_url: str) -> None:
    async with bentoml.AsyncHTTPClient(task_url, server_ready_timeout=0) as client:
        task = await client.generate.submit("test")
        assert task.id == "test-id"
        assert await task.get_status() is ResultStatus.COMPLETED


def test_task_submit_url_keeps_escaped_path_and_query() -> None:
    url = httpx.URL("http://localhost/mount%2Fname/generate?x=y%2Fz")
    assert _task_submit_url(url).raw_path == b"/mount%2Fname/generate/submit?x=y%2Fz"
