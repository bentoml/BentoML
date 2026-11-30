from pathlib import Path

import httpx
import pytest
from starlette.requests import Request

import bentoml
from _bentoml_impl.server.app import ServiceAppFactory
from _bentoml_impl.tasks.result import ResultStatus
from _bentoml_impl.tasks.result import Sqlite3Store
from bentoml.container import BentoMLContainer


@pytest.mark.asyncio
async def test_local_server_keeps_task_status_after_rejecting_cancel(
    tmp_path: Path,
) -> None:
    @bentoml.service(metrics={"enabled": False})
    class TextWorker:
        @bentoml.task
        def generate(self, text: str) -> str:
            return text

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b'{"text":"sample"}'}

    config = BentoMLContainer.config.get()
    TextWorker.inject_config()
    try:
        factory = ServiceAppFactory(TextWorker)
        app = factory()
        db_file = str(tmp_path / "task_results.db")
        Sqlite3Store.init_db(db_file)
        async with (
            Sqlite3Store(db_file) as store,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            factory._result_store = store
            task_id = await store.new_entry(
                "generate",
                Request(
                    {"type": "http", "method": "POST", "path": "/generate"}, receive
                ),
            )
            params = {"task_id": task_id}
            before = await client.get("/generate/status", params=params)
            assert before.status_code == 200
            assert before.json()["status"] == ResultStatus.IN_PROGRESS.value

            rejection = await client.put("/generate/cancel", params=params)
            assert rejection.status_code == 400
            assert "cancellation is not supported" in rejection.json()["error"]

            after = await client.get("/generate/status", params=params)
            assert after.status_code == 200
            assert after.json() == before.json()
    finally:
        BentoMLContainer.config.set(config)
