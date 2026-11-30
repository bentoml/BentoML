from pathlib import Path

import pytest
from starlette.responses import Response
from starlette.testclient import TestClient

import bentoml
from _bentoml_impl.tasks import Sqlite3Store
from _bentoml_impl.tasks.serde import JSONSerde
from bentoml._internal.configuration.containers import BentoMLContainer


def test_task_returns_a_file_from_local_store(tmp_path: Path) -> None:
    result_file = tmp_path / "report.txt"
    result_file.write_bytes(b"generated report\n")
    db_path = str(tmp_path / "task_result.db")
    Sqlite3Store.init_db(db_path)

    @bentoml.service(metrics={"enabled": False})
    class Report:
        @bentoml.task
        def generate(self) -> Path:
            return result_file

    with (
        BentoMLContainer.result_store_file.patch(db_path),
        TestClient(Report.to_asgi()) as client,
    ):
        task = client.post("/generate/submit", json={}).json()
        params = {"task_id": task["task_id"]}
        status = client.get("/generate/status", params=params)
        response = client.get("/generate/get", params=params)

    assert status.json()["status"] == "completed"
    assert response.status_code == 200
    assert response.content == result_file.read_bytes()
    assert (
        response.headers["content-disposition"] == 'attachment; filename="report.txt"'
    )
    assert response.headers["content-length"] == str(result_file.stat().st_size)


@pytest.mark.asyncio
async def test_task_result_serialization_preserves_raw_headers() -> None:
    serde = JSONSerde()
    response = Response(b"result", headers={"X-Title": "café"}, status_code=201)
    response.set_cookie("first", "one")
    response.set_cookie("second", "two")

    restored = await serde.deserialize_response(
        await serde.serialize_response(response)
    )

    assert restored.status_code == response.status_code
    assert restored.raw_headers == response.raw_headers
    assert restored.body == response.body
