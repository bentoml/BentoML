from __future__ import annotations

import time

import pytest
from starlette.testclient import TestClient

import bentoml
from bentoml._internal.configuration.containers import BentoMLContainer


@pytest.mark.parametrize("db_file", ["result.db", ":memory:"])
def test_task_on_asgi_app(tmp_path, db_file):
    @bentoml.service(metrics={"enabled": False})
    class TestService:
        @bentoml.task
        def add(self, a: int) -> int:
            return a + 1

    if db_file != ":memory:":
        db_file = str(tmp_path / db_file)
    BentoMLContainer.result_store_file.set(db_file)
    try:
        with TestClient(TestService.to_asgi()) as client:
            response = client.post("/add/submit", json={"a": 1})
            assert response.status_code == 200, response.text
            params = {"task_id": response.json()["task_id"]}
            for _ in range(100):
                status = client.get("/add/status", params=params).json()["status"]
                if status != "in_progress":
                    break
                time.sleep(0.1)
            assert status == "completed"
            assert client.get("/add/get", params=params).json() == 2
    finally:
        BentoMLContainer.result_store_file.reset()
