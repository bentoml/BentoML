from __future__ import annotations

import json
from pathlib import Path

import attrs
import pydantic
import pytest
from cattrs.errors import ClassValidationError
from fastapi import FastAPI
from starlette.testclient import TestClient

import bentoml
from _bentoml_sdk.service import Service as SDKService


@bentoml.service(metrics={"enabled": False})
class Model:
    model = {"hello": "world"}

    @bentoml.api()
    def get(self, key: str) -> str:
        return self.model.get(key, "")


@bentoml.service(metrics={"enabled": False})
class RootInput:
    @bentoml.api()
    def get(self, key: str, /) -> str:
        return f"root-{key}"

    @bentoml.api()
    def read(self, path: Path, /) -> str:
        return path.read_text()

    @bentoml.api
    def chat(self, messages: list[str], /) -> str:
        return " ".join(messages)


class InputModel(pydantic.BaseModel):
    key: str


@bentoml.service(metrics={"enabled": False})
class RootModelInput:
    @bentoml.api
    def get(self, input: InputModel, /) -> str:
        return f"root-{input.key}"


@bentoml.service(metrics={"enabled": False})
class Service:
    model = bentoml.depends(Model)

    @bentoml.api()
    def get(self, key: str) -> dict[str, str]:
        return {"value": self.model.get(key)}


@pytest.mark.parametrize(
    ("options", "expected_contact"),
    [
        ({}, {"name": "BentoML Team", "email": "contact@bentoml.com"}),
        ({"contact": None}, {"name": "BentoML Team", "email": "contact@bentoml.com"}),
        (
            {
                "contact": {
                    "name": "Example ML Team",
                    "url": "https://example.org/support",
                    "email": "ml@example.org",
                }
            },
            {
                "name": "Example ML Team",
                "url": "https://example.org/support",
                "email": "ml@example.org",
            },
        ),
        ({"contact": {"email": "ml@example.org"}}, {"email": "ml@example.org"}),
        ({"contact": {}}, {}),
        ({"contact": {"email": None}}, {}),
        ({"contact": {"name": 42}}, {"name": "42"}),
    ],
    ids=["omitted", "none", "full", "partial", "empty", "null-field", "coercion"],
)
def test_simple_service(options, expected_contact):
    service = bentoml.service(Model.inner, metrics={"enabled": False}, **options)
    baseline = Model.openapi_spec.asdict()
    expected = {**baseline, "info": {**baseline["info"], "contact": expected_contact}}
    assert service.openapi_spec.asdict() == expected
    assert "contact" not in service.config
    # Reconstructing an attrs service receives its already-structured Contact.
    assert attrs.evolve(service).openapi_spec.asdict() == expected

    with TestClient(app=service.to_asgi()) as client:
        resp = client.post("/get", json={"key": "hello"})
        assert resp.status_code == 200
        assert resp.text == "world"
        resp = client.get("/docs.json")
        assert resp.status_code == 200
        # JSON normalizes the OpenAPI mapping's integer response-status keys.
        assert resp.json() == json.loads(json.dumps(expected))


def test_service_contact_rejects_unknown_fields():
    with pytest.raises(ClassValidationError):
        bentoml.service(Model.inner, contact={"unexpected": "value"})


@pytest.mark.parametrize("options", [{}, {"contact": None}])
def test_service_class_without_contact_keyword(options):
    class CustomService(SDKService):
        def __init__(self, *args, **kwargs):
            assert "contact" not in kwargs
            super().__init__(*args, **kwargs)

    service = bentoml.service(Model.inner, service_class=CustomService, **options)
    assert service.openapi_spec.asdict() == Model.openapi_spec.asdict()
    # Adding optional metadata must not shift existing positional arguments.
    assert SDKService("Model", {}, Model.inner).inner is Model.inner


def test_composed_service():
    with TestClient(app=Service.to_asgi()) as client:
        resp = client.post("/get", json={"key": "hello"})

        assert resp.status_code == 200
        assert resp.json() == {"value": "world"}


def test_service_root_input(tmp_path: Path):
    with TestClient(app=RootInput.to_asgi()) as client:
        resp = client.post("/get", content="hello")

        assert resp.status_code == 200
        assert resp.text == "root-hello"

        tmp_path.joinpath("test.txt").write_text("hello")
        resp = client.post("/read", content=tmp_path.joinpath("test.txt").read_bytes())

        assert resp.status_code == 200
        assert resp.text == "hello"

        resp = client.post("/chat", json=["hello", "world"])

        assert resp.status_code == 200
        assert resp.text == "hello world"

    with TestClient(app=RootModelInput.to_asgi()) as client:
        resp = client.post("/get", json={"key": "hello"})

        assert resp.status_code == 200
        assert resp.text == "root-hello"


app = FastAPI()


@bentoml.service(path_prefix="/test-path", contact={"name": "Prefix Team"})
@bentoml.asgi_app(app, path="/fastapi")
class PrefixedService:
    @bentoml.api()
    def ping(self) -> str:
        return "pong"

    @app.get("/greet/{name}")
    def greet(self, name: str):
        return {"message": f"hello {name}"}


def test_service_with_path_prefix():
    assert PrefixedService.path_prefix == "/test-path"
    assert PrefixedService.config["endpoints"]["livez"] == "/test-path/livez"

    with TestClient(app=PrefixedService.to_asgi(True)) as client:
        resp = client.get("/test-path")
        assert resp.status_code == 200

        resp = client.get("/test-path/docs.json")
        assert resp.status_code == 200
        assert resp.json()["info"]["contact"] == {"name": "Prefix Team"}

        resp = client.get("/test-path/livez")
        assert resp.status_code == 200

        resp = client.get("/test-path/metrics")
        assert resp.status_code == 200

        resp = client.get("/test-path/fastapi/greet/world")

        assert resp.status_code == 200
        assert resp.json() == {"message": "hello world"}

        resp = client.post("/test-path/ping")

        assert resp.status_code == 200
        assert resp.text == "pong"
