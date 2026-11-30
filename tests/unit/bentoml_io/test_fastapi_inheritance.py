import sys

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

import bentoml
from bentoml.container import BentoMLContainer


@pytest.fixture(autouse=True)
def restore_service_config():
    config = BentoMLContainer.config.get()
    yield
    BentoMLContainer.config.set(config)


def test_fastapi_class_view_inherited_from_service_base():
    app = FastAPI()

    class Greeter:
        @app.get("/greet/{name}")
        def greet(self, name: str):
            return {"message": f"{self.prefix}, {name}!"}

        @app.get("/shared/{name}")
        def shared(self, name: str):
            return {"message": f"{self.prefix} again, {name}!"}

    @bentoml.service(metrics={"enabled": False})
    @bentoml.asgi_app(app, path="/api")
    class GreetingService(Greeter):
        prefix = "Hello"

        def shared(self, name: str):
            return {"unused": name}

    with TestClient(GreetingService.to_asgi()) as client:
        response = client.get("/api/greet/world")
        assert response.status_code == 200
        assert response.json() == {"message": "Hello, world!"}

        response = client.get("/api/shared/world")
        assert response.status_code == 200
        assert response.json() == {"message": "Hello again, world!"}


def test_static_fastapi_endpoint_does_not_receive_service_instance():
    app = FastAPI()

    @bentoml.service(metrics={"enabled": False})
    @bentoml.asgi_app(app, path="/api")
    class StaticApp:
        @staticmethod
        @app.get("/message")
        def message():
            return {"message": "static"}

    with TestClient(StaticApp.to_asgi()) as client:
        response = client.get("/api/message")
        assert response.status_code == 200
        assert response.json() == {"message": "static"}


@pytest.mark.skipif(sys.version_info < (3, 10), reason="Requires callable staticmethod")
def test_inherited_static_endpoint_registered_as_descriptor():
    app = FastAPI()

    class StaticRoutes:
        @app.get("/message")
        @staticmethod
        def message():
            return {"message": "inherited static"}

    @bentoml.service(metrics={"enabled": False})
    @bentoml.asgi_app(app, path="/api")
    class StaticApp(StaticRoutes):
        pass

    with TestClient(StaticApp.to_asgi()) as client:
        response = client.get("/api/message")
        assert response.status_code == 200
        assert response.json() == {"message": "inherited static"}
