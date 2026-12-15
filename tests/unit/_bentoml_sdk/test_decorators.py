from __future__ import annotations

import pytest

from _bentoml_sdk.decorators import api
from _bentoml_sdk.decorators import on_deployment
from _bentoml_sdk.decorators import on_shutdown
from _bentoml_sdk.decorators import on_startup
from _bentoml_sdk.method import APIMethod


def test_on_startup_and_shutdown():
    @on_startup
    def start(self):
        return "started"

    @on_shutdown
    def stop(self):
        return "stopped"

    assert getattr(start, "__bentoml_startup_hook__", False) is True
    assert getattr(stop, "__bentoml_shutdown_hook__", False) is True


def test_on_deployment_function_and_staticmethod():
    @on_deployment
    def deploy_fn():
        return "deployed"

    assert isinstance(deploy_fn, staticmethod)
    assert getattr(deploy_fn.__func__, "__bentoml_deployment_hook__", False) is True

    @on_deployment
    @staticmethod
    def deploy_static():
        return "deployed_static"

    assert isinstance(deploy_static, staticmethod)
    assert getattr(deploy_static.__func__, "__bentoml_deployment_hook__", False) is True


def test_api_decorator_without_args():
    @api
    def predict(self, x: int) -> int:
        return x + 1

    assert isinstance(predict, APIMethod)
    assert predict.name == "predict"
    assert predict.route == "/predict"
    assert predict.batchable is False


def test_api_decorator_with_args():
    @api(
        route="/custom",
        batchable=True,
        batch_dim=(0, 1),
        max_batch_size=32,
        max_latency_ms=5000,
    )
    def infer(self, x: list[int]) -> list[int]:
        return x

    assert isinstance(infer, APIMethod)
    assert infer.name == "infer"
    assert infer.route == "/custom"
    assert infer.batchable is True
    assert infer.batch_dim == (0, 1)
    assert infer.max_batch_size == 32
    assert infer.max_latency_ms == 5000


def test_api_decorator_rejects_dunder_name():
    with pytest.raises(ValueError, match="cannot start with '__'"):

        @api
        def __hidden(self, x: int) -> int:
            return x
