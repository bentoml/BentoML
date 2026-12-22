from __future__ import annotations

import importlib.util
import sys
import types


def _ensure_stub_modules() -> None:
    """Provide minimal stubs for optional heavy deps when running in a slim venv."""

    def _stub_module(name: str, is_pkg: bool = False) -> types.ModuleType:
        mod = sys.modules.get(name)
        if mod is None:
            mod = types.ModuleType(name)
            if is_pkg:
                mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = mod
        return mod

    if importlib.util.find_spec("jinja2") is None:
        j2 = _stub_module("jinja2", is_pkg=True)
        j2.Environment = type("Environment", (), {})  # type: ignore[attr-defined]
        j2_loaders = _stub_module("jinja2.loaders")
        j2_loaders.FileSystemLoader = type("FileSystemLoader", (), {})  # type: ignore[attr-defined]
        j2_sandbox = _stub_module("jinja2.sandbox")
        j2_sandbox.SandboxedEnvironment = type("SandboxedEnvironment", (), {})  # type: ignore[attr-defined]

    if importlib.util.find_spec("pathspec") is None:
        ps = _stub_module("pathspec", is_pkg=True)
        ps.PathSpec = type(
            "PathSpec",
            (),
            {"from_lines": classmethod(lambda cls, *args, **kwargs: cls())},
        )  # type: ignore[attr-defined]

    if importlib.util.find_spec("fsspec") is None:
        _stub_module("fsspec", is_pkg=True)
        reg = _stub_module("fsspec.registry")
        reg.known_implementations = {}  # type: ignore[attr-defined]
        spec = _stub_module("fsspec.spec")
        spec.AbstractFileSystem = object  # type: ignore[attr-defined]

    if importlib.util.find_spec("httpx_ws") is None:
        hws = _stub_module("httpx_ws", is_pkg=True)
        hws.WebSocketNetworkError = Exception  # type: ignore[attr-defined]
        hws.connect_ws = object  # type: ignore[attr-defined]
        hws.aconnect_ws = object  # type: ignore[attr-defined]

    if importlib.util.find_spec("wsproto") is None:
        _stub_module("wsproto", is_pkg=True)
        wsu = _stub_module("wsproto.utilities")
        wsu.LocalProtocolError = Exception  # type: ignore[attr-defined]

    if importlib.util.find_spec("dateutil") is None:
        _stub_module("dateutil", is_pkg=True)
        du_parser = _stub_module("dateutil.parser")
        du_parser.parse = lambda *args, **kwargs: None  # type: ignore[attr-defined]


_ensure_stub_modules()

from _bentoml_sdk.decorators import api
from _bentoml_sdk.decorators import task
from _bentoml_sdk.method import APIMethod


def test_api_decorator_respects_name() -> None:
    class MyService:
        @api(name="custom_predict")
        def predict(self, x: int) -> int:
            return x

    assert MyService.predict.name == "custom_predict"
    assert MyService.predict.route == "/predict"
    assert MyService.predict.schema()["name"] == "custom_predict"


def test_task_decorator_respects_name() -> None:
    class MyService:
        @task(name="custom_task", route="/v2/run")
        def run_job(self, x: int) -> int:
            return x

    assert MyService.run_job.name == "custom_task"
    assert MyService.run_job.route == "/v2/run"


def test_api_decorator_defaults_name_to_func_name() -> None:
    class MyService:
        @api
        def echo(self, text: str) -> str:
            return text

    assert MyService.echo.name == "echo"


def test_apimethod_accepts_name() -> None:
    def fn(self, x: int) -> int:
        return x

    method = APIMethod(fn, name="explicit_name")
    assert method.name == "explicit_name"
