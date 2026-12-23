from __future__ import annotations

import asyncio
import importlib
import sys
import types
from types import SimpleNamespace

import pytest


@pytest.fixture()
def ray_module(monkeypatch: pytest.MonkeyPatch):
    """Import ``bentoml._internal.ray`` against a minimal stand-in for ray.serve.

    The module only needs ``serve.deployment`` and ``serve.batch`` to build the
    deployment class, so this runs without ray installed (ray[serve] is not
    available on every supported Python version).
    """

    class FakeDeployment:
        def __init__(self, cls):
            self.cls = cls

    serve = types.ModuleType("ray.serve")
    serve.deployment = lambda cls, name=None, **kwargs: FakeDeployment(cls)  # type: ignore[attr-defined]
    serve.batch = lambda **kwargs: lambda fn: fn  # type: ignore[attr-defined]

    ray = types.ModuleType("ray")
    ray.serve = serve  # type: ignore[attr-defined]
    runtime_env = types.ModuleType("ray.runtime_env")
    runtime_env.RuntimeEnv = object  # type: ignore[attr-defined]
    deployment = types.ModuleType("ray.serve.deployment")
    deployment.Deployment = FakeDeployment  # type: ignore[attr-defined]
    private = types.ModuleType("ray.serve._private")
    http_util = types.ModuleType("ray.serve._private.http_util")
    http_util.BufferedASGISender = object  # type: ignore[attr-defined]
    http_util.ASGIHTTPSender = object  # type: ignore[attr-defined]

    for name, mod in {
        "ray": ray,
        "ray.serve": serve,
        "ray.runtime_env": runtime_env,
        "ray.serve.deployment": deployment,
        "ray.serve._private": private,
        "ray.serve._private.http_util": http_util,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    from bentoml._internal.utils import pkg

    monkeypatch.setattr(pkg, "pkg_version_info", lambda name: (2, 9, 0))
    monkeypatch.delitem(sys.modules, "bentoml._internal.ray", raising=False)
    yield importlib.import_module("bentoml._internal.ray")
    sys.modules.pop("bentoml._internal.ray", None)


def _runner(method_names: list[str], calls: list[str]):
    class Method:
        def __init__(self, name: str):
            self.name = name

        async def async_run(self, *args, **kwargs):
            calls.append(self.name)
            return self.name

    class Runner:
        name = "runner"

        def __init__(self):
            self.runner_methods = [
                SimpleNamespace(
                    name=name,
                    config=SimpleNamespace(batchable=False, batch_dim=(0, 0)),
                )
                for name in method_names
            ]

        def init_local(self, quiet: bool = False):
            pass

        def __getattr__(self, name: str):
            return Method(name)

    return Runner()


def test_each_runner_method_dispatches_to_itself(ray_module):
    calls: list[str] = []
    svc = SimpleNamespace(runners=[_runner(["predict", "predict_proba"], calls)])

    deployment = ray_module._get_runner_deployment(svc, "runner", {}, False, {})
    instance = deployment.cls()

    assert asyncio.run(instance.predict(1)) == "predict"
    assert asyncio.run(instance.predict_proba(1)) == "predict_proba"
    assert calls == ["predict", "predict_proba"]
