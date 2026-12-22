from __future__ import annotations

import importlib.util
import sys
import types
from threading import Event
from threading import Thread
from unittest.mock import patch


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

    if importlib.util.find_spec("circus") is None:
        _stub_module("circus", is_pkg=True)
        arbiter = _stub_module("circus.arbiter")
        arbiter.Arbiter = type("Arbiter", (), {})  # type: ignore[attr-defined]
        plugins = _stub_module("circus.plugins")

        class _CircusPlugin:
            def __init__(self, *args: object, **config: object) -> None:
                self.config = {k: str(v) for k, v in config.items()}

            def call(self, *args: object, **kwargs: object) -> None:
                pass

        plugins.CircusPlugin = _CircusPlugin  # type: ignore[attr-defined]

    if importlib.util.find_spec("watchfiles") is None:
        wf = _stub_module("watchfiles", is_pkg=True)
        wf.watch = lambda *args, **kwargs: iter(())  # type: ignore[attr-defined]
        wf_main = _stub_module("watchfiles.main")
        wf_main.FileChange = tuple  # type: ignore[attr-defined]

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


_ensure_stub_modules()

from bentoml._internal.utils.circus.watchfilesplugin import ServiceReloaderPlugin


def _make_plugin(tmp_path, watch_iter):
    with (
        patch(
            "bentoml._internal.utils.circus.watchfilesplugin.configure_server_logging"
        ),
        patch(
            "bentoml._internal.utils.circus.watchfilesplugin.is_editable_bentoml",
            return_value=False,
        ),
        patch.object(ServiceReloaderPlugin, "create_spec", return_value=None),
        patch(
            "bentoml._internal.utils.circus.watchfilesplugin.watch",
            side_effect=lambda *args, **kwargs: watch_iter(kwargs["stop_event"]),
        ),
    ):
        return ServiceReloaderPlugin(working_dir=str(tmp_path))


def test_handle_stop_sets_exit_event_before_joining_watcher(tmp_path) -> None:
    started = Event()

    def fake_watch(stop_event: Event):
        started.set()
        while not stop_event.is_set():
            stop_event.wait(timeout=0.05)
            yield set()

    plugin = _make_plugin(tmp_path, fake_watch)
    plugin.handle_init()
    assert started.wait(timeout=1.0)

    stopper = Thread(target=plugin.handle_stop, daemon=True)
    stopper.start()
    stopper.join(timeout=1.0)

    try:
        assert not stopper.is_alive(), (
            "handle_stop() deadlocked waiting for watcher before setting exit_event"
        )
        assert plugin.exit_event.is_set()
        assert not plugin.watcher.is_alive()
    finally:
        plugin.exit_event.set()
        plugin.watcher.join(timeout=1.0)


def test_handle_stop_without_handle_init(tmp_path) -> None:
    plugin = _make_plugin(tmp_path, lambda _stop_event: iter(()))
    plugin.handle_stop()
    assert plugin.exit_event.is_set()
