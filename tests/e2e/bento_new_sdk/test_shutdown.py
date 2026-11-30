import pytest
from starlette.testclient import TestClient

import bentoml
from _bentoml_impl.client import RemoteProxy
from _bentoml_sdk.service import set_current_service
from bentoml._internal.context import request_tempdir_pool
from bentoml.container import BentoMLContainer
from bentoml.exceptions import BentoMLException


def test_service_releases_resources_after_failing_shutdown_hook(monkeypatch):
    cleanup_events: list[str] = []
    close_proxy = RemoteProxy.close
    cleanup_tempdirs = request_tempdir_pool.cleanup

    async def record_proxy_close(proxy):
        await close_proxy(proxy)
        cleanup_events.append("proxy closed")

    def record_tempdir_cleanup():
        cleanup_tempdirs()
        cleanup_events.append("request directories removed")

    monkeypatch.setattr(RemoteProxy, "close", record_proxy_close)
    monkeypatch.setattr(request_tempdir_pool, "cleanup", record_tempdir_cleanup)

    @bentoml.service(metrics={"enabled": False})
    class TeardownService:
        @bentoml.on_shutdown
        def a_failing_hook(self):
            cleanup_events.append("failing hook ran")
            raise RuntimeError("shutdown hook failed")

        @bentoml.on_shutdown
        async def b_async_hook(self):
            cleanup_events.append("async hook ran")

    config = BentoMLContainer.config.get()
    try:
        with pytest.raises(RuntimeError, match="shutdown hook failed"):
            with TestClient(TeardownService.to_asgi()):
                assert isinstance(bentoml.get_current_service(), TeardownService.inner)

        with pytest.raises(BentoMLException, match="service isn't instantiated"):
            bentoml.get_current_service()
        assert cleanup_events == [
            "failing hook ran",
            "async hook ran",
            "proxy closed",
            "request directories removed",
        ]
    finally:
        set_current_service(None)
        BentoMLContainer.config.set(config)
