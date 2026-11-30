import pytest
from starlette.applications import Starlette

import bentoml
from _bentoml_impl.client.proxy2 import RemoteProxy


@pytest.mark.asyncio
async def test_dependency_exposes_client_url_before_connecting() -> None:
    url = "https://example.test/models/"
    proxy = bentoml.depends(url=url).get()
    try:
        assert proxy.client_url == url
    finally:
        await proxy.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "app", "expected"),
    [
        ("tcp://[::1]:3001", None, "http://[::1]:3001"),
        ("file:///tmp/bentoml.sock", None, "http://127.0.0.1:3000"),
        ("http://example.test", Starlette(), "http://127.0.0.1:3000"),
    ],
)
async def test_client_url_uses_effective_transport_base(
    url: str, app: Starlette | None, expected: str
) -> None:
    proxy = RemoteProxy(url, app=app)
    try:
        assert proxy.client_url == expected
    finally:
        await proxy.close()
