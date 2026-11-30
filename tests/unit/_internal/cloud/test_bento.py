from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from bentoml import Tag
from bentoml._internal.bento import BentoStore
from bentoml._internal.bento.bento import BentoInfo
from bentoml._internal.cloud.bento import BentoAPI
from bentoml._internal.cloud.client import RestApiClientV1
from bentoml._internal.cloud.deployment import ensure_bento
from bentoml._internal.cloud.yatai import YataiClient
from bentoml.exceptions import BentoMLException


@pytest.fixture
def bento_store(tmp_path: Path):
    store = BentoStore(tmp_path)
    info = BentoInfo(tag=Tag("test_bento", "v1"), service="service:svc")
    with store.register(info.tag) as path:
        with Path(path, "bento.yaml").open("w") as stream:
            info.dump(stream)
    return store


@pytest.fixture
def remote_client():
    requests = []

    def respond(request: httpx.Request):
        requests.append(request.url.path)
        if request.url.path.endswith("/bentos"):
            return httpx.Response(
                200, json={"items": [], "start": 0, "count": 0, "total": 0}
            )
        return httpx.Response(404)

    with httpx.Client(
        base_url="https://cloud.example", transport=httpx.MockTransport(respond)
    ) as session:
        yield SimpleNamespace(v1=RestApiClientV1(session)), requests


@pytest.fixture(params=[False, True], ids=["bentocloud", "yatai"])
def pull_bento(request, remote_client, monkeypatch):
    client, _ = remote_client
    if request.param:
        monkeypatch.setattr(
            "bentoml._internal.cloud.yatai.get_rest_api_client",
            lambda context: client.v1,
        )
        return YataiClient().pull_bento
    return BentoAPI(client).pull


@pytest.mark.parametrize("version", [None, "latest", "v1"])
@pytest.mark.parametrize("force", [False, True])
def test_pull_uses_resolved_local_tag(
    bento_store, remote_client, pull_bento, version, force
):
    _, requests = remote_client
    query = Tag("test_bento", version)

    if force:
        with pytest.raises(BentoMLException, match="not found"):
            pull_bento(query, force=True, bento_store=bento_store)
        assert requests == ["/api/v1/bento_repositories/test_bento/bentos/v1"]
        assert bento_store.list() == []
    else:
        assert pull_bento(query, bento_store=bento_store).tag == Tag("test_bento", "v1")
        assert requests == []
    assert query == Tag("test_bento", version)


@pytest.mark.parametrize("version", [None, "latest", "v1"])
def test_pull_missing_local_bento_preserves_requested_version(
    bento_store, remote_client, pull_bento, version
):
    _, requests = remote_client
    query = Tag("missing", version)
    error = "version can not be None" if version is None else "not found"
    with pytest.raises(BentoMLException, match=error):
        pull_bento(query, force=True, bento_store=bento_store)
    expected_requests = (
        []
        if version is None
        else [f"/api/v1/bento_repositories/missing/bentos/{version}"]
    )
    assert requests == expected_requests
    assert [bento.tag for bento in bento_store.list()] == [Tag("test_bento", "v1")]
    assert query == Tag("missing", version)


@pytest.mark.parametrize("version", [None, "latest", "v1"])
def test_ensure_local_bento_uses_resolved_tag(bento_store, remote_client, version):
    client, requests = remote_client
    query = Tag("test_bento", version)
    bento = ensure_bento(
        bento=query, push=False, _bento_store=bento_store, _client=client
    )
    assert bento.tag == Tag("test_bento", "v1")
    assert requests == ["/api/v1/bento_repositories/test_bento/bentos/v1"]
    assert query == Tag("test_bento", version)
