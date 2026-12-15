from __future__ import annotations

import pathlib

import pytest

from _bentoml_sdk.io_models import IterableResponse
from _bentoml_sdk.io_models import is_file_type


def test_is_file_type():
    assert is_file_type(pathlib.Path)
    assert is_file_type(pathlib.PurePosixPath)
    assert not is_file_type(str)
    assert not is_file_type(int)


@pytest.mark.asyncio
async def test_iterable_response_streams_chunks():
    chunks = [b"hello ", b"world"]
    resp = IterableResponse(chunks, media_type="text/plain", status_code=200)
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request"}

    async def send(message: dict):
        sent.append(message)

    await resp({}, receive, send)

    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 200
    assert sent[1] == {
        "type": "http.response.body",
        "body": b"hello ",
        "more_body": True,
    }
    assert sent[2] == {
        "type": "http.response.body",
        "body": b"world",
        "more_body": True,
    }
    assert sent[3] == {"type": "http.response.body", "body": b"", "more_body": False}
