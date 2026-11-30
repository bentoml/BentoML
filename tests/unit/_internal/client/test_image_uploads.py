from __future__ import annotations

import copy
import socket
import threading
import time
import typing as t
from pathlib import Path

import pytest
import uvicorn
from PIL import Image

import bentoml
from _bentoml_impl.client.base import ClientFileManager
from _bentoml_impl.client.proxy2 import AsyncClient
from bentoml._internal.configuration.containers import BentoMLContainer


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")


@bentoml.service(metrics={"enabled": False})
class ImageService:
    @bentoml.api
    def inspect_image(self, image: Image.Image) -> dict[str, t.Any]:
        return {
            "size": list(image.size),
            "mode": image.mode,
            "pixel": list(image.getpixel((0, 0))),
        }

    @bentoml.api
    def inspect_root(self, image: Image.Image, /) -> dict[str, t.Any]:
        return {
            "size": list(image.size),
            "mode": image.mode,
            "pixel": list(image.getpixel((0, 0))),
        }


@pytest.fixture(scope="module")
def image_service_url() -> t.Iterator[str]:
    config = copy.deepcopy(BentoMLContainer.config.get())
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(ImageService.to_asgi(), loop="asyncio", log_level="error")
        )
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while (
                not server.started and thread.is_alive() and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            assert server.started
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            BentoMLContainer.config.set(config)
            assert not thread.is_alive()


@pytest.fixture(params=["new", "converted", "loaded", "jpeg", "path"])
def image_input(
    request: pytest.FixtureRequest, tmp_path: Path
) -> t.Iterator[tuple[Image.Image | Path, dict[str, t.Any]]]:
    expected = {"size": [2, 3], "mode": "RGB", "pixel": [12, 34, 56]}
    with Image.new("RGB", (2, 3), (12, 34, 56)) as original:
        if request.param == "new":
            yield original, expected
        elif request.param == "converted":
            with original.convert("RGBA") as converted:
                yield (
                    converted,
                    {"size": [2, 3], "mode": "RGBA", "pixel": [12, 34, 56, 255]},
                )
        else:
            path = tmp_path / ("image.jpg" if request.param == "jpeg" else "image.png")
            if request.param == "jpeg":
                original.paste((0, 0, 0), (0, 0, 2, 3))
                expected["pixel"] = [0, 0, 0]
            original.save(path)
            if request.param == "path":
                yield path, expected
            else:
                with Image.open(path) as loaded:
                    loaded.load()
                    if request.param == "loaded":
                        loaded.putpixel((0, 0), (78, 90, 12))
                        expected["pixel"] = [78, 90, 12]
                    yield loaded, expected
                    # The caller's image remains usable after client cleanup.
                    assert list(loaded.getpixel((0, 0))) == expected["pixel"]


def test_sync_client_uploads_image(image_service_url: str, image_input) -> None:
    image, expected = image_input
    with bentoml.SyncHTTPClient(image_service_url, token="") as client:
        assert client.inspect_image(image=image) == expected
        # The same image can be sent again, including through the root-file input.
        assert client.inspect_root(image) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("client_cls", [bentoml.AsyncHTTPClient, AsyncClient])
async def test_async_client_uploads_image(
    image_service_url: str, image_input, client_cls
) -> None:
    image, expected = image_input
    async with client_cls(image_service_url, token="") as client:
        assert await client.inspect_image(image=image) == expected
        assert await client.inspect_image(image=image) == expected


def test_image_buffer_is_owned_by_file_manager() -> None:
    manager = ClientFileManager()
    with Image.new("RGB", (2, 3), (12, 34, 56)) as image:
        try:
            file = manager.get_file(image)
            assert not isinstance(file, str)
            filename, stream, content_type = file
            assert filename == "upload-image.png"
            assert content_type == "image/png"
            with Image.open(stream) as received:
                assert received.getpixel((0, 0)) == (12, 34, 56)
        finally:
            manager.close()
        assert stream.closed
        assert image.getpixel((0, 0)) == (12, 34, 56)
