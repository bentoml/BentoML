from __future__ import annotations

import asyncio
import contextlib
import copy
import random
import socket
import threading
import time
import typing as t
from pathlib import Path

import pytest
import uvicorn
from PIL import Image
from PIL import ImageSequence

import bentoml
from _bentoml_impl.client.base import ClientFileManager
from _bentoml_impl.client.proxy2 import AsyncClient
from _bentoml_impl.tasks import Sqlite3Store
from bentoml._internal.configuration.containers import BentoMLContainer
from bentoml.exceptions import BentoMLException

slow_started = threading.Event()
slow_release = threading.Event()
waiting_started = threading.Event()
waiting_release = threading.Event()
task_received = threading.Event()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")


def describe_image(image: Image.Image) -> dict[str, t.Any]:
    if image.format in ("GIF", "WEBP"):
        pixels = []
        durations = []
        for frame in ImageSequence.Iterator(image):
            pixels.append(list(frame.convert("RGB").getpixel((0, 0))))
            durations.append(frame.info.get("duration"))
        return {
            "pixels": pixels,
            "durations": durations,
            "loop": image.info.get("loop"),
        }
    return {
        "size": list(image.size),
        "mode": image.mode,
        "pixel": list(image.getpixel((0, 0))),
    }


@bentoml.service(metrics={"enabled": False})
class ImageService:
    @bentoml.api
    def inspect_image(self, image: Image.Image) -> dict[str, t.Any]:
        return describe_image(image)

    @bentoml.api
    def inspect_root(self, image: Image.Image, /) -> dict[str, t.Any]:
        return describe_image(image)

    @bentoml.api
    def inspect_slow(self, image: Image.Image) -> int:
        return image.width

    @bentoml.api
    def inspect_waiting(self, image: Image.Image) -> int:
        return image.width

    @bentoml.api
    def inspect_error(self, image: Image.Image) -> int:
        raise RuntimeError("expected service failure")

    @bentoml.task
    def inspect_task(self, image: Image.Image) -> int:
        image.load()
        task_received.set()
        return image.width


@pytest.fixture(scope="module")
def image_service_url() -> t.Iterator[str]:
    config = copy.deepcopy(BentoMLContainer.config.get())
    # Serving normally initializes the task database before starting the ASGI app.
    Sqlite3Store.init_db(BentoMLContainer.result_store_file.get())
    app = ImageService.to_asgi()

    async def gated_app(scope, receive, send):
        path = scope.get("path")
        if path in ("/inspect_slow", "/inspect_waiting"):
            started, release = (
                (slow_started, slow_release)
                if path == "/inspect_slow"
                else (waiting_started, waiting_release)
            )
            started.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
        await app(scope, receive, send)

    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(
                gated_app,
                loop="asyncio",
                log_level="error",
                timeout_graceful_shutdown=1,
            )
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
            slow_release.set()
            waiting_release.set()
            server.should_exit = True
            thread.join(timeout=10)
            BentoMLContainer.config.set(config)
            assert not thread.is_alive()


@pytest.fixture(params=["new", "converted", "loaded", "jpeg", "gif", "webp", "path"])
def image_input(
    request: pytest.FixtureRequest, tmp_path: Path
) -> t.Iterator[tuple[Image.Image | Path, dict[str, t.Any]]]:
    expected = {"size": [2, 3], "mode": "RGB", "pixel": [12, 34, 56]}
    with Image.new("RGB", (2, 3), (12, 34, 56)) as original:
        if request.param == "new":
            yield original, expected
        elif request.param in ("gif", "webp"):
            if request.param == "webp":
                Image.init()
                if "WEBP" not in Image.SAVE_ALL:
                    pytest.skip("Pillow has no animated WebP support")
            path = tmp_path / f"animated.{request.param}"
            with Image.new("RGB", (2, 3), "blue") as last:
                original.save(
                    path,
                    save_all=True,
                    append_images=[last],
                    duration=[70, 130],
                    loop=2,
                    lossless=True,
                )
            with Image.open(path) as animation:
                selected = 0 if request.param == "webp" else 1
                animation.seek(selected)
                animation.load()
                yield (
                    animation,
                    {
                        "pixels": [[12, 34, 56], [0, 0, 255]],
                        "durations": [70, 130],
                        "loop": 2,
                    },
                )
                assert animation.tell() == selected
                assert animation.info["duration"] == [70, 130][selected]
                if request.param == "webp":
                    assert animation.info["timestamp"] == 0
                pixel = (0, 0, 255) if selected else (12, 34, 56)
                assert animation.convert("RGB").getpixel((0, 0)) == pixel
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


@pytest.mark.parametrize("open_file", [True, False])
def test_upload_loaded_gif_after_source_closed(
    image_service_url: str, tmp_path: Path, open_file: bool
) -> None:
    path = tmp_path / "still.gif"
    with Image.new("RGB", (2, 3), "red") as original:
        original.save(path)
    if open_file:
        with path.open("rb") as source:
            image = Image.open(source)
            image.load()
    else:
        with Image.open(path) as image:
            image.load()
    with (
        contextlib.closing(image),
        bentoml.SyncHTTPClient(image_service_url, token="") as client,
    ):
        for _ in range(2):
            assert client.inspect_image(image=image)["pixels"] == [[255, 0, 0]]


def test_sync_client_submits_image(image_service_url: str) -> None:
    with Image.new("RGB", (2, 3)) as image:
        with bentoml.SyncHTTPClient(image_service_url, token="") as client:
            task = client.inspect_task.submit(image=image)
            deadline = time.monotonic() + 10
            while task.get_status().value in ("pending", "in_progress"):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert task.get() == 2


@pytest.mark.asyncio
async def test_async_client_submits_image(image_service_url: str) -> None:
    with Image.new("RGB", (2, 3)) as image:
        async with bentoml.AsyncHTTPClient(image_service_url, token="") as client:
            task = await client.inspect_task.submit(image=image)
            deadline = time.monotonic() + 10
            while (await task.get_status()).value in ("pending", "in_progress"):
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            assert await task.get() == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("client_cls", [bentoml.AsyncHTTPClient, AsyncClient])
@pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
async def test_concurrent_image_uploads_own_their_buffers(
    image_service_url: str, client_cls, outcome: str
) -> None:
    slow_started.clear()
    slow_release.clear()
    waiting_started.clear()
    waiting_release.clear()
    # Keep the first multipart upload in flight while another request finishes.
    pixels = random.Random(0).randbytes(2048 * 2048 * 3)
    with Image.frombytes("RGB", (2048, 2048), pixels) as large:
        with Image.new("RGB", (2, 3)) as small:
            async with client_cls(image_service_url, token="") as client:
                slow = asyncio.create_task(client.inspect_slow(image=large))
                waiting = None
                try:
                    assert await asyncio.to_thread(slow_started.wait, 10)
                    assert not slow.done()
                    if outcome == "success":
                        assert (await client.inspect_image(image=small))["size"] == [
                            2,
                            3,
                        ]
                    elif outcome == "error":
                        with pytest.raises(BentoMLException) as exc:
                            await client.inspect_error(image=small)
                        assert exc.value.error_code == 500
                    else:
                        waiting = asyncio.create_task(
                            client.inspect_waiting(image=small)
                        )
                        assert await asyncio.to_thread(waiting_started.wait, 10)
                        waiting.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await waiting
                    waiting_release.set()
                    slow_release.set()
                    assert await asyncio.wait_for(slow, 10) == 2048
                finally:
                    slow_release.set()
                    waiting_release.set()
                    for task in (slow, waiting):
                        if task is not None:
                            if not task.done():
                                task.cancel()
                            with contextlib.suppress(Exception, asyncio.CancelledError):
                                await task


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
