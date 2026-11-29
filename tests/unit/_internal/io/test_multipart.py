from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pytest
from starlette.requests import Request

from bentoml._internal.utils.lazy_loader import LazyLoader
from bentoml.exceptions import InvalidArgument
from bentoml.grpc.utils import import_generated_stubs
from bentoml.io import JSON
from bentoml.io import Image
from bentoml.io import Multipart
from bentoml.io import Text

example = Multipart(arg1=JSON(), arg2=Image(mime_type="image/bmp", pilmode="RGB"))
example2 = Multipart(arg1=Image(), arg2=Text(content_type="text/event-stream"))

if TYPE_CHECKING:
    import PIL.Image as PILImage
    from google.protobuf import struct_pb2
    from google.protobuf import wrappers_pb2

    from bentoml.grpc.v1 import service_pb2 as pb
else:
    pb, _ = import_generated_stubs()
    np = LazyLoader("np", globals(), "numpy")
    PILImage = LazyLoader("PILImage", globals(), "PIL.Image")
    wrappers_pb2 = LazyLoader("wrappers_pb2", globals(), "google.protobuf.wrappers_pb2")
    struct_pb2 = LazyLoader("struct_pb2", globals(), "google.protobuf.struct_pb2")


def test_invalid_multipart():
    with pytest.raises(
        InvalidArgument,
        match="Multipart IO can not contain nested Multipart IO descriptor",
    ):
        _ = Multipart(arg1=Multipart(arg1=JSON()))


def test_multipart_openapi_schema():
    schema = example.openapi_schema()
    assert schema.type == "object"

    assert schema.properties
    assert all(arg in schema.properties for arg in ["arg1", "arg2"])


def test_multipart_openapi_request_responses():
    request_body = example.openapi_request_body()
    assert request_body["required"]

    responses = example.openapi_responses()

    assert responses["content"]


@pytest.mark.asyncio
async def test_exception_from_to_proto():
    with pytest.raises(InvalidArgument):
        await example.from_proto(b"")  # type: ignore (test exception)
    with pytest.raises(InvalidArgument) as e:
        await example.from_proto(
            pb.Multipart(
                fields={"asdf": pb.Part(text=wrappers_pb2.StringValue(value="asdf"))}
            )
        )
    assert f"'{example!r}' accepts the following keys: " in str(e.value)
    with pytest.raises(InvalidArgument) as e:
        await example.to_proto(
            {"asdf": pb.Part(text=wrappers_pb2.StringValue(value="asdf"))}
        )
    assert f"'{example!r}' accepts the following keys: " in str(e.value)


@pytest.mark.asyncio
async def test_multipart_from_to_proto(img_file: str):
    with open(img_file, "rb") as f:
        img = f.read()
    obj = await example.from_proto(
        pb.Multipart(
            fields={
                "arg1": pb.Part(
                    json=struct_pb2.Value(
                        struct_value=struct_pb2.Struct(
                            fields={"asd": struct_pb2.Value(string_value="asd")}
                        )
                    )
                ),
                "arg2": pb.Part(file=pb.File(kind="image/bmp", content=img)),
            }
        )
    )
    assert obj["arg1"] == {"asd": "asd"}
    assert_file = PILImage.open(img_file)
    np.testing.assert_array_almost_equal(np.array(obj["arg2"]), np.array(assert_file))

    message = await example.to_proto(
        {"arg1": {"asd": "asd"}, "arg2": PILImage.open(io.BytesIO(img))}
    )
    assert isinstance(message, pb.Multipart)
    assert message.fields["arg1"].json.struct_value.fields["asd"].string_value == "asd"


def _multipart_request(fields: list[tuple[str, str]]) -> Request:
    boundary = "bentoml-test-boundary"
    body = (
        b"".join(
            b"--"
            + boundary.encode()
            + b"\r\n"
            + b'Content-Disposition: form-data; name="'
            + name.encode()
            + b'"\r\n\r\n'
            + value.encode()
            + b"\r\n"
            for name, value in fields
        )
        + b"--"
        + boundary.encode()
        + b"--\r\n"
    )

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/predict",
            "headers": [
                (
                    b"content-type",
                    b"multipart/form-data; boundary=" + boundary.encode(),
                )
            ],
            "query_string": b"",
            "client": ("127.0.0.1", 1234),
            "server": ("127.0.0.1", 80),
            "scheme": "http",
        },
        receive,
    )


@pytest.mark.asyncio
async def test_multipart_from_http_request_rejects_missing_field():
    descriptor = Multipart(arg1=Text(), arg2=Text())
    # A client typo sends `extra` instead of the required `arg1`. The values
    # must not be paired with descriptors by position when a field is absent.
    request = _multipart_request([("arg2", "two"), ("extra", "three")])
    with pytest.raises(InvalidArgument, match="missing"):
        await descriptor.from_http_request(request)


@pytest.mark.asyncio
async def test_multipart_to_http_response(img_file: str):
    try:
        res = await example2.to_http_response(
            {"arg1": PILImage.open(img_file), "arg2": "test prompt"}
        )
        assert res
    except Exception as e:
        pytest.fail(f"Unexpected exception: {e}")
