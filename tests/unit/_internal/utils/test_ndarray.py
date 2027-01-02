from __future__ import annotations

import json

import numpy as np
import pytest

from bentoml._internal.utils.ndarray import ndarray_to_list


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_no_extra_digits(dtype: str):
    arr = np.array([[25.12, 0.1], [-3.3, 1e-4]], dtype=dtype)
    assert json.dumps(ndarray_to_list(arr)) == "[[25.12, 0.1], [-3.3, 0.0001]]"


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_lossless(dtype: str):
    size = np.dtype(dtype).itemsize
    bits = np.random.default_rng(0).integers(0, 2 ** (8 * size), 50_000)
    arr = bits.astype(f"uint{8 * size}").view(dtype)
    result = np.array(ndarray_to_list(arr), dtype=dtype)
    np.testing.assert_array_equal(result, arr)  # NaNs are equal here


@pytest.mark.parametrize(
    "arr",
    [
        np.array([1.1, 2.2]),
        np.array([[1, 2], [3, 4]]),
        np.array([True, False]),
        np.array(["a", "b"]),
        np.zeros((0, 3)),
    ],
)
def test_other_dtypes_unchanged(arr: np.ndarray):
    assert ndarray_to_list(arr) == arr.tolist()


def test_shapes():
    assert ndarray_to_list(np.array(0.1, dtype="float32")) == 0.1
    assert ndarray_to_list(np.zeros((2, 0), dtype="float32")) == [[], []]


def test_service_output():
    from starlette.testclient import TestClient

    import bentoml

    @bentoml.service(metrics={"enabled": False})
    class Rounding:
        @bentoml.api
        def predict(self) -> np.ndarray:
            return np.round(np.array([25.1234], dtype="float32"), 2)

    with TestClient(Rounding.to_asgi()) as client:
        assert client.post("/predict").text == "[25.12]"


@pytest.mark.asyncio
async def test_legacy_descriptors():
    from bentoml.io import JSON
    from bentoml.io import NumpyNdarray

    arr = np.array([25.12], dtype="float32")
    assert (await NumpyNdarray().to_http_response(arr)).body == b"[25.12]"
    response = await JSON().to_http_response({"arr": arr, "item": arr[0]})
    assert json.loads(response.body) == {"arr": [25.12], "item": 25.12}
