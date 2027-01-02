from __future__ import annotations

import typing as t

import numpy as np
import pytest
from pydantic import ValidationError

import bentoml
from _bentoml_impl.serde import PickleSerde
from bentoml.validators import DType
from bentoml.validators import Shape
from bentoml.validators import TensorSchema


@bentoml.service
class TensorService:
    @bentoml.api
    def strict(
        self, x: t.Annotated[np.ndarray, Shape((1, 2)), DType("float32")]
    ) -> int:
        return x.size

    @bentoml.api
    def raw(self, x: np.ndarray) -> int:
        return x.size


def from_inputs(arr):
    return TensorService.apis["strict"].input_spec.from_inputs(x=arr).x


def from_pickle(arr):
    # Encode through the unconstrained sender and validate at the receiver.
    serde = PickleSerde()
    payload = serde.serialize_model(
        TensorService.apis["raw"].input_spec.from_inputs(x=arr)
    )
    return serde.deserialize_model(payload, TensorService.apis["strict"].input_spec).x


@pytest.mark.parametrize("build", [from_inputs, from_pickle])
def test_native_numpy_input_enforces_shape_and_dtype(build):
    src = np.asarray([1, 2], dtype=np.int64)
    out = build(src)
    assert out.shape == (1, 2)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, [[1, 2]])
    assert src.shape == (2,)
    assert src.dtype == np.int64


@pytest.mark.parametrize("build", [from_inputs, from_pickle])
def test_incompatible_numpy_shape_is_rejected(build):
    with pytest.raises(ValidationError):
        build(np.arange(3))


@pytest.mark.parametrize(
    "schema, arr",
    [
        (TensorSchema("numpy-array"), np.arange(3)),
        (TensorSchema("numpy-array", "float32", (1, 2)), np.ones((1, 2), np.float32)),
        (TensorSchema("numpy-array", "double"), np.ones(3, np.float64)),
        (TensorSchema("numpy-array", "float"), np.ones(3, np.float64)),
    ],
)
def test_matching_numpy_array_preserves_identity(schema, arr):
    assert schema.validate(arr) is arr


def test_numpy_wildcard_reshape_preserves_view():
    src = np.arange(4)
    out = TensorSchema("numpy-array", shape=(-1, 2)).validate(src)
    assert out.shape == (2, 2)
    assert np.shares_memory(out, src)


def test_numpy_dtype_only_is_enforced():
    out = TensorSchema("numpy-array", dtype="float32").validate(np.arange(3))
    assert out.dtype == np.float32
    assert out.shape == (3,)


def test_numpy_shape_only_is_enforced():
    out = TensorSchema("numpy-array", shape=(1, 2)).validate(np.arange(2))
    assert out.shape == (1, 2)
    assert out.dtype == np.arange(2).dtype


def test_list_behavior_unchanged():
    out = from_inputs([1, 2])
    assert out.shape == (1, 2)
    assert out.dtype == np.float32


def test_numpy_invalid_wildcard_shape_is_rejected():
    schema = TensorSchema("numpy-array", shape=(-1, -1))
    with pytest.raises(ValueError):
        schema.validate(np.ones((2, 2)))
