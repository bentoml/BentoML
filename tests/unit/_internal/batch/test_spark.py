from __future__ import annotations

import typing as t

import numpy as np
import pydantic
import pytest

import bentoml
from bentoml.exceptions import BentoMLException
from bentoml.validators import DType
from bentoml.validators import Shape

pytest.importorskip("pyspark")
pa = pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")

from bentoml._internal.batch.spark import _batch_to_inputs  # noqa: E402
from bentoml._internal.batch.spark import _infer_output_schema  # noqa: E402
from bentoml._internal.batch.spark import _output_to_batch  # noqa: E402


class Row(pydantic.BaseModel):
    name: str
    n: int


@bentoml.service
class Service:
    @bentoml.api
    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    @bentoml.api
    def matrix(self, x: np.ndarray) -> np.ndarray:
        return x

    @bentoml.api
    def root(
        self, x: np.ndarray, /
    ) -> t.Annotated[np.ndarray, DType("float32"), Shape((-1,))]:
        return x

    @bentoml.api
    def columns(
        self, a: t.List[float], v: np.ndarray, scale: float = 1.0
    ) -> t.List[float]:
        return a

    @bentoml.api
    def root_list(self, a: t.List[int], /) -> t.List[Row]:
        return []


@pytest.fixture(name="batch")
def fixture_batch():
    return pa.RecordBatch.from_pydict({"a": [1.0, 2.0], "b": [3.0, 4.0]})


def test_whole_batch_inputs(batch):
    args, kwargs = _batch_to_inputs(Service.apis["frame"], batch)
    assert args == ()
    pd.testing.assert_frame_equal(kwargs["df"], batch.to_pandas())

    _, kwargs = _batch_to_inputs(Service.apis["matrix"], batch)
    np.testing.assert_array_equal(kwargs["x"], [[1, 3], [2, 4]])

    args, kwargs = _batch_to_inputs(Service.apis["root"], batch)
    np.testing.assert_array_equal(args[0], [[1, 3], [2, 4]])
    assert kwargs == {}

    batch = pa.RecordBatch.from_pydict({"anything": [1, 2]})
    assert _batch_to_inputs(Service.apis["root_list"], batch) == (([1, 2],), {})


def test_columns_are_matched_by_name():
    batch = pa.RecordBatch.from_pydict(
        {"extra": [0, 0], "v": [[1, 2], [3, 4]], "a": [1.0, 2.0]}
    )
    args, kwargs = _batch_to_inputs(Service.apis["columns"], batch)
    assert args == ()
    assert kwargs.keys() == {"a", "v"}  # `scale` is optional
    assert kwargs["a"] == [1.0, 2.0]
    np.testing.assert_array_equal(kwargs["v"], [[1, 2], [3, 4]])


def test_missing_column(batch):
    with pytest.raises(BentoMLException, match=r"\['v'\].*\['a', 'b'\]"):
        _batch_to_inputs(Service.apis["columns"], batch)


ONE = pa.schema([("out", pa.float64())])
TWO = pa.schema([("name", pa.string()), ("n", pa.int64())])


@pytest.mark.parametrize(
    "output, schema, expected",
    [
        ([1, 2], ONE, [{"out": 1.0}, {"out": 2.0}]),
        ([], ONE, []),
        (np.array([1, 2], dtype="float32"), ONE, [{"out": 1.0}, {"out": 2.0}]),
        (np.array([[1.0], [2.0]]), ONE, [{"out": 1.0}, {"out": 2.0}]),
        (
            np.array([[1, 2], [3, 4]]),
            pa.schema([("v", pa.list_(pa.int64()))]),
            [{"v": [1, 2]}, {"v": [3, 4]}],
        ),
        (pd.Series([1.0, 2.0]), ONE, [{"out": 1.0}, {"out": 2.0}]),
        (
            pd.DataFrame({"n": [1], "drop": [0], "name": ["x"]}),
            TWO,
            [{"name": "x", "n": 1}],
        ),
        ({"n": [1], "name": ["x"]}, TWO, [{"name": "x", "n": 1}]),
        ([Row(name="x", n=1)], TWO, [{"name": "x", "n": 1}]),
    ],
)
def test_output_to_batch(output, schema, expected):
    result = _output_to_batch(output, schema)
    assert result.schema == schema
    assert result.to_pylist() == expected


@pytest.mark.parametrize(
    "output, match",
    [
        (np.ones((2, 3)), r"has 3 column\(s\), but the output schema has 1"),
        (pd.DataFrame({"a": [1]}), r"Columns \['out'\]"),
        (1.0, "must return a batch"),
    ],
)
def test_invalid_output(output, match):
    with pytest.raises(BentoMLException, match=match):
        _output_to_batch(output, ONE)


def test_infer_output_schema():
    def infer(name):
        return _infer_output_schema(Service.apis[name]).simpleString()

    assert infer("root") == "struct<out:float>"
    assert infer("columns") == "struct<out:double>"
    for name in ("matrix", "frame", "root_list"):
        with pytest.raises(BentoMLException, match="output_schema"):
            infer(name)


def test_distribute_bento_once(tmp_path, monkeypatch: pytest.MonkeyPatch):
    from unittest.mock import MagicMock

    from bentoml._internal.batch import spark as module
    from bentoml._internal.tag import Tag

    monkeypatch.setattr(
        module.SparkFiles, "get", lambda name: str(tmp_path.joinpath(name))
    )
    session, bento = MagicMock(), MagicMock(tag=Tag("svc", "v1"))

    def export(directory: str) -> str:
        tmp_path.joinpath("svc-v1.bento").touch()
        return f"{directory}/svc-v1.bento"

    bento.export.side_effect = export
    assert module._distribute_bento(session, bento) == "svc-v1.bento"
    assert module._distribute_bento(session, bento) == "svc-v1.bento"
    session.sparkContext.addFile.assert_called_once()
