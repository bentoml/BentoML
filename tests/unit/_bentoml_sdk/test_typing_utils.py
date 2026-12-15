from __future__ import annotations

import collections.abc
import io
import typing as t

import pytest
from typing_extensions import Literal as ExtLiteral

from _bentoml_sdk.typing_utils import get_args
from _bentoml_sdk.typing_utils import get_origin
from _bentoml_sdk.typing_utils import is_file_like
from _bentoml_sdk.typing_utils import is_image_type
from _bentoml_sdk.typing_utils import is_iterator_type
from _bentoml_sdk.typing_utils import is_list_type
from _bentoml_sdk.typing_utils import is_literal_type
from _bentoml_sdk.typing_utils import is_tuple_type
from _bentoml_sdk.typing_utils import is_union_type


class _CustomList(list):
    pass


class _ReadOnlyObj:
    def read(self) -> bytes:
        return b""


def test_get_origin_and_args():
    assert get_origin(int) is int
    assert get_origin(list[int]) is list
    assert get_origin(t.List[str]) is list
    assert get_origin(t.Optional[int]) is t.Union

    assert get_args(int) == ()
    assert get_args(list[int]) == (int,)
    assert get_args(dict[str, float]) == (str, float)


def test_is_literal_type():
    assert is_literal_type(t.Literal["a", "b"])
    assert is_literal_type(ExtLiteral[1, 2])
    assert not is_literal_type(str)
    assert not is_literal_type(list[str])


def test_is_list_type():
    assert is_list_type(list)
    assert is_list_type(list[int])
    assert is_list_type(t.List[str])
    assert is_list_type(_CustomList)
    assert not is_list_type(tuple)
    assert not is_list_type(dict)
    assert not is_list_type(int)


def test_is_tuple_type():
    assert is_tuple_type(tuple)
    assert is_tuple_type(tuple[int, str])
    assert is_tuple_type(t.Tuple[int, ...])
    assert not is_tuple_type(list)
    assert not is_tuple_type(int)


def test_is_union_type():
    assert is_union_type(t.Union[int, str])
    assert is_union_type(t.Optional[int])
    assert is_union_type(int | str)
    assert not is_union_type(int)
    assert not is_union_type(list[int])


@pytest.mark.parametrize(
    "typ",
    [
        t.Iterator[int],
        t.Generator[int, None, None],
        collections.abc.Iterator[int],
        collections.abc.Generator[int, None, None],
        t.AsyncIterator[int],
        t.AsyncGenerator[int, None],
        collections.abc.AsyncIterator[int],
        collections.abc.AsyncGenerator[int, None],
    ],
)
def test_is_iterator_type_true(typ: t.Any):
    assert is_iterator_type(typ)


@pytest.mark.parametrize("typ", [int, list[int], dict[str, int], str])
def test_is_iterator_type_false(typ: t.Any):
    assert not is_iterator_type(typ)


def test_is_file_like():
    assert is_file_like(io.BytesIO(b"data"))
    assert is_file_like(io.StringIO("data"))
    assert not is_file_like(_ReadOnlyObj())
    assert not is_file_like("not a file")
    assert not is_file_like(123)


def test_is_image_type():
    PIL_Image = pytest.importorskip("PIL.Image")
    assert is_image_type(PIL_Image.Image)
    assert not is_image_type(int)
    assert not is_image_type(bytes)
