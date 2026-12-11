from __future__ import annotations

import collections.abc
import typing as t
from pathlib import Path

import pytest

from _bentoml_sdk.io_models import IODescriptor
from _bentoml_sdk.typing_utils import is_list_type


class _CustomList(list):
    pass


@pytest.mark.parametrize(
    "typ",
    [
        list,
        list[int],
        t.List[int],  # noqa: UP006
        _CustomList,
        t.Sequence[Path],
        t.MutableSequence[Path],
        collections.abc.Sequence,
        collections.abc.Sequence[Path],
        collections.abc.MutableSequence,
        collections.abc.MutableSequence[Path],
    ],
)
def test_is_list_type_true(typ: t.Any) -> None:
    assert is_list_type(typ) is True


@pytest.mark.parametrize(
    "typ",
    [
        int,
        str,
        dict[str, int],
        tuple[int, ...],
        t.Any,
        t.Union[int, str],  # noqa: UP007
        t.Literal["a", "b"],
        None,
    ],
)
def test_is_list_type_false(typ: t.Any) -> None:
    assert is_list_type(typ) is False


def test_io_descriptor_sequence_of_paths_is_multipart() -> None:
    class SeqInput(IODescriptor):
        files: t.Sequence[Path]
        mutable_files: collections.abc.MutableSequence[Path]

    assert SeqInput.multipart_fields == ["files", "mutable_files"]
