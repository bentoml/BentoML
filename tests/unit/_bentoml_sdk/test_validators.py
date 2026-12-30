from __future__ import annotations

import io
from contextvars import Context
from pathlib import Path
from typing import Annotated
from unittest.mock import patch

import numpy as np
from pydantic import TypeAdapter
from starlette.datastructures import UploadFile

from _bentoml_sdk.validators import FileSchema
from _bentoml_sdk.validators import TensorSchema
from _bentoml_sdk.validators import arrow_serialization


def test_file_schema_decode_with_path_separator_in_filename(tmp_path: Path):
    file_content = b"test content"
    upload_file = UploadFile(
        file=io.BytesIO(file_content),
        filename="subdir/nested/document.pdf",
    )

    with patch(
        "bentoml._internal.context.request_temp_dir", return_value=str(tmp_path)
    ):
        result = FileSchema().decode(upload_file)

    assert isinstance(result, Path)
    assert result.exists()
    assert result.read_bytes() == file_content
    assert result.suffix == ".pdf"


def test_arrow_serialization_is_context_local() -> None:
    adapter = TypeAdapter(Annotated[np.ndarray, TensorSchema("numpy-array")])
    tensor = np.array([[1, 2], [3, 4]])
    with arrow_serialization():
        assert adapter.dump_python(tensor).shape == (4,)
        assert (
            Context().run(adapter.dump_python, tensor, mode="json") == tensor.tolist()
        )


def test_nested_arrow_serialization_restores_outer_mode() -> None:
    adapter = TypeAdapter(Annotated[np.ndarray, TensorSchema("numpy-array")])
    tensor = np.array([[1, 2], [3, 4]])
    with arrow_serialization():
        with arrow_serialization():
            assert adapter.dump_python(tensor).shape == (4,)
        assert adapter.dump_python(tensor).shape == (4,)
    assert adapter.dump_python(tensor).shape == (2, 2)
