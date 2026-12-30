from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from starlette.datastructures import UploadFile

from _bentoml_sdk.validators import FileSchema
from _bentoml_sdk.validators import TensorSchema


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


def test_ndarray_respects_dtype_and_shape():
    schema = TensorSchema("numpy-array", dtype="int64", shape=(1, 4))
    ids = np.arange(4, dtype=np.int32)

    result = schema.validate(ids)

    assert result.dtype == np.int64
    np.testing.assert_array_equal(result, [[0, 1, 2, 3]])
    assert schema.validate(result) is result
    with pytest.raises(ValueError):
        schema.validate(ids[:3])


def test_ndarray_to_torch_respects_dtype_and_shape():
    torch = pytest.importorskip("torch")
    schema = TensorSchema("torch-tensor", dtype="float32", shape=(1, 4))
    values = np.arange(4, dtype=np.float32)

    result = schema.validate(values)

    assert result.shape == (1, 4)
    assert result.data_ptr() == values.ctypes.data
    assert schema.validate(values.astype(np.int32)).dtype == torch.float32
    with pytest.raises(ValueError):
        schema.validate(values[:3])
