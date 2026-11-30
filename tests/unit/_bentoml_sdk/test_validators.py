from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from starlette.datastructures import UploadFile

from _bentoml_sdk.validators import FileSchema


def test_image_upload_mime_format_alias_cold_start():
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """
import io

from PIL import Image
from starlette.datastructures import Headers, UploadFile

from _bentoml_sdk.validators import PILImageEncoder

upload = UploadFile(
    io.BytesIO(b"P6\\n1 1\\n255\\n" + bytes([255, 0, 0])),
    headers=Headers({"content-type": "image/x-portable-anymap"}),
)
with PILImageEncoder().decode(upload) as image:
    assert image.format == "PPM"
    assert image.size == (1, 1)
    assert image.getpixel((0, 0)) == (255, 0, 0)
""",
        ],
        check=True,
    )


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
