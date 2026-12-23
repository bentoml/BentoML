from __future__ import annotations

import pathlib
import types
import typing as t

import numpy as np
import pytest
from starlette.testclient import TestClient

import bentoml
from _bentoml_sdk._pydantic import SUPPORTED_CONTAINER_TYPES
from _bentoml_sdk._pydantic import patch_annotation
from _bentoml_sdk.validators import ContentType
from _bentoml_sdk.validators import FileSchema
from _bentoml_sdk.validators import TensorSchema

requires_pep604 = pytest.mark.skipif(
    not hasattr(types, "UnionType"),
    reason="PEP 604 union syntax requires Python 3.10+",
)


def _union_members_with_metadata(
    annotation: t.Any,
) -> list[tuple[t.Any, tuple[t.Any, ...]]]:
    args = t.get_args(annotation)
    members: list[tuple[t.Any, tuple[t.Any, ...]]] = []
    for arg in args:
        if t.get_origin(arg) is t.Annotated:
            base, *meta = t.get_args(arg)
            members.append((base, tuple(meta)))
        else:
            members.append((arg, ()))
    return members


def test_supported_container_types_guards() -> None:
    assert None not in SUPPORTED_CONTAINER_TYPES
    if hasattr(types, "UnionType"):
        assert types.UnionType in SUPPORTED_CONTAINER_TYPES


@requires_pep604
def test_patch_annotation_pep604_path_unions() -> None:
    for union_ann in (pathlib.Path | None, None | pathlib.Path):
        patched, extras = patch_annotation(union_ann, {})
        assert extras == []
        members = _union_members_with_metadata(patched)
        assert (pathlib.Path, (FileSchema(),)) in members
        assert (type(None), ()) in members

    assert patch_annotation(pathlib.Path | None, {}) == patch_annotation(
        t.Optional[pathlib.Path], {}
    )

    patched_ct, extras = patch_annotation(
        t.Annotated[pathlib.Path, ContentType("text/plain")] | None, {}
    )
    assert extras == []
    assert (
        pathlib.Path,
        (FileSchema(content_type="text/plain"),),
    ) in _union_members_with_metadata(patched_ct)

    patched_multi, extras = patch_annotation(pathlib.Path | str, {})
    assert extras == []
    members = _union_members_with_metadata(patched_multi)
    assert (pathlib.Path, (FileSchema(),)) in members
    assert (str, ()) in members


@requires_pep604
def test_patch_annotation_pep604_ndarray_and_nested_containers() -> None:
    for union_ann in (np.ndarray | None, None | np.ndarray):
        patched, extras = patch_annotation(union_ann, {})
        assert extras == []
        members = _union_members_with_metadata(patched)
        assert (np.ndarray, (TensorSchema("numpy-array", None, None),)) in members
        assert (type(None), ()) in members

    assert patch_annotation(np.ndarray | None, {}) == patch_annotation(
        t.Optional[np.ndarray], {}
    )

    patched_list, _ = patch_annotation(list[pathlib.Path | None], {})
    assert t.get_origin(patched_list) is list
    inner_union = t.get_args(patched_list)[0]
    assert (pathlib.Path, (FileSchema(),)) in _union_members_with_metadata(inner_union)

    patched_dict, _ = patch_annotation(dict[str, pathlib.Path | None], {})
    assert t.get_origin(patched_dict) is dict
    val_union = t.get_args(patched_dict)[1]
    assert (pathlib.Path, (FileSchema(),)) in _union_members_with_metadata(val_union)


@requires_pep604
def test_patch_annotation_pep604_primitive_union() -> None:
    patched, extras = patch_annotation(int | str, {})
    assert extras == []
    assert _union_members_with_metadata(patched) == [(int, ()), (str, ())]


@requires_pep604
def test_api_pep604_optional_path_upload_and_schema() -> None:
    @bentoml.service(metrics={"enabled": False})
    class OptionalFileService:
        @bentoml.api
        def read_file(self, file: pathlib.Path | None = None) -> str:
            return file.read_text(encoding="utf-8") if file is not None else "none"

        @bentoml.api
        def maybe_file(self) -> pathlib.Path | None:
            return None

    read_input_spec = OptionalFileService.apis["read_file"].input_spec
    assert read_input_spec.multipart_fields == ["file"]
    input_schema = read_input_spec.model_json_schema()
    assert input_schema["properties"]["file"]["anyOf"] == [
        {"format": "binary", "type": "file"},
        {"type": "null"},
    ]

    output_schema = OptionalFileService.apis[
        "maybe_file"
    ].output_spec.model_json_schema()
    assert output_schema["anyOf"] == [
        {"format": "binary", "type": "file"},
        {"type": "null"},
    ]

    with TestClient(OptionalFileService.to_asgi()) as client:
        resp_file = client.post(
            "/read_file",
            files={"file": ("sample.txt", b"hello bentoml", "text/plain")},
        )
        assert resp_file.status_code == 200
        assert resp_file.text == "hello bentoml"

        resp_none = client.post("/read_file", json={})
        assert resp_none.status_code == 200
        assert resp_none.text == "none"


@requires_pep604
def test_api_pep604_optional_ndarray() -> None:
    @bentoml.service(metrics={"enabled": False})
    class OptionalArrayService:
        @bentoml.api
        def sum_array(self, arr: np.ndarray | None = None) -> int:
            return int(arr.sum()) if arr is not None else -1

        @bentoml.api
        def sum_array_rev(self, arr: None | np.ndarray = None) -> int:
            return int(arr.sum()) if arr is not None else -1

    with TestClient(OptionalArrayService.to_asgi()) as client:
        resp_arr = client.post("/sum_array", json={"arr": [1, 2, 3]})
        assert resp_arr.status_code == 200
        assert resp_arr.json() == 6

        resp_none = client.post("/sum_array", json={"arr": None})
        assert resp_none.status_code == 200
        assert resp_none.json() == -1

        resp_rev = client.post("/sum_array_rev", json={"arr": [4, 5]})
        assert resp_rev.status_code == 200
        assert resp_rev.json() == 9
