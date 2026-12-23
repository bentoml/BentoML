from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize("version", ["v1", "v1alpha1"])
def test_import_stubs(version):
    pb = importlib.import_module(f"bentoml.grpc.{version}.service_pb2")
    importlib.import_module(f"bentoml.grpc.{version}.service_pb2_grpc")

    # field 1, length-delimited, per the protobuf wire format
    assert pb.Request(api_name="predict").SerializeToString() == b"\n\x07predict"
