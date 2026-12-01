from __future__ import annotations

import pytest

import bentoml


@pytest.mark.parametrize("requires_grad", [False, True])
def test_onnx_runner_accepts_torch_tensor(monkeypatch, requires_grad):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["x"], ["y"])],
        "identity",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2])],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_operatorsetid("", 17)], ir_version=9
    )
    saved_model = bentoml.onnx.save_model("onnx_identity", model)
    runner = saved_model.to_runner()
    runner.init_local(quiet=True)
    try:
        value = torch.tensor([1.0, 2.0], requires_grad=requires_grad)
        assert runner.run.run(value).tolist() == [1.0, 2.0]
        assert value.requires_grad == requires_grad
    finally:
        runner.destroy()
