from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import bentoml
from bentoml._internal.frameworks.common.pytorch import PytorchModelRunnable
from bentoml._internal.frameworks.common.pytorch import make_pytorch_runnable_method
from bentoml._internal.frameworks.pytorch import PyTorchTensorContainer
from bentoml._internal.runner.container import AutoContainer


class _IdentityModule(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _HalfLinearModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 1, bias=False).half()
        nn.init.ones_(self.linear.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _DummyPytorchRunnable(PytorchModelRunnable):
    def __init__(self, model: nn.Module) -> None:
        self.device_id = "cpu"
        self.model = model


@pytest.mark.parametrize("batch_axis", [0, 1])
def test_pytorch_container(batch_axis: int):
    one_batch = torch.arange(6).reshape(2, 3)
    batch_list = [one_batch, one_batch + 1]
    merged_batch = torch.cat(batch_list, dim=batch_axis)

    batches, indices = PyTorchTensorContainer.batches_to_batch(
        batch_list,
        batch_dim=batch_axis,
    )
    assert batches.shape == merged_batch.shape
    assert (batches == merged_batch).all()
    assert (
        PyTorchTensorContainer.batch_to_batches(
            merged_batch,
            indices=indices,
            batch_dim=batch_axis,
        )[0]
        == one_batch
    ).all()

    assert (
        PyTorchTensorContainer.from_payload(
            PyTorchTensorContainer.to_payload(one_batch)
        )
        == one_batch
    ).all()

    assert (
        AutoContainer.from_payload(AutoContainer.to_payload(one_batch, batch_dim=0))
        == one_batch
    ).all()


@pytest.mark.parametrize(
    ("np_dtype", "torch_dtype"),
    [
        (np.float16, torch.float16),
        (np.float32, torch.float32),
        (np.float64, torch.float64),
        (np.int8, torch.int8),
        (np.int32, torch.int32),
        (np.int64, torch.int64),
        (np.uint8, torch.uint8),
        (np.bool_, torch.bool),
    ],
)
def test_pytorch_runnable_preserves_numpy_dtype(
    np_dtype: type[np.generic],
    torch_dtype: torch.dtype,
) -> None:
    runnable = _DummyPytorchRunnable(_IdentityModule())
    run_method = make_pytorch_runnable_method("__call__")
    arr = np.array([[1, 0]], dtype=np_dtype)

    out = run_method(runnable, arr)

    assert isinstance(out, torch.Tensor)
    assert out.dtype == torch_dtype
    assert out.device.type == "cpu"
    assert torch.equal(out, torch.tensor(arr))


@pytest.mark.parametrize(
    ("np_dtype", "torch_dtype"),
    [
        (np.float16, torch.float16),
        (np.float32, torch.float32),
        (np.int64, torch.int64),
    ],
)
def test_pytorch_runnable_preserves_dataframe_dtype_without_warning(
    np_dtype: type[np.generic],
    torch_dtype: torch.dtype,
) -> None:
    runnable = _DummyPytorchRunnable(_IdentityModule())
    run_method = make_pytorch_runnable_method("__call__")
    df = pd.DataFrame(np.array([[1, 2], [3, 4]], dtype=np_dtype))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = run_method(runnable, df)

    assert out.dtype == torch_dtype
    assert out.device.type == "cpu"
    assert not any("not writable" in str(w.message) for w in caught)


def test_pytorch_runnable_handles_readonly_numpy_array() -> None:
    runnable = _DummyPytorchRunnable(_IdentityModule())
    run_method = make_pytorch_runnable_method("__call__")
    arr = np.array([[1.0, 2.0]], dtype=np.float16)
    arr.flags.writeable = False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = run_method(runnable, arr)

    assert out.dtype == torch.float16
    assert not any("not writable" in str(w.message) for w in caught)


def test_pytorch_runner_float16_model_with_float16_numpy_input() -> None:
    saved = bentoml.pytorch.save_model("half_linear_test", _HalfLinearModule())
    runner = saved.to_runner()
    runner.init_local()
    try:
        arr = np.ones((1, 4), dtype=np.float16)
        out = runner.run(arr)
    finally:
        runner.destroy()
        bentoml.models.delete(saved.tag)

    assert isinstance(out, torch.Tensor)
    assert out.dtype == torch.float16
    assert torch.allclose(out, torch.tensor([[4.0]], dtype=torch.float16))
