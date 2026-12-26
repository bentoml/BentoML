from __future__ import annotations

import io
from datetime import timedelta

import yaml

from bentoml._internal.models.model import ModelInfo


def test_model_info_dump_serializes_timedelta_metadata():
    info = ModelInfo.__new__(ModelInfo)
    info.to_dict = lambda: {  # type: ignore[method-assign]
        "name": "training",
        "version": "v1",
        "metadata": {
            "elapsed": timedelta(seconds=1.25),
            "nested": {"durations": [timedelta(days=1, seconds=2), timedelta(0)]},
        },
    }

    stream = io.StringIO()
    info.dump(stream)
    loaded = yaml.safe_load(stream.getvalue())

    assert loaded["metadata"]["elapsed"] == 1.25
    assert loaded["metadata"]["nested"]["durations"] == [86402.0, 0.0]


def test_model_info_dump_returns_string_with_timedelta():
    info = ModelInfo.__new__(ModelInfo)
    info.to_dict = lambda: {  # type: ignore[method-assign]
        "name": "training",
        "version": "v1",
        "metadata": {"elapsed": timedelta(milliseconds=500)},
    }

    dumped = info.dump()
    assert isinstance(dumped, str)
    assert yaml.safe_load(dumped)["metadata"]["elapsed"] == 0.5
