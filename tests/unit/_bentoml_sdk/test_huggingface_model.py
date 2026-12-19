from __future__ import annotations

from _bentoml_sdk.models import HuggingFaceModel
from _bentoml_sdk.models.huggingface import DEFAULT_HF_ENDPOINT
from bentoml._internal.bento.bento import BentoModelInfo
from bentoml._internal.tag import Tag


def test_huggingface_model_hashable_with_include_and_exclude_lists():
    m1 = HuggingFaceModel(
        "google-bert/bert-base-uncased",
        revision="main",
        endpoint=DEFAULT_HF_ENDPOINT,
        include=["*.safetensors", "config.json"],
        exclude=["*.bin"],
    )
    m2 = HuggingFaceModel(
        "google-bert/bert-base-uncased",
        revision="main",
        endpoint=DEFAULT_HF_ENDPOINT,
        include=["*.safetensors", "config.json"],
        exclude=["*.bin"],
    )
    m_different = HuggingFaceModel(
        "google-bert/bert-base-uncased",
        revision="main",
        endpoint=DEFAULT_HF_ENDPOINT,
        include=["*.bin"],
        exclude=["*.safetensors"],
    )

    assert m1 == m2
    assert hash(m1) == hash(m2)
    assert len({m1, m2}) == 1
    assert len({m1, m_different}) == 2
    assert m1.include == ["*.safetensors", "config.json"]
    assert m1.exclude == ["*.bin"]


def test_huggingface_model_hashable_with_only_include_or_exclude():
    with_include = HuggingFaceModel("org/model", include=["*.json"])
    with_exclude = HuggingFaceModel("org/model", exclude=["*.pt"])
    without_filters = HuggingFaceModel("org/model")

    assert len({with_include, with_exclude, without_filters}) == 3


def test_huggingface_model_from_info_is_hashable():
    info = BentoModelInfo(
        tag=Tag("org--model", "abc123"),
        registry="huggingface",
        metadata={
            "model_id": "org/model",
            "revision": "rev123",
            "endpoint": DEFAULT_HF_ENDPOINT,
            "include": ["*.safetensors"],
            "exclude": ["*.msgpack"],
        },
    )

    model = HuggingFaceModel.from_info(info)
    expected = HuggingFaceModel(
        model_id="org/model",
        revision="rev123",
        endpoint=DEFAULT_HF_ENDPOINT,
        include=["*.safetensors"],
        exclude=["*.msgpack"],
    )

    assert model == expected
    assert hash(model) == hash(expected)
    assert {model: "ok"}[expected] == "ok"
