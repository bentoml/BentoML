from unittest.mock import Mock

import bentoml
from bentoml._internal.bento.bento import BentoModelInfo
from bentoml._internal.bento.bento import BentoServiceInfo
from bentoml._internal.utils.cattr import bentoml_cattr
from bentoml.models import HuggingFaceModel


def test_huggingface_model_id_survives_bento_metadata_round_trip(monkeypatch):
    model_id = "FacebookAI/roberta-large-mnli"
    commit = "a" * 40
    monkeypatch.setattr(HuggingFaceModel, "commit_hash", commit)

    @bentoml.service
    class ModelService:
        model = HuggingFaceModel(model_id)

    manifest = bentoml_cattr.unstructure(BentoServiceInfo.from_service(ModelService))
    info = bentoml_cattr.structure(manifest, BentoServiceInfo).models[0]
    assert info.tag == HuggingFaceModel(model_id.lower()).to_info().tag

    restored = info.to_model()
    assert restored.model_id == model_id
    assert restored.revision == commit


def test_restored_huggingface_model_reuses_its_pinned_commit(monkeypatch):
    model_id = "FacebookAI/roberta-large-mnli"
    commit = "a" * 40
    api = Mock()
    api.model_info.return_value.sha = commit
    monkeypatch.setattr(HuggingFaceModel, "_hf_api", api)
    info = BentoModelInfo(
        "facebookai--roberta-large-mnli:saved",
        registry="huggingface",
        metadata={
            "model_id": model_id,
            "revision": commit,
            "endpoint": "https://huggingface.co",
        },
    )

    restored_info = info.to_model().to_info()

    api.model_info.assert_not_called()
    assert restored_info.metadata["revision"] == commit
