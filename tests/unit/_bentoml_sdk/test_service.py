from __future__ import annotations

import bentoml


def test_find_dependent_by_path_returns_service() -> None:
    @bentoml.service
    class Classifier:
        pass

    @bentoml.service
    class Pipeline:
        model = bentoml.depends(Classifier)

    @bentoml.service
    class Entrypoint:
        pipeline = bentoml.depends(Pipeline)

    assert Entrypoint.find_dependent_by_path("pipeline") is Pipeline
    assert Entrypoint.find_dependent_by_path("pipeline.model") is Classifier
    assert Entrypoint.find_dependent_by_path("Classifier") is Classifier
