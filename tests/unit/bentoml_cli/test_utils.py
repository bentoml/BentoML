from __future__ import annotations

import pytest

from bentoml.exceptions import BentoMLException
from bentoml_cli.utils import _validate_docker_tag


@pytest.mark.parametrize(
    "tag",
    [
        "iris_classifier",
        "iris_classifier:v1.0.0",
        "my-org/iris__classifier:latest",
        "ghcr.io/my-org/iris.classifier:v1",
        "localhost:5000/iris_classifier",
        "localhost:5000/iris_classifier:v1",
        "Registry.Example.com:5000/team/iris:V1",
    ],
)
def test_validate_docker_tag_accepts_valid_tags(tag: str):
    assert _validate_docker_tag(tag) == tag


@pytest.mark.parametrize(
    "tag",
    [
        "Iris",
        "iris classifier",
        "iris$classifier:v1",
        "iris..classifier",
        "iris-",
        "my-org//iris",
        "my-org/Iris:v1",
        "localhost:5000/Iris",
        "iris:v1:v2",
        ":v1",
        # used to take exponential time and never return
        "my-org/sentiment-analysis-service-production_V2:latest",
    ],
)
def test_validate_docker_tag_rejects_invalid_names(tag: str):
    with pytest.raises(BentoMLException, match="Name components"):
        _validate_docker_tag(tag)
