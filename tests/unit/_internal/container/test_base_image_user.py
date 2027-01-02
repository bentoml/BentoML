from __future__ import annotations

import pytest

from _bentoml_impl.docker import generate_dockerfile
from bentoml._internal.bento.bento import ImageInfo
from bentoml._internal.bento.build_config import CondaOptions
from bentoml._internal.bento.build_config import DockerOptions
from bentoml._internal.container.generate import generate_containerfile


@pytest.mark.parametrize("legacy", [True, False])
def test_setup_steps_run_as_root_for_custom_base_image(tmp_path, legacy: bool) -> None:
    # the base image may have a non-root user, which can't create the BentoML user
    if legacy:
        dockerfile = generate_containerfile(
            DockerOptions(base_image="nonroot:latest"),
            str(tmp_path),
            conda=CondaOptions(),
            bento_fs=tmp_path,
        )
    else:
        dockerfile = generate_dockerfile(
            ImageInfo(base_image="nonroot:latest", python_version="3.11"), tmp_path
        )

    instructions = [
        line
        for line in dockerfile.splitlines()
        if line.startswith(("FROM ", "RUN ", "USER "))
    ]
    assert instructions[0].startswith("FROM nonroot:latest")
    assert instructions[1] == "USER root"
    # the container must not run as root
    assert [line for line in instructions if line.startswith("USER ")] == [
        "USER root",
        "USER bentoml",
    ]
