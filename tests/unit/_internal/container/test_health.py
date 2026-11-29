from __future__ import annotations

import importlib
import subprocess
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from bentoml._internal import container as internal_container
from bentoml._internal.container import docker
from bentoml._internal.container.base import Arguments
from bentoml_cli.cli import cli

container = importlib.import_module("bentoml.container")
containerize = importlib.import_module("bentoml_cli.containerize")


@pytest.fixture
def docker_commands(monkeypatch):
    commands = []
    monkeypatch.setattr(docker, "find_binary", lambda: "docker")

    def version(command):
        commands.append(command)
        return b'"25.0.0"\n'

    monkeypatch.setattr(subprocess, "check_output", version)
    return commands


@pytest.mark.parametrize("run_as_root", [False, True])
def test_cli_health_uses_root_choice(monkeypatch, docker_commands, run_as_root):
    builds = []

    def build(*args, **kwargs):
        builds.append(kwargs)
        return b"built"

    monkeypatch.setattr(containerize, "container", container)
    monkeypatch.setattr(
        containerize, "determine_container_tag", lambda *a, **k: ("example:latest",)
    )
    monkeypatch.setattr(container, "build", build)
    args = ["containerize", "example:latest", "--backend", "docker"]
    if run_as_root:
        args.append("--run-as-root")
    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 0, result.output
    expected = ["docker", "version", "--format", "{{json .Server.Version}}"]
    assert docker_commands == [(["sudo"] if run_as_root else []) + expected]
    assert builds[0]["_run_as_root"] is run_as_root


@pytest.mark.parametrize("run_as_root", [False, True])
def test_build_health_uses_root_choice(monkeypatch, docker_commands, run_as_root):
    builds = []

    def build(*args, **kwargs):
        builds.append(kwargs)
        return b"built"

    monkeypatch.setattr(container, "_internal_build", build)
    store = SimpleNamespace(get=lambda tag: SimpleNamespace(tag=tag))
    assert (
        container.build(
            "example:latest",
            _bento_store=store,
            _run_as_root=run_as_root,
            tag=("example:latest",),
        )
        == b"built"
    )
    expected = ["docker", "version", "--format", "{{json .Server.Version}}"]
    assert docker_commands == [(["sudo"] if run_as_root else []) + expected]
    assert builds[0]["_run_as_root"] is run_as_root


@pytest.mark.parametrize("run_as_root", [False, True])
def test_custom_health_remains_zero_argument(monkeypatch, run_as_root):
    calls = []

    def health():
        calls.append(True)
        return True

    builder = internal_container.OCIBuilder.create(
        "custom", health=health, construct_build_args=lambda: Arguments()
    )
    monkeypatch.setitem(
        internal_container.BUILDER_REGISTRY, "test-zero-argument-health", builder
    )
    assert internal_container.health(
        "test-zero-argument-health", run_as_root=run_as_root
    )
    assert calls == [True]


@pytest.mark.parametrize("run_as_root", [False, True])
@pytest.mark.parametrize("buildkit,healthy", [("1", False), ("0", True)])
def test_docker_health_preserves_version_guard(
    monkeypatch, run_as_root, buildkit, healthy
):
    monkeypatch.setenv("DOCKER_BUILDKIT", buildkit)
    monkeypatch.setattr(docker, "find_binary", lambda: "docker")
    monkeypatch.setattr(subprocess, "check_output", lambda command: b'"17.03.0"')
    assert docker.health(run_as_root=run_as_root) is healthy


def test_docker_health_preserves_process_error(monkeypatch):
    monkeypatch.setattr(docker, "find_binary", lambda: "docker")

    def fail(command):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "check_output", fail)
    with pytest.raises(subprocess.CalledProcessError):
        docker.health(run_as_root=True)


def test_docker_health_missing_binary(monkeypatch):
    monkeypatch.setattr(docker, "find_binary", lambda: None)
    assert not docker.health(run_as_root=True)
