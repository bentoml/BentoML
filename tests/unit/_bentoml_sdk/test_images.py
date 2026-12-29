from __future__ import annotations

from pathlib import Path

import pytest

from _bentoml_sdk.images import Image


def test_image_system_packages_are_shell_quoted() -> None:
    image = Image(distro="debian")

    image.system_packages("libpq-dev", "package name", "foo$(touch /tmp/pwned)")

    assert image.commands[-1] == (
        "apt-get install -q -y -o Dpkg::Options::=--force-confdef "
        "libpq-dev 'package name' 'foo$(touch /tmp/pwned)'"
    )


@pytest.mark.parametrize(
    "pyproject_body",
    [
        '[project]\nname = "demo"\nversion = "0.1.0"\n',
        '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = []\n',
    ],
)
def test_image_pyproject_toml_allows_missing_or_empty_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pyproject_body: str
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text(pyproject_body)

    image = Image(distro="debian")
    image.pyproject_toml("pyproject.toml")

    assert image.python_requirements == ""

    image.run("echo after-install")
    assert image.post_commands == ["echo after-install"]


def test_image_pyproject_toml_adds_declared_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n'
        'dependencies = ["httpx", "numpy"]\n'
    )

    image = Image(distro="debian")
    image.pyproject_toml("pyproject.toml")

    assert image.python_requirements == "httpx\nnumpy\n"
