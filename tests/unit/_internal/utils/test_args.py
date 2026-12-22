from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from bentoml._internal.configuration.containers import BentoMLContainer
from bentoml._internal.utils.args import set_arguments


@pytest.fixture(autouse=True)
def restore_bento_arguments() -> Iterator[None]:
    original = BentoMLContainer.bento_arguments.get()
    yield
    BentoMLContainer.bento_arguments.set(original)


def test_set_arguments_no_override_does_not_mutate_input():
    BentoMLContainer.bento_arguments.set({"b": 2})
    d: dict[str, Any] = {"a": 1}

    set_arguments(d, override=False)

    assert d == {"a": 1}
    stored = BentoMLContainer.bento_arguments.get()
    assert stored == {"a": 1, "b": 2}
    assert stored is not d


def test_set_arguments_no_override_keeps_existing_on_collision():
    BentoMLContainer.bento_arguments.set({"a": "cli", "b": 2})

    set_arguments({"a": "config"}, override=False)

    assert BentoMLContainer.bento_arguments.get() == {"a": "cli", "b": 2}


def test_set_arguments_override_replaces():
    BentoMLContainer.bento_arguments.set({"a": "old", "b": 2})
    d = {"a": "new"}

    set_arguments(d)

    assert BentoMLContainer.bento_arguments.get() == {"a": "new"}


def test_set_arguments_override_does_not_alias_input():
    d: dict[str, Any] = {"scale": 1}

    set_arguments(d)
    d["scale"] = 4

    stored = BentoMLContainer.bento_arguments.get()
    assert stored == {"scale": 1}
    assert stored is not d
