from __future__ import annotations

import typing as t

import pytest

from bentoml._internal.utils import cached_contextmanager


def test_cached_contextmanager_clears_cache_on_exception() -> None:
    events: list[str] = []

    @cached_contextmanager("{name}")
    def resource(name: str) -> t.Generator[dict[str, t.Any], None, None]:
        handle = {"name": name, "active": True}
        events.append("enter")
        try:
            yield handle
        finally:
            handle["active"] = False
            events.append("exit")

    with pytest.raises(RuntimeError, match="boom"), resource("item") as first:
        assert first["active"] is True
        raise RuntimeError("boom")

    assert first["active"] is False
    assert events == ["enter", "exit"]

    with resource("item") as second:
        assert second is not first
        assert second["active"] is True

    assert events == ["enter", "exit", "enter", "exit"]


def test_cached_contextmanager_reuses_value_for_nested_calls() -> None:
    events: list[str] = []

    @cached_contextmanager("{name}")
    def resource(name: str) -> t.Generator[dict[str, t.Any], None, None]:
        handle = {"name": name, "active": True}
        events.append("enter")
        try:
            yield handle
        finally:
            handle["active"] = False
            events.append("exit")

    with resource("item") as outer:
        with resource("item") as inner:
            assert inner is outer
            assert inner["active"] is True
        assert outer["active"] is True

    assert outer["active"] is False
    assert events == ["enter", "exit"]
