from __future__ import annotations

import pytest

from bentoml._internal.configuration import DEBUG_ENV_VAR
from bentoml._internal.configuration import GRPC_DEBUG_ENV_VAR
from bentoml._internal.configuration import QUIET_ENV_VAR
from bentoml._internal.configuration import VERBOSITY_ENV_VAR
from bentoml._internal.configuration import get_debug_mode
from bentoml._internal.configuration import get_quiet_mode
from bentoml._internal.configuration import set_debug_mode
from bentoml._internal.configuration import set_quiet_mode


@pytest.fixture(autouse=True)
def _clean_verbosity_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (VERBOSITY_ENV_VAR, DEBUG_ENV_VAR, QUIET_ENV_VAR, GRPC_DEBUG_ENV_VAR):
        monkeypatch.delenv(var, raising=False)


def test_set_debug_mode_false_disables_debug_mode() -> None:
    set_debug_mode(True)
    assert get_debug_mode() is True

    set_debug_mode(False)
    assert get_debug_mode() is False


def test_set_debug_mode_false_does_not_enable_debug_when_unset() -> None:
    set_debug_mode(False)
    assert get_debug_mode() is False


def test_set_debug_mode_false_does_not_clobber_quiet_mode() -> None:
    set_quiet_mode(True)
    set_debug_mode(False)
    assert get_quiet_mode() is True
    assert get_debug_mode() is False


def test_set_quiet_mode_false_disables_quiet_mode() -> None:
    set_quiet_mode(True)
    assert get_quiet_mode() is True

    set_quiet_mode(False)
    assert get_quiet_mode() is False


def test_set_quiet_mode_false_does_not_enable_quiet_when_unset() -> None:
    set_quiet_mode(False)
    assert get_quiet_mode() is False


def test_set_quiet_mode_false_does_not_clobber_debug_mode() -> None:
    set_debug_mode(True)
    set_quiet_mode(False)
    assert get_debug_mode() is True
    assert get_quiet_mode() is False
