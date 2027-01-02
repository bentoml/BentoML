from __future__ import annotations

import sys
from threading import Thread

import pytest

from bentoml._internal.utils.circus import create_standalone_arbiter
from bentoml.serving import create_watcher


@pytest.mark.skipif(sys.platform == "win32", reason="signals are required")
def test_stop_while_starting():
    watcher = create_watcher(
        name="sleep", args=["-c", "'import time; time.sleep(60)'"], use_sockets=False
    )
    arbiter = create_standalone_arbiter([watcher], threaded=True)
    exited: list[bool] = []
    arbiter.exit_stack.callback(exited.append, True)
    arbiter.start()
    # the watchers are not started yet, this used to block forever
    thread = Thread(target=arbiter.stop, daemon=True)
    thread.start()
    thread.join(20)
    assert not thread.is_alive()
    assert exited == [True]
    assert not watcher.processes
