from __future__ import annotations

import logging
import os
import signal
import threading
import time

import psutil

logger = logging.getLogger(__name__)

SUPERVISOR_PID_ENV = "BENTOML_SUPERVISOR_PID"
CHECK_INTERVAL = 1.0
# How long a worker may take to finish the ongoing requests after its supervisor is gone.
# Nobody is left to kill the worker if it hangs, so it can't wait indefinitely.
GRACEFUL_TIMEOUT = 30.0


def _get_supervisor(pid: int) -> psutil.Process | None:
    """Return the supervisor process, or None if it isn't running anymore."""
    try:
        supervisor = psutil.Process(pid)
        # The ID of a dead process can be reused by an unrelated one, which must be newer.
        if supervisor.create_time() > psutil.Process().create_time():
            return None
        return supervisor
    except psutil.NoSuchProcess:
        return None


def _is_alive(supervisor: psutil.Process) -> bool:
    # NOTE: don't compare the ID with os.getppid(). The supervisor may not be the direct parent,
    # e.g. the Python executable of a virtual environment is a launcher on Windows.
    try:
        # is_running() also checks the creation time, in case that the ID is reused
        return supervisor.is_running() and supervisor.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _watch(supervisor: psutil.Process | None) -> None:
    while supervisor is not None and _is_alive(supervisor):
        time.sleep(CHECK_INTERVAL)

    logger.warning("The supervisor process exited unexpectedly, shutting down worker.")
    # Uvicorn finishes the ongoing requests and runs the shutdown hooks on SIGTERM. Don't use
    # os.kill(), which terminates the process immediately on Windows.
    signal.raise_signal(signal.SIGTERM)
    time.sleep(GRACEFUL_TIMEOUT)
    logger.error("Worker did not shut down in %s seconds, exiting.", GRACEFUL_TIMEOUT)
    os._exit(1)


def exit_with_supervisor() -> None:
    """
    Shut down the current worker process when the supervisor that started it is gone.

    The supervisor stops the workers when it exits normally, but it has no chance to do so if
    it is killed by SIGKILL or the OOM killer. The workers would keep serving on the inherited
    socket and occupying the memory and GPUs.

    It does nothing if the process is not started by a BentoML supervisor.
    """
    # Don't leak it to the subprocesses of the worker, they are not managed by the supervisor
    pid = os.environ.pop(SUPERVISOR_PID_ENV, None)
    if pid is None:
        return
    threading.Thread(
        target=_watch,
        args=(_get_supervisor(int(pid)),),
        name="bentoml-supervisor-watcher",
        daemon=True,
    ).start()
