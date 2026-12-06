"""One reference-counted multiprocessing manager for every shared encoding context in a process.

Starting a manager spawns a server process that imports relflow and Torch, so
one per field made worker loaders slow to start and costly to keep. Contexts
acquire the process's single manager when a loader shares them and release it
when they return to local storage; the last release shuts the server down.
"""

from multiprocessing import Manager
from multiprocessing.managers import SyncManager
from threading import Lock

guard = Lock()
current: SyncManager | None = None
holders = 0


def acquire() -> SyncManager:
    """Return the process's manager, starting it for the first holder."""
    global current, holders
    with guard:
        if current is None:
            current = Manager()
        holders += 1
        return current


def release() -> None:
    """Drop one holder, shutting the manager down after the last."""
    global current, holders
    with guard:
        if holders == 0:
            raise RuntimeError("released the interprocess manager more often than it was acquired")
        holders -= 1
        if holders == 0 and current is not None:
            current.shutdown()
            current = None


__all__ = ["acquire", "release"]
