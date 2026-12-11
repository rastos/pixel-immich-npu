"""
Splits the time of a request into waiting and work.  Installed as immich_ml/timing.py (see install.sh).

A request waits in two places: for a thread of the pool, and in npu_server for its turn on the NPU.  Everything else is
work: decoding, resizing, the NPU run, moving tensors, reading the result.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent import futures
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from threading import Lock
from typing import Any


@dataclass
class Split:
    wait_ms: float = 0.0
    npu_ms: float = 0.0
    lock: Lock = field(default_factory=Lock)


current: ContextVar[Split | None] = ContextVar("npu_request_split", default=None)


def add(wait_ms: Any = None, npu_ms: Any = None) -> None:
    """Adds to the request this code runs for; nothing happens outside a request (a health check, a preload)."""
    split = current.get()
    if split is not None:
        with split.lock:
            split.wait_ms += float(wait_ms or 0.0)
            split.npu_ms += float(npu_ms or 0.0)


class ThreadPoolExecutor(futures.ThreadPoolExecutor):
    """Immich's request pool, which also notes the wait for a free thread and lets the thread know its request."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> futures.Future[Any]:
        context, queued = copy_context(), time.monotonic()

        def work() -> Any:
            add(wait_ms=(time.monotonic() - queued) * 1000)
            return fn(*args, **kwargs)

        return super().submit(context.run, work)
