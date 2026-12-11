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
    plain_wait_ms: float = 0.0  # added up as it comes
    plain_npu_ms: float = 0.0
    spans: list[tuple[float, float, float]] = field(default_factory=list)  # queued, started, ended: the service's clock, ms
    lock: Lock = field(default_factory=Lock)

    @property
    def npu_ms(self) -> float:
        return self.plain_npu_ms + sum(end - start for _, start, end in self.spans)  # the NPU runs one at a time

    @property
    def wait_ms(self) -> float:
        events = sorted([(q, 0, 1) for q, _, _ in self.spans] + [(s, 0, -1) for _, s, _ in self.spans]
                        + [(s, 1, 1) for _, s, _ in self.spans] + [(e, 1, -1) for _, _, e in self.spans])
        queued = running = 0
        waited, last = 0.0, 0.0
        for at, which, step in events:
            if queued > 0 and running == 0:
                waited += at - last
            last = at
            if which == 0:
                queued += step
            else:
                running += step
        return self.plain_wait_ms + waited


current: ContextVar[Split | None] = ContextVar("npu_request_split", default=None)


def add(wait_ms: Any = None, npu_ms: Any = None) -> None:
    """Adds to the request this code runs for; nothing happens outside a request (a health check, a preload)."""
    split = current.get()
    if split is not None:
        with split.lock:
            split.plain_wait_ms += float(wait_ms or 0.0)
            split.plain_npu_ms += float(npu_ms or 0.0)


def add_job(at_ms: Any, wait_ms: Any, npu_ms: Any) -> None:
    """One run of the NPU service: `at_ms` is when it was queued there (the service's clock), then it waited and ran.  An answer
    without `at_ms` counts alone, as it came."""
    if not isinstance(at_ms, (int, float)) or isinstance(at_ms, bool):
        return add(wait_ms, npu_ms)
    split = current.get()
    if split is not None:
        wait, ran = float(wait_ms or 0.0), float(npu_ms or 0.0)
        with split.lock:
            split.spans.append((at_ms, at_ms + wait, at_ms + wait + ran))


class ThreadPoolExecutor(futures.ThreadPoolExecutor):
    """Immich's request pool, which also notes the wait for a free thread and lets the thread know its request."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> futures.Future[Any]:
        context, queued = copy_context(), time.monotonic()

        def work() -> Any:
            add(wait_ms=(time.monotonic() - queued) * 1000)
            return fn(*args, **kwargs)

        return super().submit(context.run, work)
