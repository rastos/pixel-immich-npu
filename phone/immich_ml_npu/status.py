"""
A small read-only status page for the phone service: GET /status (HTML, refreshes every 5 s) and GET /status.json.

Installed as immich_ml/status.py; immich-ml-3.4.2.patch adds `app.include_router(status.router)` and one
dependency on /predict.

Privacy: the page is built from counters and timings only.  It never sees a photo, the text of a search, the text
OCR read, or an embedding; the only thing a request contributes is which task it was, how long it took, whether it
worked, and where it came from.  Everything is in memory (gone at a restart); /ping and the status routes are not
counted.
"""

from __future__ import annotations

import html
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from immich_ml import timing
from immich_ml.schemas import ModelTask, ModelType

# what the person using Immich calls each thing the service does
TASKS = ("photo search", "typed search", "faces", "OCR")
RECENT = 20
REFRESH_S = 5


def task_of(identity: tuple[ModelType, ModelTask]) -> str:
    kind, task = identity
    if task == ModelTask.SEARCH:
        return "photo search" if kind == ModelType.VISUAL else "typed search"
    return "faces" if task == ModelTask.FACIAL_RECOGNITION else "OCR"


def _day(moment: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(moment))


@dataclass
class TaskStats:
    total: int = 0
    today: int = 0
    errors: int = 0
    errors_today: int = 0
    ok: int = 0
    ok_ms_sum: float = 0.0
    ok_wait_sum: float = 0.0  # of ok_ms_sum: waiting for a thread or for the NPU
    ok_npu_sum: float = 0.0  # of ok_ms_sum: the NPU runs themselves
    last_ms: float | None = None
    last_at: float | None = None
    day: str = ""


@dataclass
class Recent:
    at: float
    task: str
    ms: float
    ok: bool
    ip: str
    error: str = ""
    wait_ms: float = 0.0


@dataclass
class Stats:
    started: float = field(default_factory=time.time)
    tasks: dict[str, TaskStats] = field(default_factory=lambda: {task: TaskStats() for task in TASKS})
    recent: deque[Recent] = field(default_factory=lambda: deque(maxlen=RECENT))
    last_at: float | None = None
    opened: int = 0  # pictures opened (decoded)
    reused: int = 0  # requests that took a picture another request had opened
    lock: Lock = field(default_factory=Lock)

    def picture(self, reused: bool) -> None:
        with self.lock:
            if reused:
                self.reused += 1
            else:
                self.opened += 1

    def record(self, tasks: list[str], seconds: float, ok: bool, ip: str, error: str = "",
               wait_ms: float = 0.0, npu_ms: float = 0.0) -> None:
        """One /predict request that asked for `tasks` (a request can ask for several; each counts it once)."""
        now = time.time()
        ms = seconds * 1000
        wait_ms = min(wait_ms, ms)  # a request for several tasks waits for them side by side
        today = _day(now)
        with self.lock:
            for name in dict.fromkeys(tasks):
                stats = self.tasks[name]
                if stats.day != today:  # first request of a new day
                    stats.day, stats.today, stats.errors_today = today, 0, 0
                stats.total += 1
                stats.today += 1
                stats.last_ms, stats.last_at = ms, now
                if ok:
                    stats.ok += 1
                    stats.ok_ms_sum += ms
                    stats.ok_wait_sum += wait_ms
                    stats.ok_npu_sum += npu_ms
                else:
                    stats.errors += 1
                    stats.errors_today += 1
            self.recent.appendleft(Recent(now, "+".join(dict.fromkeys(tasks)), ms, ok, ip, error, wait_ms))
            self.last_at = now

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        today = _day(now)
        with self.lock:
            tasks = {
                name: {
                    "requests": s.total,
                    "requests_today": s.today if s.day == today else 0,
                    "errors": s.errors,
                    "errors_today": s.errors_today if s.day == today else 0,
                    "last_ms": None if s.last_ms is None else round(s.last_ms, 1),
                    "avg_ms": None if not s.ok else round(s.ok_ms_sum / s.ok, 1),
                    "avg_wait_ms": None if not s.ok else round(s.ok_wait_sum / s.ok, 1),
                    "avg_work_ms": None if not s.ok else round((s.ok_ms_sum - s.ok_wait_sum) / s.ok, 1),
                    "avg_npu_ms": None if not s.ok else round(s.ok_npu_sum / s.ok, 1),
                    "last_at": None if s.last_at is None else _stamp(s.last_at),
                }
                for name, s in self.tasks.items()
            }
            recent = [
                {"time": _stamp(r.at), "task": r.task, "ms": round(r.ms, 1), "wait_ms": round(r.wait_ms, 1),
                 "work_ms": round(r.ms - r.wait_ms, 1), "ok": r.ok, "ip": r.ip, "error": r.error}
                for r in self.recent
            ]
            last_at = self.last_at
            pictures = {"opened": self.opened, "reused": self.reused}
        return {
            "now": _stamp(now),
            "started": _stamp(self.started),
            "last_request": None if last_at is None else _stamp(last_at),
            "last_request_seconds_ago": None if last_at is None else round(now - last_at, 1),
            "pictures": pictures,
            "tasks": tasks,
            "recent": recent,
        }


def _stamp(moment: float) -> str:
    return datetime.fromtimestamp(moment).strftime("%Y-%m-%d %H:%M:%S")


stats = Stats()


def npu_state() -> dict[str, Any]:
    from immich_ml.sessions import npu

    if not npu.enabled:
        return {"ready": True, "text": "not used", "reason": ""}
    state = npu.health()
    return {"ready": state.ok, "text": "ready" if state.ok else "not ready", "reason": state.reason}


def document() -> dict[str, Any]:
    return {"npu": npu_state(), **stats.snapshot()}


def tracker(get_entries: Callable[..., Any]) -> Callable[..., AsyncGenerator[None, None]]:
    """A dependency for /predict that notes the request when it ends, however it ends."""

    async def track(request: Request, entries: list[Any] = Depends(get_entries)) -> AsyncGenerator[None, None]:
        started = time.monotonic()
        split = timing.Split()
        timing.current.set(split)
        tasks = [task_of(entry.model.identity) for entry in entries]
        ip = request.client.host if request.client else "?"
        try:
            yield
        except HTTPException as e:
            stats.record(tasks, time.monotonic() - started, False, ip, f"HTTP {e.status_code}: {str(e.detail)[:100]}")
            raise
        except BaseException as e:
            stats.record(tasks, time.monotonic() - started, False, ip, type(e).__name__)
            raise
        stats.record(tasks, time.monotonic() - started, True, ip, "", split.wait_ms, split.npu_ms)

    return track


# -- the routes ----------------------------------------------------------------------------------------------------

router = APIRouter()


@router.get("/status.json", include_in_schema=False)
def status_json() -> JSONResponse:
    return JSONResponse(document(), headers={"Cache-Control": "no-store"})


def _ago(seconds: float | None) -> str:
    if seconds is None:
        return "never"
    seconds = int(seconds)
    if seconds < 90:
        return f"{seconds} s ago"
    if seconds < 5400:
        return f"{seconds // 60} min ago"
    return f"{seconds // 3600} h {seconds % 3600 // 60} min ago"


def _cell(value: Any) -> str:
    return "-" if value is None else html.escape(str(value))


def render(data: dict[str, Any]) -> str:
    npu = data["npu"]
    colour = "#1a7f37" if npu["ready"] else "#cf222e"
    rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{t['requests']}</td><td>{t['requests_today']}</td>"
        f"<td>{_cell(t['last_ms'])}</td><td>{_cell(t['avg_ms'])}</td>"
        f"<td>{_cell(t['avg_wait_ms'])}</td><td>{_cell(t['avg_work_ms'])}</td><td>{_cell(t['avg_npu_ms'])}</td><td>{t['errors']} ({t['errors_today']} today)</td></tr>"
        for name, t in data["tasks"].items()
    )
    recent = "".join(
        f"<tr class='{'' if r['ok'] else 'bad'}'><td>{html.escape(r['time'][11:])}</td><td>{html.escape(r['task'])}</td>"
        f"<td>{r['ms']}</td><td>{r['wait_ms']}</td><td>{r['work_ms']}</td><td>{'ok' if r['ok'] else 'error: ' + html.escape(r['error'])}</td>"
        f"<td>{html.escape(r['ip'])}</td></tr>"
        for r in data["recent"]
    ) or "<tr><td colspan='7'>no requests yet</td></tr>"
    reason = f" <small>{html.escape(npu['reason'])}</small>" if npu["reason"] else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="{REFRESH_S}"><title>Immich ML on the Pixel NPU</title>
<style>
body{{font:15px system-ui,sans-serif;margin:12px;max-width:760px;color:#1f2328}}
h1{{font-size:20px;margin:0 0 8px}} h2{{font-size:16px;margin:18px 0 6px}}
.npu{{display:inline-block;padding:2px 10px;border-radius:12px;color:#fff;background:{colour};font-weight:600}}
table{{border-collapse:collapse;width:100%}} th,td{{text-align:left;padding:4px 8px;border-bottom:1px solid #d0d7de}}
th{{font-size:12px;color:#57606a}} .bad td{{color:#cf222e}} small{{color:#57606a}}
</style></head><body>
<h1>Immich ML on the Pixel NPU</h1>
<p>NPU: <span class="npu">{html.escape(npu['text'])}</span>{reason}</p>
<p>Last request: {_cell(data['last_request'])} ({_ago(data['last_request_seconds_ago'])})<br>
<small>Service started {html.escape(data['started'])}; counters are since then. Now {html.escape(data['now'])}.</small></p>
<p>Pictures: {data['pictures']['opened']} opened, {data['pictures']['reused']} reused
<small>(a picture that search, faces and OCR all ask for is opened once)</small></p>
<h2>By task</h2>
<table><tr><th>Task</th><th>Requests</th><th>Today</th><th>Last ms</th><th>Average ms</th><th>of it waiting</th><th>of it work</th><th>work on the NPU</th><th>Errors</th></tr>{rows}</table>
<h2>Last {RECENT} requests</h2>
<table><tr><th>Time</th><th>Task</th><th>ms</th><th>waiting</th><th>work</th><th>Result</th><th>From</th></tr>{recent}</table>
<p><small>Counts /predict only. Nothing about the photos or texts is kept. <a href="/status.json">status.json</a></small></p>
</body></html>"""


@router.get("/status", include_in_schema=False, response_class=HTMLResponse)
def status_page() -> HTMLResponse:
    return HTMLResponse(render(document()), headers={"Cache-Control": "no-store"})
