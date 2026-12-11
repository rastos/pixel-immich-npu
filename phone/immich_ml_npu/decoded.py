"""
Opens each picture once.  Installed as immich_ml/decoded.py (see immich-ml-3.4.2.patch).

Immich asks for photo search, faces and OCR of a picture at the same moment, as three requests with the same JPEG.
The first one opens it; the others wait for that (without holding a thread) or find it ready.  The key is the JPEG
bytes themselves, compared in full.  An error is not kept: each request that waited gets it, and the next request
opens the picture again.  A picture is dropped after its third use, when the pictures held come to more than
MAX_BYTES (the one unused longest first) and after IDLE_S without use, so an idle service holds none.

Nobody changes the shared picture: the models only read it (resize, crop, transform, np.asarray make new data).
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from PIL import Image

from immich_ml import status, timing

USES = 3
MAX_BYTES = 150_000_000
IDLE_S = 60.0


@dataclass
class Entry:
    key: bytes
    task: asyncio.Future[Image.Image]
    uses: int = 1
    size: int = 0  # known once opened
    timer: asyncio.TimerHandle | None = field(default=None, repr=False)


entries: OrderedDict[bytes, Entry] = OrderedDict()


def held() -> int:
    return sum(entry.size for entry in entries.values())


def drop(entry: Entry) -> None:
    if entry.timer is not None:
        entry.timer.cancel()
    if entries.get(entry.key) is entry:
        del entries[entry.key]


def touch(entry: Entry) -> None:
    if entry.timer is not None:
        entry.timer.cancel()
    entry.timer = asyncio.get_running_loop().call_later(IDLE_S, drop, entry)
    entries.move_to_end(entry.key)


def opened(entry: Entry) -> None:
    """Done callback of the task that opens the picture."""
    if entry.task.cancelled() or entry.task.exception() is not None:
        return drop(entry)  # an error is not kept (reading it here also keeps asyncio from reporting it unread)
    image = entry.task.result()
    entry.size = image.width * image.height * 4 + len(entry.key)
    while entries and held() > MAX_BYTES:
        drop(next(iter(entries.values())))


async def open_once(image: bytes, opener: Callable[[], Awaitable[Image.Image]]) -> Image.Image:
    """The picture for these JPEG bytes: `opener()` runs for the first request, the others share its result."""
    if not isinstance(image, bytes):
        return await opener()
    entry = entries.get(image)
    first = entry is None
    if entry is None:
        entry = entries[image] = Entry(image, asyncio.ensure_future(opener()))
        entry.task.add_done_callback(lambda _, entry=entry: opened(entry))
    else:
        entry.uses += 1
    touch(entry)
    if entry.uses >= USES:
        drop(entry)
    started = time.monotonic()
    try:
        picture = await asyncio.shield(entry.task)  # a request that goes away does not stop the opening for the others
    finally:
        if not first:
            timing.add(wait_ms=(time.monotonic() - started) * 1000)
    status.stats.picture(reused=not first)
    return picture
