"""
Immich ML session that runs a model on the Pixel's NPU, through the Unix socket of `npu_server`.

Installed as immich_ml/sessions/npu.py (see install.sh); immich-ml-3.4.2.patch makes ModelFormat.NPU use it.

Rules this file keeps (plan "Review Focus"):
  * Nothing here can fall back to another engine.  Every failure to reach the NPU, however the operating system
    words it (FileNotFoundError for a missing socket included), leaves as an `NpuError`, which is an HTTP 500.
  * A request owns one connection from its first byte to its last (a request with several runs on their way at once, see `pipelined`,
    has one for each), so two requests at once never read each
    other's answer.  The whole exchange (connect, send, receive) has one deadline of `timeout_s` (15 s).
  * Only the three models the NPU has can run.  Any other model name is refused with a clear message.
  * Whatever comes back is checked against what the model must return, so a short, empty or non-finite answer
    is an error and never an embedding.
  * `_health` says whether the NPU is ready: it feeds /ping and the status page.

Socket protocol (owned by npu_server, not changed here): little-endian; request = u32 header_len, JSON
{"model", "inputs": [{"shape", "dtype"}]}, raw tensors; response = u32 header_len, JSON
{"ok", "error", "ms", "wait_ms", "at_ms", "outputs": [{"name", "shape", "dtype"}]}, raw tensors.  ms = the NPU run, wait_ms = the wait for it,
at_ms = when the job joined the queue (the monotonic clock of the phone, in ms), so that runs of one request on their way at once are counted once (timing.py).
A text reader's request also has "reduce": "ctc": the answer is then the best class of each step (i32) and its softmax share (f32),
not the 18385 logits of each step, which are up to 12 MB a line.
On a Unix socket each connection first passes a memory file (memfd, sealed against shrinking) with {"model": "_shm"}: both sides map it, a request
then has "offset" in each input and carries no tensor bytes, and the answer's outputs have "offset" too.  A refusal (or an older npu_server)
leaves that connection on the socket transfer described above, which stays valid for every request.
Pictures go as bytes ("dtype": "u8", RGB) with "norm": how npu_server makes the model's numbers of them, the same as Immich would.
"""

from __future__ import annotations

import fcntl
import json
import math
import mmap
import os
import socket
import struct
import threading
import time
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import HTTPException
from numpy.typing import NDArray

from immich_ml import timing
from immich_ml.config import clean_name, log, settings
from immich_ml.schemas import ModelIdentity, ModelInput, ModelTask, ModelType, Shape

_OFF = ("0", "false", "no", "off")
enabled: bool = os.environ.get("MACHINE_LEARNING_NPU", "1").lower() not in _OFF  # this service is NPU only

DEFAULT_SOCKET = "/data/data/com.termux/files/home/npu/run/npu.sock"
TIMEOUT_S = 15.0  # one request, connect to last byte
HEALTH_TIMEOUT_S = 5.0
HEALTH_CACHE_S = 5.0
MAX_HEADER = 64 * 1024
MAX_PAYLOAD = 256 * 1024 * 1024
IDLE_CONNECTIONS = 32
_SHM_ON = os.environ.get("MACHINE_LEARNING_NPU_SHM", "1").lower() not in _OFF and hasattr(os, "memfd_create")
F_ADD_SEALS, F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_GROW = 1033, 1, 2, 4  # Linux values; Python's fcntl lacks them before 3.14
SHM_SIZE = 8 << 20  # address space only: pages exist once used, up to the largest request or answer (3.3 MB, 4.3 MB) of the connection

# the only models the NPU has, by task; any other name is an error rather than a different model's output
SUPPORTED: dict[ModelTask, str] = {
    ModelTask.SEARCH: "ViT-SO400M-16-SigLIP2-384__webli",
    ModelTask.FACIAL_RECOGNITION: "buffalo_l",
    ModelTask.OCR: "PP-OCRv5_mobile",
}

# what the NPU models are fixed to (docs/superpowers/plans/2026-12-08-phone-service.md, "Socket protocol")
OCR_DET_CANVASES = ((736, 736), (736, 992), (736, 1120), (736, 1472), (992, 736), (1120, 736), (1472, 736))
OCR_REC_WIDTHS = (224, 320, 448, 640, 960, 1280)
OCR_REC_HEIGHT = 48
OCR_CLASSES = 18385  # 18383 characters, the CTC blank, and the space
CLIP_DIM = 1152
CLIP_TOKENS = 64
FACE_DET_OUTPUTS = ((12800, 1), (3200, 1), (800, 1), (12800, 4), (3200, 4), (800, 4), (12800, 10), (3200, 10), (800, 10))

_CHARSET = Path(__file__).with_name("npu_charset.txt")

# the small files each model reads from its Hugging Face repository; never weights
_FILES: dict[ModelIdentity, tuple[str, ...]] = {
    (ModelType.VISUAL, ModelTask.SEARCH): ("config.json", "visual/preprocess_cfg.json"),
    (ModelType.TEXTUAL, ModelTask.SEARCH): (
        "config.json",
        "textual/tokenizer.json",
        "textual/tokenizer_config.json",
        "textual/special_tokens_map.json",
    ),
}


class NpuError(HTTPException):
    """The NPU could not give an answer.  An HTTP 500 for the caller, and never a cue to use another engine."""

    def __init__(self, message: str) -> None:
        super().__init__(500, message)
        self.message = message


class _Conn:
    """A socket to npu_server and, if it took one, the memory file that both sides map."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.mem: mmap.mmap | None = None

    def close(self) -> None:
        self.sock.close()
        if self.mem is not None:
            try:
                self.mem.close()
            except BufferError:  # a view is still alive: the mapping goes with it
                pass
            self.mem = None


class _StaleConnection(Exception):
    """A connection from the pool that the other end had already closed."""


@dataclass(frozen=True)
class Node:
    name: str
    shape: tuple[int | str, ...]


@dataclass(frozen=True)
class Spec:
    """One model of npu_server: what goes in and what must come out."""

    model: str
    dtype: str
    shape: tuple[int, ...]  # as the NPU takes it: NHWC for images
    outputs: tuple[tuple[int | None, ...], ...]  # None matches any size
    reduce: str | None = None
    norm: dict[str, Any] | None = None  # for a picture: (value / div) * mul - sub, see bytes_to_float in npu_server.cc

    @property
    def nchw(self) -> tuple[int, ...] | None:
        return (self.shape[0], self.shape[3], self.shape[1], self.shape[2]) if len(self.shape) == 4 else None


# what Immich does to a pixel before ONNX Runtime; SigLIP2's 0.5/0.5 is checked against its preprocess_cfg.json by the tests
_HALF: dict[str, Any] = {"mul": 1 / 127.5, "sub": 1.0}
_HALF_255: dict[str, Any] = {"div": 255, "mul": 2.0, "sub": 1.0}


def spec_for(identity: ModelIdentity, shape: Shape | None = None) -> Spec:
    kind, task = identity
    shape = shape or Shape(batch=1)
    match identity:
        case (ModelType.VISUAL, ModelTask.SEARCH):
            return Spec("clip_visual", "f32", (1, 384, 384, 3), ((1, CLIP_DIM),), norm=_HALF_255)
        case (ModelType.TEXTUAL, ModelTask.SEARCH):
            return Spec("clip_textual", "i32", (1, CLIP_TOKENS), ((1, CLIP_DIM),))
        case (ModelType.DETECTION, ModelTask.FACIAL_RECOGNITION):
            return Spec("face_det", "f32", (1, 640, 640, 3), FACE_DET_OUTPUTS, norm={"mul": 1 / 128, "sub": 127.5 / 128})
        case (ModelType.RECOGNITION, ModelTask.FACIAL_RECOGNITION):
            return Spec("face_rec", "f32", (1, 112, 112, 3), ((1, 512),), norm=_HALF)
        case (ModelType.DETECTION, ModelTask.OCR):
            canvas = (shape.height, shape.width)
            if canvas not in OCR_DET_CANVASES:
                raise NpuError(f"The NPU has no text detector for a {canvas[0]}x{canvas[1]} canvas")
            return Spec(
                f"ocr_det_{canvas[0]}x{canvas[1]}", "f32", (1, *canvas, 3), ((1, 1, *canvas),), norm=_HALF | {"bgr": True}
            )
        case (ModelType.RECOGNITION, ModelTask.OCR):
            if shape.width not in OCR_REC_WIDTHS:
                raise NpuError(f"The NPU has no text reader for width {shape.width}")
            return Spec(
                f"ocr_rec_{shape.width}",
                "f32",
                (1, OCR_REC_HEIGHT, shape.width, 3),
                ((1, None), (1, None)),
                "ctc",
                _HALF | {"bgr": True, "pad127": True},
            )
    raise NpuError(f"The NPU has no model for {kind} / {task}")


_DTYPES = {"f32": np.dtype("<f4"), "i32": np.dtype("<i4"), "u8": np.dtype("u1")}


def _dtype_name(array: NDArray[Any]) -> str:
    if array.dtype == np.float32:
        return "f32"
    if array.dtype == np.int32:
        return "i32"
    if array.dtype == np.uint8:
        return "u8"
    raise NpuError(f"The NPU takes float32, int32 or uint8 tensors, not {array.dtype}")


class NpuClient:
    """Talks to npu_server.  One connection serves one request at a time; idle ones wait in a small pool."""

    def __init__(self, address: str | None = None, timeout_s: float = TIMEOUT_S) -> None:
        self.address = address or os.environ.get("MACHINE_LEARNING_NPU_SOCKET", DEFAULT_SOCKET)
        self.timeout_s = timeout_s
        self._idle: list[_Conn] = []
        self._lock = threading.Lock()

    # -- connections -------------------------------------------------------------------------------------------

    def _connect(self, deadline: float) -> _Conn:
        try:
            # "tcp:host:port" exists for tests on machines without Unix sockets; the service uses a path
            if self.address.startswith("tcp:"):
                host, port = self.address[4:].rsplit(":", 1)
                family, target = socket.AF_INET, (host, int(port))
            else:
                family, target = socket.AF_UNIX, self.address
            conn = socket.socket(family, socket.SOCK_STREAM)
        except OSError as e:
            raise NpuError(f"Cannot open a socket for the NPU: {e}") from None
        try:
            conn.settimeout(max(deadline - time.monotonic(), 0.001))
            conn.connect(target)
        except TimeoutError:
            conn.close()
            raise NpuError(f"The NPU service did not accept a connection within {self.timeout_s:g} s") from None
        except OSError as e:  # FileNotFoundError and ConnectionRefusedError among them: the NPU service is not up
            conn.close()
            raise NpuError(f"The NPU service is not running ({type(e).__name__} on {self.address})") from None
        link = _Conn(conn)
        if _SHM_ON and conn.family == socket.AF_UNIX:
            try:
                self._pass_memory(link, deadline)
            except BaseException:
                link.close()
                raise
        return link

    def _pass_memory(self, link: _Conn, deadline: float) -> None:
        """Offers npu_server a memory file.  Whatever it answers other than ok, the connection goes on without one."""
        try:
            fd = os.memfd_create("npu", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        except OSError:
            return
        try:
            os.ftruncate(fd, SHM_SIZE)
            fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL)
            mem = mmap.mmap(fd, SHM_SIZE)
            header = b'{"model":"_shm","inputs":[]}'
            link.sock.settimeout(max(deadline - time.monotonic(), 0.001))
            try:
                socket.send_fds(link.sock, [struct.pack("<I", len(header)) + header], [fd])
            except OSError as e:
                mem.close()
                raise NpuError(f"The connection to the NPU broke ({type(e).__name__})") from None
        except OSError:  # no memory file on this system: the socket transfer it is
            return
        finally:
            os.close(fd)  # the mapping and npu_server keep the file
        try:
            (header_len,) = struct.unpack("<I", self._read(link.sock, 4, deadline))
            if not 2 <= header_len <= MAX_HEADER:
                raise NpuError(f"The NPU answered with a header of {header_len} bytes")
            answer = json.loads(bytes(self._read(link.sock, header_len, deadline)))
            if not isinstance(answer.get("ok"), bool):
                raise ValueError("wrong types")
        except (ValueError, AttributeError):
            mem.close()
            raise NpuError("The NPU answered with a header that is not valid") from None
        except BaseException:
            mem.close()
            raise
        if answer["ok"]:
            link.mem = mem
        else:
            mem.close()

    def _take(self, deadline: float) -> tuple[_Conn, bool]:
        with self._lock:
            if self._idle:
                return self._idle.pop(), True
        return self._connect(deadline), False

    def _give_back(self, conn: _Conn) -> None:
        with self._lock:
            if len(self._idle) < IDLE_CONNECTIONS:
                self._idle.append(conn)
                return
        conn.close()

    def close(self) -> None:
        with self._lock:
            idle, self._idle = self._idle, []
        for conn in idle:
            conn.close()

    # -- one exchange -------------------------------------------------------------------------------------------

    def _read(self, conn: socket.socket, size: int, deadline: float, first: bool = False) -> bytearray:
        buffer = bytearray(size)
        view, got = memoryview(buffer), 0
        while got < size:
            left = deadline - time.monotonic()
            if left <= 0:
                raise NpuError(f"The NPU did not answer within {self.timeout_s:g} s")
            conn.settimeout(left)
            try:
                count = conn.recv_into(view[got:], size - got)
            except TimeoutError:
                raise NpuError(f"The NPU did not answer within {self.timeout_s:g} s") from None
            except OSError as e:
                if first and got == 0 and isinstance(e, (ConnectionResetError, BrokenPipeError)):
                    raise _StaleConnection from None
                raise NpuError(f"The connection to the NPU broke ({type(e).__name__})") from None
            if count == 0:
                if first and got == 0:
                    raise _StaleConnection
                raise NpuError("The NPU service closed the connection before it answered")
            got += count
        return buffer

    def _send(
        self, conn: _Conn, request: bytes | None, deadline: float, header: bytes, inputs: Sequence[NDArray[Any]] | None
    ) -> None:
        """Sends one request.  `request` is the whole message for the socket transfer; with `inputs`, the
        tensors go into the memory file and `header` (which has their offsets) is all that is sent."""
        sock = conn.sock
        left = deadline - time.monotonic()
        if left <= 0:
            raise NpuError(f"The NPU did not answer within {self.timeout_s:g} s")
        sock.settimeout(left)
        if inputs is not None:
            offset = 0
            for a in inputs:  # the header was made with these offsets
                np.copyto(np.ndarray(a.shape, a.dtype, buffer=conn.mem, offset=offset), a)
                offset += (a.nbytes + 15) & ~15
            request = struct.pack("<I", len(header)) + header
        try:
            sock.sendall(request)  # the timeout bounds the whole send
        except TimeoutError:
            raise NpuError(f"The NPU did not take the request within {self.timeout_s:g} s") from None
        except OSError as e:
            if isinstance(e, (ConnectionResetError, BrokenPipeError)):
                raise _StaleConnection from None
            raise NpuError(f"The connection to the NPU broke ({type(e).__name__})") from None

    def _receive(self, conn: _Conn, deadline: float) -> tuple[dict[str, Any], list[NDArray[Any]]]:
        sock = conn.sock
        (header_len,) = struct.unpack("<I", self._read(sock, 4, deadline, first=True))
        if not 2 <= header_len <= MAX_HEADER:
            raise NpuError(f"The NPU answered with a header of {header_len} bytes")
        try:
            answer = json.loads(bytes(self._read(sock, header_len, deadline)))
            ok, outputs = answer["ok"], answer.get("outputs") or []
            if not isinstance(ok, bool) or not isinstance(outputs, list):
                raise ValueError("wrong types")
        except (ValueError, KeyError, TypeError):
            raise NpuError("The NPU answered with a header that is not valid") from None

        arrays: list[NDArray[Any]] = []
        if ok:
            total = 0
            plan = []
            for out in outputs:
                try:
                    shape, dtype = tuple(int(n) for n in out["shape"]), _DTYPES[out["dtype"]]
                    if any(n < 0 for n in shape):
                        raise ValueError("negative size")
                    where = out.get("offset")
                    if where is not None and (
                        conn.mem is None or not isinstance(where, int) or isinstance(where, bool) or where < 0 or where % 4
                    ):
                        raise ValueError("no such place")
                except (KeyError, ValueError, TypeError):
                    raise NpuError("The NPU described an output that is not valid") from None
                nbytes = math.prod(shape) * dtype.itemsize
                total += nbytes
                if total > MAX_PAYLOAD:
                    raise NpuError("The NPU answered with more data than any model produces")
                if where is not None and where + nbytes > SHM_SIZE:
                    raise NpuError("The NPU described an output outside the shared memory")
                plan.append((shape, dtype, nbytes, where))
            for shape, dtype, nbytes, where in plan:
                if where is None:
                    arrays.append(np.frombuffer(self._read(sock, nbytes, deadline), dtype=dtype).reshape(shape))
                else:  # copied out: the next request on this connection writes to the same place
                    arrays.append(np.ndarray(shape, dtype, buffer=conn.mem, offset=where).copy())
        return answer, arrays

    def start(
        self,
        model: str,
        inputs: Sequence[NDArray[Any]],
        reduce: str | None = None,
        norm: dict[str, Any] | None = None,
        resend: bool = True,
    ) -> Pending:
        """Sends a request and returns at once; the answer is `Pending.result()`.  The inputs are copied before this returns.
        Each request not yet answered has a connection of its own.  resend=False: the caller may reuse the input buffers once
        this returns, so the request is never sent a second time from them (a connection lost after sending fails it instead)."""
        specs = [
            {"shape": list(a.shape), "dtype": _dtype_name(a)} | ({"norm": norm or {}} if a.dtype == np.uint8 else {})
            for a in inputs
        ]
        extra = {"reduce": reduce} if reduce else {}
        arrays = [np.ascontiguousarray(a, dtype=_DTYPES[_dtype_name(a)]) for a in inputs]
        sizes = [(a.nbytes + 15) & ~15 for a in arrays]
        header = json.dumps({"model": model, "inputs": specs} | extra).encode()
        offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        shm_header = json.dumps(
            {"model": model, "inputs": [spec | {"offset": off} for spec, off in zip(specs, offsets)]} | extra
        ).encode()
        pending = Pending(self, arrays, header, shm_header, sum(sizes) <= SHM_SIZE, resend)
        pending._send(time.monotonic() + self.timeout_s)
        return pending

    def call(
        self,
        model: str,
        inputs: Sequence[NDArray[Any]],
        reduce: str | None = None,
        norm: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[NDArray[Any]]]:
        """Runs `model`; returns the answer's header and tensors.  Raises NpuError whatever goes wrong."""
        return self.start(model, inputs, reduce, norm).result()

    def run(
        self,
        model: str,
        inputs: Sequence[NDArray[Any]],
        reduce: str | None = None,
        norm: dict[str, Any] | None = None,
    ) -> list[NDArray[Any]]:
        """`call`, for a model that must answer: a refusal by the NPU service is an NpuError too."""
        return self.start(model, inputs, reduce, norm).arrays(model)


class Pending:
    """A request that is sent and not answered.  Ends in `result`, or `cancel`, which drops its connection."""

    def __init__(
        self, client: NpuClient, arrays: list[NDArray[Any]], header: bytes, shm_header: bytes, fits: bool, resend: bool = True
    ) -> None:
        self.client, self.arrays_in, self.header, self.shm_header, self.fits = client, arrays, header, shm_header, fits
        self.conn: _Conn | None = None
        self.reused = False
        self.deadline = 0.0
        self.plain: bytes | None = None
        self.resend = resend

    def _send(self, deadline: float) -> None:
        self.deadline = deadline
        client = self.client
        for attempt in range(2):
            conn, reused = client._take(deadline)
            try:
                if conn.mem is not None and self.fits and self.arrays_in:
                    client._send(conn, None, deadline, self.shm_header, self.arrays_in)
                else:
                    if self.plain is None:
                        self.plain = struct.pack("<I", len(self.header)) + self.header
                        self.plain += b"".join(a.tobytes() for a in self.arrays_in)
                    client._send(conn, self.plain, deadline, self.header, None)
            except _StaleConnection:
                conn.close()  # a pooled connection the service had dropped (it restarted): one more try, fresh
                if reused and attempt == 0:
                    client.close()  # the others in the pool are from the same dead service
                    continue
                raise NpuError("The NPU service closed the connection before it answered") from None
            except BaseException:
                conn.close()
                raise
            self.conn, self.reused = conn, reused
            return
        raise NpuError("The NPU service did not answer")  # not reachable: the second pass always raises or returns

    def result(self) -> tuple[dict[str, Any], list[NDArray[Any]]]:
        """The answer's header and tensors.  Raises NpuError whatever goes wrong."""
        conn, self.conn = self.conn, None
        if conn is None:
            raise NpuError("The NPU request was not sent or is answered already")
        client = self.client
        try:
            try:
                answer = client._receive(conn, self.deadline)
            except _StaleConnection:
                conn.close()
                if not self.reused or not self.resend:
                    raise NpuError("The NPU service closed the connection before it answered") from None
                client.close()  # the others in the pool are from the same dead service
                self.reused = False
                self._send(self.deadline)
                conn, self.conn = self.conn, None
                try:
                    answer = client._receive(conn, self.deadline)  # type: ignore[arg-type]
                except _StaleConnection:
                    raise NpuError("The NPU service closed the connection before it answered") from None
        except BaseException:
            if conn is not None:
                conn.close()
            raise
        client._give_back(conn)  # type: ignore[arg-type]
        return answer

    def arrays(self, model: str) -> list[NDArray[Any]]:
        """`result`, for a model that must answer: a refusal by the NPU service is an NpuError too."""
        header, arrays = self.result()
        if not header["ok"]:
            raise NpuError(f"The NPU service refused {model}: {str(header.get('error') or 'no reason given')[:200]}")
        timing.add_job(header.get("at_ms"), header.get("wait_ms"), header.get("ms"))
        return arrays

    def cancel(self) -> None:
        """Gives up the answer.  The service finishes the run, and finds the connection closed."""
        conn, self.conn = self.conn, None
        if conn is not None:
            conn.close()


client = NpuClient()


# -- readiness ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Health:
    ok: bool
    reason: str
    checked: float


_health: Health | None = None
_health_lock = threading.Lock()


def health(force: bool = False) -> Health:
    """The NPU service's `_health`, asked at most every 5 s.  ok only if every model is loaded and checked."""
    global _health
    last = _health
    if last is not None and not force and time.monotonic() - last.checked < HEALTH_CACHE_S:
        return last
    if not _health_lock.acquire(blocking=last is None or force):
        return last  # type: ignore[return-value]  # someone is asking just now; use what we had
    try:
        last = _health
        if last is not None and not force and time.monotonic() - last.checked < HEALTH_CACHE_S:
            return last
        probe = NpuClient(client.address, HEALTH_TIMEOUT_S)
        try:
            answer, _ = probe.call("_health", [])
            ok = bool(answer.get("ok"))
            reason = "" if ok else str(answer.get("error") or "the NPU service says it is not ready")[:200]
        except NpuError as e:
            ok, reason = False, e.message
        finally:
            probe.close()
        _health = Health(ok, reason, time.monotonic())
        return _health
    finally:
        _health_lock.release()


# -- the session Immich's models run on ---------------------------------------------------------------------------


def ensure_supported(model: Any) -> None:
    task = model.model_task
    name = clean_name(model.model_name)
    if SUPPORTED.get(task) != name:
        raise NpuError(
            f"This service runs {task.value} only with the model '{SUPPORTED.get(task)}' on the NPU, "
            f"and '{model.model_name}' is not available. Set the model for {task.value} in Immich's "
            "machine learning settings to the supported one."
        )


def download(model: Any) -> None:
    """What `InferenceModel.download` does for the NPU: the small config and tokenizer files, then a marker."""
    from huggingface_hub import snapshot_download

    ensure_supported(model)
    wanted = _FILES.get(model.identity, ())
    if not all((model.cache_dir / file).is_file() for file in wanted):
        log.info(f"Downloading the configuration of model '{model.model_name}' to {model.cache_dir}.")
        snapshot_download(
            f"{settings.model_organization}/{model.model_name}",
            revision=settings.model_revision,
            cache_dir=model.cache_dir,
            local_dir=model.cache_dir,
            allow_patterns=list(wanted),  # weights are on the NPU service, not here
        )
        if missing := [file for file in wanted if not (model.cache_dir / file).is_file()]:
            raise NpuError(f"Model '{model.model_name}' lacks {', '.join(missing)} in its Hugging Face repository")
    model.model_path.parent.mkdir(parents=True, exist_ok=True)
    model.model_path.write_text("npu\n")  # InferenceModel.cached looks for this


class NpuGraph:
    """One model of npu_server, in the shape of an ONNX Runtime session for Immich's model code."""

    edge_pad = True  # a text-detection canvas is padded by repeating the image's edge, not with a constant

    def __init__(self, spec: Spec, identity: ModelIdentity) -> None:
        self.spec = spec
        self.identity = identity
        # Immich's OCR decoder goes by this name: it gets the best classes and their shares, ready made
        out_name = "ctc_indices" if identity == (ModelType.RECOGNITION, ModelTask.OCR) else "output"
        self._inputs = [Node("text" if spec.dtype == "i32" else "input", spec.shape)]
        self._outputs = [
            Node(out_name if i == 0 else f"{out_name}_{i}", tuple(d or 0 for d in shape))
            for i, shape in enumerate(spec.outputs)
        ]

    @property
    def normalizes_input(self) -> bool:
        return self.spec.norm is not None  # Immich then hands over the picture's bytes, NHWC and RGB

    def get_inputs(self) -> Sequence[Node]:
        return self._inputs

    def get_outputs(self) -> Sequence[Node]:
        return self._outputs

    def get_metadata(self) -> dict[str, str]:
        if self.identity == (ModelType.RECOGNITION, ModelTask.OCR):
            if not _CHARSET.is_file():
                raise NpuError(f"The character list {_CHARSET.name} is missing from the installation")
            with _CHARSET.open(encoding="utf-8", newline="") as file:
                return {"character": file.read()}
        return {}

    def _layout(self, array: NDArray[Any]) -> NDArray[Any]:
        spec = self.spec
        if array.dtype == np.uint8 and spec.norm is not None:
            if tuple(array.shape) == spec.shape:
                return array
            raise NpuError(f"Model {spec.model} takes a {list(spec.shape)} picture, not {list(array.shape)}")
        if array.dtype != np.dtype(np.float32 if spec.dtype == "f32" else np.int32):
            raise NpuError(f"Model {spec.model} takes {spec.dtype} data, not {array.dtype}")
        if tuple(array.shape) == spec.shape:
            return array
        if spec.nchw is not None and tuple(array.shape) == spec.nchw:
            return np.ascontiguousarray(array.transpose(0, 2, 3, 1))
        raise NpuError(f"Model {spec.model} takes a {list(spec.shape)} input, not {list(array.shape)}")

    def start(self, output_names: list[str] | None, input_feed: ModelInput, resend: bool = True) -> Run:
        """`run` without waiting for the answer: `Run.result()` is what `run` returns."""
        feed = list(input_feed.values())
        if len(feed) != 1:
            raise NpuError(f"Model {self.spec.model} takes one input, not {len(feed)}")
        sent = client.start(self.spec.model, [self._layout(feed[0])], self.spec.reduce, self.spec.norm, resend)
        return Run(self, sent)

    def run(
        self,
        output_names: list[str] | None,
        input_feed: ModelInput,
        run_options: Any = None,
    ) -> list[NDArray[np.float32]]:
        return self.start(output_names, input_feed).result()

    def check(self, arrays: list[NDArray[Any]]) -> list[NDArray[np.float32]]:
        expected = self.spec.outputs
        if len(arrays) != len(expected):
            raise NpuError(f"Model {self.spec.model} returned {len(arrays)} outputs, not {len(expected)}")
        for array, want in zip(arrays, expected):
            if array.ndim != len(want) or any(w is not None and w != got for w, got in zip(want, array.shape)):
                raise NpuError(f"Model {self.spec.model} returned a {list(array.shape)} output, not {list(want)}")
            if self.spec.reduce and array is arrays[0]:
                if array.dtype.kind != "i" or array.size == 0 or array.min() < 0 or array.max() >= OCR_CLASSES:
                    raise NpuError(f"Model {self.spec.model} returned characters that do not exist")
                continue
            if array.dtype.kind != "f" or array.size == 0 or not np.isfinite(array).all():
                raise NpuError(f"Model {self.spec.model} returned an empty or invalid output")
        if self.spec.reduce and (arrays[0].shape != arrays[1].shape or arrays[1].min() < 0 or arrays[1].max() > 1.001):
            raise NpuError(f"Model {self.spec.model} returned shares that do not fit its characters")
        return arrays  # type: ignore[return-value]


class Run:
    """A run that is sent to the NPU and not answered yet."""

    def __init__(self, graph: NpuGraph, sent: Pending) -> None:
        self.graph, self.sent = graph, sent

    def result(self) -> list[NDArray[np.float32]]:
        return self.graph.check(self.sent.arrays(self.graph.spec.model))

    def cancel(self) -> None:
        self.sent.cancel()


AHEAD = max(1, int(os.environ.get("MACHINE_LEARNING_NPU_AHEAD", "3")))  # runs of one request on their way at the same time


def pipelined(jobs: Iterable[tuple[Any, ModelInput, Any]], ahead: int = AHEAD) -> Iterator[tuple[Any, list[NDArray[Any]]]]:
    """Runs `(graph, input_feed, tag)` of `jobs`, up to `ahead` sent before the first is answered, and yields `(tag, outputs)` in
    the order of `jobs`.  An error ends it at that run, and the runs on their way are dropped.  Each input is copied when its run
    is sent, so `jobs` may reuse its buffers.  A graph without `start` (not the NPU's) runs when its turn comes."""
    waiting: deque[tuple[Any, Any]] = deque()
    try:
        for graph, feed, tag in jobs:
            if hasattr(graph, "start"):
                waiting.append((tag, graph.start(None, feed, resend=False)))  # `jobs` may overwrite the inputs once sent
            else:
                waiting.append((tag, graph.run(None, feed)))
            while len(waiting) >= ahead:
                tag, run = waiting.popleft()
                yield tag, run.result() if hasattr(run, "result") else run
        while waiting:
            tag, run = waiting.popleft()
            yield tag, run.result() if hasattr(run, "result") else run
    finally:
        for _, run in waiting:
            if hasattr(run, "cancel"):
                run.cancel()


class NpuSession:
    """Opens no connection: models load when the service starts or the first request arrives, and the NPU
    service may start later than this one.  Whether it can answer is `health()`, and each run reports its own
    failure."""

    batches = (1,)

    def __init__(self, model_name: str, identity: ModelIdentity) -> None:
        self.model_name = model_name
        self.identity = identity
        match identity:
            case (ModelType.DETECTION, ModelTask.OCR):
                self.shapes = tuple(Shape(batch=1, height=h, width=w) for h, w in OCR_DET_CANVASES)
            case (ModelType.RECOGNITION, ModelTask.OCR):
                self.shapes = tuple(Shape(batch=1, width=w) for w in OCR_REC_WIDTHS)
            case _:
                self.shapes = (Shape(batch=1),)
        spec_for(identity, self.shapes[0])  # an identity the NPU has no model for fails here, not on a request
        self._graphs: dict[Shape, NpuGraph] = {}

    def for_shape(self, shape: Shape) -> NpuGraph:
        key = Shape(batch=1, height=shape.height, width=shape.width)
        if key not in self._graphs:
            self._graphs[key] = NpuGraph(spec_for(self.identity, key), self.identity)
        return self._graphs[key]

    def warm(self) -> None:
        pass  # the NPU service loads its models itself; whether it is ready is /ping's business
