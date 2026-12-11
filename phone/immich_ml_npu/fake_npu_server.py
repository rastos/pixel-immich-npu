"""
A stand-in for npu_server that answers the same socket protocol with ONNX Runtime.  FOR TESTS ON THE PC ONLY:
it runs models on the CPU, which nothing on the phone may do.  It never goes to the phone (install.sh does not
copy it).

Protocol (the real server's, unchanged): little-endian; request = u32 header_len, JSON
{"model", "inputs": [{"shape", "dtype"}]}, then the raw tensors; response = u32 header_len, JSON
{"ok", "error", "ms", "outputs": [{"name", "shape", "dtype"}]}, then the raw tensors; any number of requests per
connection.  A wrong shape, an unknown model or a header over 64 KiB answers ok=false and the connection stays
usable; tensor bytes that cannot be what the model takes close the connection.

Shared memory (Unix sockets only): {"model": "_shm"} with a memory file (memfd sealed against shrinking) passed as SCM_RIGHTS maps
it for the connection; inputs with "offset" are then read from it, and the outputs of every answer that fit are written into it, each
starting on a multiple of 16 from 0, with "offset" in their description instead of bytes after the header.

Models: face_det, face_rec and the OCR detectors/readers run the real ONNX files when they are found
(FAKE_NPU_ONNX, default $NPU_WORK/dl_onnx); clip_visual and clip_textual give a deterministic
pseudo-embedding of their input, because the SigLIP2 weights are not needed to test the service around them.
OCR readers answer logits (log of the ONNX probabilities), or with "reduce": "ctc" the best class per step and its share.

Run:  python fake_npu_server.py --tcp 9099        (or --unix PATH on a system that has Unix sockets)
In a test: `with FakeNpu() as npu: ... npu.address` (tcp:127.0.0.1:PORT), and set npu.mode / npu.healthy / npu.delay.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import mmap
import os
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ONNX_DIR = Path(os.environ.get("FAKE_NPU_ONNX", (__import__("os").environ.get("NPU_WORK", "work") + "/dl_onnx")))
MAX_HEADER = 64 * 1024
MAX_TENSOR = 128 * 1024 * 1024
DTYPES = {"f32": np.dtype("<f4"), "i32": np.dtype("<i4"), "u8": np.dtype("u1")}

CANVASES = ((736, 736), (736, 992), (736, 1120), (736, 1472), (992, 736), (1120, 736), (1472, 736))
WIDTHS = (224, 320, 448, 640, 960, 1280)


def model_table() -> dict[str, tuple[str, tuple[int, ...]]]:
    """name -> (dtype, input shape), written out here and not taken from the client's code."""
    table = {
        "clip_visual": ("f32", (1, 384, 384, 3)),
        "clip_textual": ("i32", (1, 64)),
        "face_det": ("f32", (1, 640, 640, 3)),
        "face_rec": ("f32", (1, 112, 112, 3)),
    }
    for h, w in CANVASES:
        table[f"ocr_det_{h}x{w}"] = ("f32", (1, h, w, 3))
    for w in WIDTHS:
        table[f"ocr_rec_{w}"] = ("f32", (1, 48, w, 3))
    return table


class Onnx:
    def __init__(self) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self._sessions: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._ort, self._options = ort, options

    def session(self, key: str, path: Path) -> Any | None:
        with self._lock:
            if key not in self._sessions:
                self._sessions[key] = (
                    self._ort.InferenceSession(str(path), self._options, providers=["CPUExecutionProvider"])
                    if path.is_file()
                    else None
                )
            return self._sessions[key]


def _unit(seed_bytes: bytes) -> np.ndarray:
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "little"))
    vector = rng.standard_normal((1, 1152)).astype(np.float32)
    return vector / np.linalg.norm(vector)


class FakeNpu:
    def __init__(self, tcp_port: int | None = 0, unix_path: str | None = None, models_loaded: bool = True) -> None:
        self.table = model_table()
        self.healthy = models_loaded
        self.not_ready_reason = "ocr_rec_1280 is not loaded"
        # normal | die (read a request, then close) | hang (read it, never answer) | empty (ok, no outputs)
        # | nan (outputs full of NaN) | truncate (promise the outputs, send half, close) | refuse (ok=false)
        self.mode = "normal"
        self.delay = 0.0
        self.wait_ms = 0.0  # what it says each request waited for the NPU
        self.log: list[tuple[str, list[list[int]]]] = []  # model and input shapes, for tests
        self.shm_enabled = True  # False: refuse the memory file, as an older server does
        self.shm_requests = 0  # requests whose inputs came through shared memory
        self.shm_answers = 0  # answers whose outputs went through it
        self.connections = 0
        self.in_flight = 0
        self.peak = 0
        self._mutex = threading.Lock()
        self._stop = threading.Event()
        self._onnx: Onnx | None = None
        if unix_path is not None:
            self.address = unix_path
            self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # type: ignore[attr-defined]
            self._listener.bind(unix_path)
            os.chmod(unix_path, 0o600)
        else:
            self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._listener.bind(("127.0.0.1", tcp_port or 0))
            self.address = f"tcp:127.0.0.1:{self._listener.getsockname()[1]}"
        self._listener.listen(64)
        self._conns: list[socket.socket] = []

    # -- lifecycle -------------------------------------------------------------------------------------------------

    def start(self) -> FakeNpu:
        threading.Thread(target=self._accept, daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            self._listener.close()
        except OSError:
            pass
        for conn in list(self._conns):
            try:
                conn.close()
            except OSError:
                pass

    def __enter__(self) -> FakeNpu:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except OSError:
                return
            self._conns.append(conn)
            self.connections += 1
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    # -- protocol --------------------------------------------------------------------------------------------------

    @staticmethod
    def _read_prefix(conn: socket.socket) -> tuple[bytes | None, list[int]]:
        """The 4 length bytes of a request, and the descriptors that came with them."""
        data, fds = b"", []
        while len(data) < 4:
            if conn.family == socket.AF_UNIX:
                chunk, got, _, _ = socket.recv_fds(conn, 4 - len(data), 4)
                fds += got
            else:
                chunk = conn.recv(4 - len(data))
            if not chunk:
                for fd in fds:
                    os.close(fd)
                return None, []
            data += chunk
        return data, fds

    @staticmethod
    def _read(conn: socket.socket, size: int) -> bytes | None:
        chunks, got = [], 0
        while got < size:
            data = conn.recv(min(size - got, 1 << 20))
            if not data:
                return None
            chunks.append(data)
            got += len(data)
        return b"".join(chunks)

    def _reply(
        self, conn: socket.socket, ok: bool, error: str | None, ms: float, outputs: list[np.ndarray], mem: mmap.mmap | None = None
    ) -> None:
        blobs = [a.astype("<f4" if a.dtype.kind == "f" else "<i4").tobytes() for a in outputs]
        places: list[int] | None = None
        if mem is not None and sum((len(b) + 15) // 16 * 16 for b in blobs) <= len(mem):
            places, at = [], 0
            for blob in blobs:
                places.append(at)
                mem[at : at + len(blob)] = blob
                at += (len(blob) + 15) // 16 * 16
            self.shm_answers += bool(blobs)
        header = json.dumps(
            {
                "ok": ok,
                "error": error,
                "ms": ms,
                "wait_ms": self.wait_ms,
                "at_ms": time.monotonic() * 1000 - self.wait_ms - ms,
                "outputs": [
                    {"name": f"out{i}", "shape": list(a.shape), "dtype": "f32" if a.dtype == np.float32 else "i32"}
                    | ({} if places is None else {"offset": places[i]})
                    for i, a in enumerate(outputs)
                ],
            }
        ).encode()
        conn.sendall(struct.pack("<I", len(header)) + header + (b"" if places is not None else b"".join(blobs)))

    def _serve(self, conn: socket.socket) -> None:
        mem: mmap.mmap | None = None
        try:
            while not self._stop.is_set():
                prefix, fds = self._read_prefix(conn)
                if prefix is None:
                    return
                (header_len,) = struct.unpack("<I", prefix)
                if header_len > MAX_HEADER:
                    remaining = header_len
                    while remaining:  # skip it so that the next request lines up
                        data = conn.recv(min(remaining, 1 << 20))
                        if not data:
                            return
                        remaining -= len(data)
                    self._reply(conn, False, f"header of {header_len} bytes is over {MAX_HEADER}", 0.0, [])
                    continue
                raw = self._read(conn, header_len)
                if raw is None:
                    return
                try:
                    request = json.loads(raw)
                    if request["model"] == "_shm":
                        mem = self._map(fds, mem)
                        self._reply(conn, mem is not None, None if mem is not None else "no shared memory", 0.0, [])
                        for fd in fds:
                            os.close(fd)
                        continue
                    model, specs = request["model"], request["inputs"]
                    shapes = [[int(n) for n in s["shape"]] for s in specs]
                    dtypes = [DTYPES[s["dtype"]] for s in specs]
                    sizes = [math.prod(shape) * dt.itemsize for shape, dt in zip(shapes, dtypes)]
                    if any(n < 0 for shape in shapes for n in shape) or sum(sizes) > MAX_TENSOR:
                        return  # cannot be what any model takes: close
                    offsets = [s.get("offset") for s in specs]
                    if any(o is not None for o in offsets):
                        if mem is None or any(not isinstance(o, int) or o < 0 or o + n > len(mem) for o, n in zip(offsets, sizes)):
                            self._reply(conn, False, "the inputs do not fit the memory file", 0.0, [])
                            continue
                        self.shm_requests += 1
                except (ValueError, KeyError, TypeError):
                    self._reply(conn, False, "header is not a valid request", 0.0, [])
                    continue
                tensors = []
                for shape, dt, size, off in zip(shapes, dtypes, sizes, offsets):
                    body = bytes(mem[off : off + size]) if off is not None else self._read(conn, size)
                    if body is None:
                        return
                    tensors.append(np.frombuffer(body, dtype=dt).reshape(shape))
                tensors = [self.numbers(t, s.get("norm") or {}) if t.dtype == np.uint8 else t for t, s in zip(tensors, specs)]
                self.log.append((str(model), shapes))
                with self._mutex:
                    self.in_flight += 1
                    self.peak = max(self.peak, self.in_flight)
                try:
                    if self.mode == "die":
                        return
                    if self.mode == "hang":
                        self._stop.wait(60)
                        return
                    if self.delay:
                        time.sleep(self.delay)
                    started = time.perf_counter()
                    try:
                        if self.mode == "refuse" and str(model) != "_health":
                            raise ValueError("fake refusal")
                        outputs = self._run(str(model), tensors)
                        if request.get("reduce") == "ctc":
                            outputs = self.best(outputs[0])
                    except ValueError as e:
                        self._reply(conn, False, str(e), 0.0, [])
                        continue
                    if str(model) != "_health":
                        if self.mode == "empty":
                            outputs = []
                        elif self.mode == "nan":
                            outputs = [np.full_like(o, np.nan) if o.dtype.kind == "f" else o for o in outputs]
                        elif self.mode == "truncate":
                            header = json.dumps({"ok": True, "error": None, "ms": 1.0, "outputs": [
                                {"name": "out0", "shape": list(outputs[0].shape),
                                 "dtype": "f32" if outputs[0].dtype.kind == "f" else "i32"}]}).encode()
                            conn.sendall(struct.pack("<I", len(header)) + header + outputs[0].tobytes()[: outputs[0].nbytes // 2])
                            return
                    self._reply(conn, True, None, (time.perf_counter() - started) * 1000, outputs, mem)
                finally:
                    with self._mutex:
                        self.in_flight -= 1
        except OSError:
            return
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _map(self, fds: list[int], mem: mmap.mmap | None) -> mmap.mmap | None:
        """The memory file of a connection, if it is acceptable: a memfd sealed against shrinking."""
        if not self.shm_enabled or mem is not None or len(fds) != 1:
            return mem
        try:
            # 1034 is F_GET_SEALS and 2 is F_SEAL_SHRINK: Python's fcntl has no names for them before 3.14
            if not fcntl.fcntl(fds[0], 1034) & 2 or not 16384 <= os.fstat(fds[0]).st_size <= 64 << 20:
                return mem
            return mmap.mmap(fds[0], os.fstat(fds[0]).st_size)
        except OSError:
            return mem

    @staticmethod
    def numbers(picture: np.ndarray, norm: dict[str, Any]) -> np.ndarray:
        """A picture's bytes as the model's numbers; written apart from bytes_to_float of the real server."""
        x = picture.astype(np.float32) / np.float32(norm.get("div", 1))
        x = x * np.float32(norm.get("mul", 1))
        x = x - np.float32(norm.get("sub", 0))
        if norm.get("bgr"):
            x = x[..., ::-1]
        if norm.get("pad127"):
            used = np.flatnonzero((picture != 127).any(axis=(0, 1, 3)))
            x = x.copy()
            x[:, :, used[-1] + 1 if len(used) else 0 :] = 0
        return np.ascontiguousarray(x, dtype=np.float32)

    @staticmethod
    def best(logits: np.ndarray) -> list[np.ndarray]:
        """Written apart from the real server: a plain softmax, whose share is given where a character is read."""
        index = logits.argmax(axis=2)
        share = 1 / np.exp(logits - logits.max(axis=2, keepdims=True)).sum(axis=2)
        read = index != 0
        read[:, 1:] &= index[:, 1:] != index[:, :-1]
        return [index.astype(np.int32), np.where(read, share, 0).astype(np.float32)]

    # -- models ----------------------------------------------------------------------------------------------------

    def _run(self, model: str, tensors: list[np.ndarray]) -> list[np.ndarray]:
        if model == "_health":
            if tensors:
                raise ValueError("_health takes no inputs")
            if not self.healthy:
                raise ValueError(self.not_ready_reason)
            return []
        if model not in self.table:
            raise ValueError(f"unknown model {model}")
        dtype, shape = self.table[model]
        if len(tensors) != 1 or tuple(tensors[0].shape) != shape or tensors[0].dtype != DTYPES[dtype]:
            raise ValueError(f"{model} takes {dtype} {list(shape)}")
        x = tensors[0]
        if model == "clip_visual":
            return [_unit(x.tobytes())]
        if model == "clip_textual":
            return [_unit(b"text" + x.tobytes())]
        if self._onnx is None:
            self._onnx = Onnx()
        nchw = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
        if model == "face_det":
            return self._onnx_run("face_det", ONNX_DIR / "buffalo_l" / "detection" / "model.onnx", nchw, 9, shape)
        if model == "face_rec":
            return self._onnx_run("face_rec", ONNX_DIR / "buffalo_l" / "recognition" / "model.onnx", nchw, 1, shape)
        if model.startswith("ocr_det_"):
            return self._onnx_run("ocr_det", ONNX_DIR / "ocr" / "det.onnx", nchw, 1, shape)
        out = self._onnx_run("ocr_rec", ONNX_DIR / "ocr" / "rec.onnx", nchw, 1, shape)[0]
        return [np.log(np.maximum(out, 1e-30)).astype(np.float32)]  # logits that softmax back to the probabilities

    def _onnx_run(self, key: str, path: Path, nchw: np.ndarray, count: int, shape: tuple[int, ...]) -> list[np.ndarray]:
        assert self._onnx is not None
        session = self._onnx.session(key, path)
        if session is None:
            raise ValueError(f"{path.name} for {key} is not on this machine (set FAKE_NPU_ONNX)")
        outputs = session.run(None, {session.get_inputs()[0].name: nchw})
        return [np.ascontiguousarray(o, dtype=np.float32) for o in outputs[:count]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fake npu_server for tests on the PC (CPU inference: never on the phone)")
    parser.add_argument("--tcp", type=int, help="listen on 127.0.0.1:PORT")
    parser.add_argument("--unix", help="listen on this Unix socket path")
    parser.add_argument("--not-ready", action="store_true", help="answer _health with an error")
    args = parser.parse_args()
    server = FakeNpu(tcp_port=args.tcp, unix_path=args.unix, models_loaded=not args.not_ready).start()
    print("fake npu listening on", server.address, flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
