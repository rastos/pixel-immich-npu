"""
The shared-memory transport between the service and npu_server, against fake_npu_server.py (which has its own implementation of it)
on a Unix socket: same answers as the socket transfer, fall back to it when the memory file is refused, and no array that points into
memory the next request overwrites.
"""

from __future__ import annotations

import json
import socket
import struct
import threading

import numpy as np
import pytest

from fake_npu_server import FakeNpu
from immich_ml.sessions import npu
from test_service import entries, predict


@pytest.fixture
def unix_fake(tmp_path):
    with FakeNpu(unix_path=str(tmp_path / "n.sock")) as server:
        yield server


@pytest.fixture
def client(unix_fake):
    c = npu.NpuClient(unix_fake.address)
    yield c
    c.close()


def picture(seed: int, shape=(1, 384, 384, 3)):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


NORM = {"div": 255, "mul": 2.0, "sub": 1.0}


def test_answers_are_the_same_as_over_the_socket(unix_fake, client, monkeypatch):
    ids = np.arange(64, dtype=np.int32)[None]
    plain = npu.NpuClient(unix_fake.address)
    with monkeypatch.context() as m:  # its connection is made without a memory file and stays so
        m.setattr(npu, "_SHM_ON", False)
        want = [plain.run("clip_visual", [picture(s)], norm=NORM)[0].tobytes() for s in range(5)]
        want_text = plain.run("clip_textual", [ids])[0].tobytes()
    assert unix_fake.shm_requests == 0
    for seed in range(5):
        assert client.run("clip_visual", [picture(seed)], norm=NORM)[0].tobytes() == want[seed]
    assert client.run("clip_textual", [ids])[0].tobytes() == want_text
    assert unix_fake.shm_requests == 6 and unix_fake.shm_answers == 6
    plain.close()


def test_a_refused_memory_file_leaves_the_socket_transfer(unix_fake, client):
    unix_fake.shm_enabled = False
    out = client.run("clip_visual", [picture(1)], norm=NORM)
    assert out[0].shape == (1, 1152) and unix_fake.shm_requests == 0 and unix_fake.shm_answers == 0
    assert client.run("clip_visual", [picture(1)], norm=NORM)[0].tobytes() == out[0].tobytes()


def test_tcp_has_no_shared_memory():
    with FakeNpu() as server:
        c = npu.NpuClient(server.address)
        c.run("clip_visual", [picture(1)], norm=NORM)
        assert server.shm_requests == 0
        c.close()


def test_an_answer_is_not_overwritten_by_the_next_request(unix_fake, client):
    first = client.run("clip_visual", [picture(1)], norm=NORM)[0]
    keep = first.copy()
    second = client.run("clip_visual", [picture(2)], norm=NORM)[0]
    assert first.tobytes() == keep.tobytes() and first.tobytes() != second.tobytes()
    assert not np.shares_memory(first, second)


def test_a_request_that_does_not_fit_goes_over_the_socket_and_the_answer_still_fits(unix_fake, client, monkeypatch):
    monkeypatch.setattr(npu, "SHM_SIZE", 16384)
    c = npu.NpuClient(unix_fake.address)
    out = c.run("clip_visual", [picture(3)], norm=NORM)  # 442 KB of picture, 4.6 KB of answer
    assert unix_fake.shm_requests == 0 and unix_fake.shm_answers == 1
    assert out[0].tobytes() == client.run("clip_visual", [picture(3)], norm=NORM)[0].tobytes()
    c.close()


def test_a_connection_that_went_stale_is_replaced(unix_fake, client):
    client.run("clip_visual", [picture(1)], norm=NORM)
    for conn in list(unix_fake._conns):
        conn.close()
    assert client.run("clip_visual", [picture(1)], norm=NORM)[0].shape == (1, 1152)
    assert unix_fake.shm_requests == 2


def test_many_threads_each_get_their_own_answer(unix_fake, client):
    bad, expected = [], {}
    for seed in range(24):
        expected[seed] = client.run("clip_visual", [picture(seed)], norm=NORM)[0].tobytes()
    unix_fake.shm_requests = 0

    def work(k: int) -> None:
        for i in range(30):
            seed = (k * 7 + i) % 24
            try:
                if client.run("clip_visual", [picture(seed)], norm=NORM)[0].tobytes() != expected[seed]:
                    bad.append((k, i))
            except Exception as e:  # noqa: BLE001
                bad.append((k, i, repr(e)))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not bad and unix_fake.shm_requests == 240


def serve_once(path: str, outputs: list[dict]):
    """A server that takes the memory file, then answers one request with the given (hostile) output descriptions."""
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(path)
    listener.listen(1)

    def run() -> None:
        conn, _ = listener.accept()
        for step in range(2):
            data, fds, _, _ = socket.recv_fds(conn, 4, 1)
            (n,) = struct.unpack("<I", data)
            body = b""
            while len(body) < n:
                body += conn.recv(n - len(body))
            request = json.loads(body)
            if step == 1:
                for spec in request["inputs"]:  # the input is in the memory file: nothing follows on the socket
                    assert "offset" in spec
            answer = json.dumps({"ok": True, "error": None, "ms": 1.0, "wait_ms": 0.0, "outputs": outputs if step else []}).encode()
            conn.sendall(struct.pack("<I", len(answer)) + answer)
            if step == 1:
                conn.sendall(b"\0" * 64)
        conn.close()
        listener.close()

    threading.Thread(target=run, daemon=True).start()


@pytest.mark.parametrize(
    "offset", [npu.SHM_SIZE, npu.SHM_SIZE - 4, -4, 3, "x", True, None.__class__.__name__]
)
def test_an_output_outside_the_memory_file_is_an_error(tmp_path, offset):
    path = str(tmp_path / "h.sock")
    serve_once(path, [{"name": "o", "shape": [1, 4], "dtype": "f32", "offset": offset}])
    c = npu.NpuClient(path)
    with pytest.raises(npu.NpuError):
        c.run("clip_visual", [picture(1)], norm=NORM)
    c.close()


async def test_the_service_answers_the_same_over_shared_memory(unix_fake, http, fake, face_image, text_image, monkeypatch):
    from immich_ml import main

    async def everything():
        main.model_cache.clear()
        return [
            (await predict(http, entries(what), face_image if what != "ocr" else text_image)).json()
            for what in ("visual", "faces", "ocr")
        ]

    over_tcp = await everything()
    npu.client.close()
    monkeypatch.setattr(npu.client, "address", unix_fake.address)
    over_memory = await everything()
    assert unix_fake.shm_requests > 3 and unix_fake.shm_answers > 3
    assert json.dumps(over_memory, sort_keys=True) == json.dumps(over_tcp, sort_keys=True)
