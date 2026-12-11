"""
Builds the service the way install.sh does -- pristine Immich ML v3.4.2, the patch, the two new files -- in a
temporary directory, and imports it with a fake NPU service (fake_npu_server.py) behind it.  PC only.

Where the pristine tree comes from, first match:
  IMMICH_ML_SRC   a directory that holds immich_ml/ of v3.4.2 (LF line ends)
  IMMICH_REPO     a git clone of immich-app/immich with the tag v3.4.2 (default: the one under pixel-npu-work)
Tests needing the SigLIP2 configuration and tokenizer fetch them from Hugging Face once (small files, no weights),
into IMMICH_NPU_TEST_CACHE.
"""

from __future__ import annotations

import ctypes
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
APP = HERE.parent
CACHE = Path(os.environ.get("IMMICH_NPU_TEST_CACHE", Path(tempfile.gettempdir()) / "immich_npu_test_cache"))
IMAGES = Path(os.environ.get("IMMICH_NPU_TEST_IMAGES", (__import__("os").environ.get("NPU_WORK", "work") + "/dl_images")))


def build_tree(dest: Path) -> None:
    source = os.environ.get("IMMICH_ML_SRC")
    if source:
        shutil.copytree(Path(source) / "immich_ml", dest / "immich_ml")
    else:
        repo = os.environ.get("IMMICH_REPO", (__import__("os").environ.get("NPU_WORK", "work") + "/immich-src/immich"))
        archive = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", repo, "archive", "v3.4.2", "machine-learning/immich_ml"],
            check=True,
            capture_output=True,
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(dest / "src")
        shutil.move(str(dest / "src" / "machine-learning" / "immich_ml"), str(dest / "immich_ml"))
    for path in (dest / "immich_ml").rglob("*.py"):  # a Windows checkout may have turned the line ends
        data = path.read_bytes()
        if b"\r\n" in data:
            path.write_bytes(data.replace(b"\r\n", b"\n"))
    subprocess.run(
        ["git", "-c", "core.autocrlf=false", "apply", "-p1", str(APP / "immich-ml-3.4.2.patch")],
        cwd=dest,
        check=True,
    )
    shutil.copy(APP / "npu_session.py", dest / "immich_ml" / "sessions" / "npu.py")
    shutil.copy(APP / "npu_charset.txt", dest / "immich_ml" / "sessions" / "npu_charset.txt")
    shutil.copy(APP / "status.py", dest / "immich_ml" / "status.py")
    shutil.copy(APP / "timing.py", dest / "immich_ml" / "timing.py")
    shutil.copy(APP / "fastresize.py", dest / "immich_ml" / "fastresize.py")
    shutil.copy(APP / "decoded.py", dest / "immich_ml" / "decoded.py")
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if compiler:  # no compiler: the library is missing and Pillow resizes (a test says so)
        subprocess.run(
            [compiler, "-O2", "-shared", "-fPIC", "-nostdlib", "-ffreestanding", "-fno-stack-protector",
             str(APP / "fastresize.c"), "-o", str(dest / "immich_ml" / "libfastresize.so")],
            check=True,
        )


def windows_shims() -> None:
    """Immich ML is Linux software; these let its modules import on the PC.  Nothing here runs a model."""
    for name in ("fcntl",):
        sys.modules.setdefault(name, types.ModuleType(name))
    gunicorn, arbiter = types.ModuleType("gunicorn"), types.ModuleType("gunicorn.arbiter")
    arbiter.Arbiter = type("Arbiter", (), {"WORKER_BOOT_ERROR": 3})  # type: ignore[attr-defined]
    workers = types.ModuleType("uvicorn.workers")
    workers.UvicornWorker = type("UvicornWorker", (), {})  # type: ignore[attr-defined]
    sys.modules.update({"gunicorn": gunicorn, "gunicorn.arbiter": arbiter, "uvicorn.workers": workers})
    real = ctypes.CDLL
    ctypes.CDLL = lambda name=None, *a, **k: object() if name is None else real(name, *a, **k)  # type: ignore[assignment]


_tmp = Path(tempfile.mkdtemp(prefix="immich_npu_tree_"))
build_tree(_tmp)
sys.path.insert(0, str(_tmp))
sys.path.insert(0, str(APP))  # fake_npu_server
if sys.platform == "win32":
    windows_shims()
CACHE.mkdir(parents=True, exist_ok=True)
os.environ.update(
    {
        "MACHINE_LEARNING_CACHE_FOLDER": str(CACHE),
        "MACHINE_LEARNING_MODEL_TTL": "0",
        "MACHINE_LEARNING_NPU": "1",
        "MACHINE_LEARNING_NPU_SOCKET": "tcp:127.0.0.1:1",  # nothing there until a fixture points at the fake
        "MACHINE_LEARNING_REQUEST_THREADS": "8",
    }
)

import httpx  # noqa: E402

from fake_npu_server import FakeNpu  # noqa: E402
from immich_ml import main, status  # noqa: E402
from immich_ml.timing import ThreadPoolExecutor  # noqa: E402
from immich_ml.sessions import npu  # noqa: E402


def pytest_sessionfinish(session: object, exitstatus: object) -> None:
    shutil.rmtree(_tmp, ignore_errors=True)


@pytest.fixture(scope="session")
def fake_server():
    with FakeNpu() as server:
        yield server


@pytest.fixture
def fake(fake_server):
    """The fake NPU service, reset, with the client pointed at it."""
    fake_server.mode, fake_server.delay, fake_server.healthy, fake_server.wait_ms = "normal", 0.0, True, 0.0
    fake_server.log.clear()
    fake_server.peak = 0
    npu.client.close()
    npu.client.address, npu.client.timeout_s = fake_server.address, npu.TIMEOUT_S
    npu._health = None
    main.model_cache.clear()
    status.stats = status.Stats()
    yield fake_server
    npu.client.close()


@pytest.fixture
async def http(fake):
    main.thread_pool = ThreadPoolExecutor(8)
    transport = httpx.ASGITransport(app=main.app, client=("192.0.2.50", 40000), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://phone", timeout=120) as client:
        yield client
    main.thread_pool.shutdown()
    main.thread_pool = None


@pytest.fixture(scope="session")
def face_image() -> bytes:
    path = IMAGES / "faces" / "0001.jpg"
    if not path.is_file():
        pytest.skip(f"{path} not found")
    return path.read_bytes()


@pytest.fixture(scope="session")
def text_image() -> bytes:
    path = IMAGES / "text" / "0200.jpg"
    if not path.is_file():
        pytest.skip(f"{path} not found")
    return path.read_bytes()
