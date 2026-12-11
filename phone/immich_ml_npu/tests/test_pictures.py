"""
The faster resize (fastresize.py, fastresize.c) gives Pillow's pixels, and each JPEG is opened once (decoded.py).
"""

from __future__ import annotations

import asyncio
import io
import logging
import random
import time

import numpy as np
import pytest
from PIL import Image

from immich_ml import decoded, fastresize, main, status
from immich_ml.sessions import npu

from conftest import IMAGES
from test_service import entries, jpeg, predict

R = Image.Resampling
FILTERS = (R.BICUBIC, R.BILINEAR, R.LANCZOS)


def pillow(img: Image.Image, width: int, height: int, resample: R) -> np.ndarray:
    return np.asarray(img.resize((width, height), resample=resample))


def fast(img: Image.Image, width: int, height: int, resample: R) -> np.ndarray | None:
    return fastresize._fast(img, width, height, resample)


needs_lib = pytest.mark.skipif(fastresize._lib is None, reason="no C compiler on this machine: Pillow resizes")


def pictures(limit: int = 12) -> list[Image.Image]:
    paths = sorted((IMAGES / "text").glob("*.jpg"))[: limit // 2] + sorted((IMAGES / "faces").glob("*.jpg"))[: limit // 2]
    if not paths:
        pytest.skip("no public pictures")
    return [Image.open(path).convert("RGB") for path in paths]


@needs_lib
class TestSamePixels:
    def test_the_public_pictures_at_the_sizes_the_models_use(self):
        for img in pictures(24):
            assert np.array_equal(fast(img, 384, 384, R.BICUBIC), pillow(img, 384, 384, R.BICUBIC))
            ratio = min(736 / min(img.size), 1.0)
            size = tuple(max(round(side * ratio / 32) * 32, 32) for side in img.size)
            assert np.array_equal(fast(img, *size, R.LANCZOS), pillow(img, *size, R.LANCZOS))

    @pytest.mark.parametrize("kind", ["noise", "checker", "extremes"])
    def test_random_sizes_noise_and_extreme_pictures(self, kind):
        rng = random.Random(kind)
        pairs = 0
        for i in range(120):
            sw, sh = rng.choice([1, 2, 3, 5, 16, 40, 100, 333, 640, 1000, 1440]), rng.choice([1, 2, 3, 7, 16, 100, 300, 720, 1080])
            sw, sh = max(1, sw + rng.randint(-1, 1)), max(1, sh + rng.randint(-1, 1))
            gen = np.random.default_rng(i)
            if kind == "noise":
                data = gen.integers(0, 256, (sh, sw, 3), dtype=np.uint8)
            elif kind == "checker":
                data = np.repeat((np.add.outer(np.arange(sh), np.arange(sw)) % 2 * 255).astype(np.uint8)[..., None], 3, 2)
            else:
                data = gen.choice(np.array([0, 255], np.uint8), (sh, sw, 3))
            img = Image.fromarray(data)
            ow, oh = rng.choice([1, 2, 5, 32, 100, 384, 736, 1500, sw]), rng.choice([1, 3, 7, 32, 100, 384, 736, 1500, sh])
            match rng.randint(0, 3):
                case 1:
                    ow = sw  # one side unchanged
                case 2:
                    oh = sh
                case 3:
                    ow, oh = max(1, sw // rng.randint(2, 9)), max(1, sh // rng.randint(2, 9))  # shrinking
            for resample in FILTERS:
                if (ow, oh) == img.size:
                    continue
                got = fast(img, ow, oh, resample)
                assert got is not None and np.array_equal(got, pillow(img, ow, oh, resample)), (img.size, ow, oh, resample)
                pairs += 1
        assert pairs >= 300

    def test_both_orders_of_the_passes(self):
        img = Image.fromarray(np.random.default_rng(1).integers(0, 256, (900, 300, 3), dtype=np.uint8))
        for size in ((100, 10), (400, 10), (100, 600)):  # height first, height first, width first
            for resample in FILTERS:
                assert np.array_equal(fast(img, *size, resample), pillow(img, *size, resample))


class TestDotProductCoefficients:
    @pytest.mark.parametrize("resample", FILTERS)
    @pytest.mark.parametrize("sizes", [(1440, 384), (1000, 736), (333, 100), (100, 99), (50, 400), (2000, 3)])
    def test_the_three_bytes_give_back_the_coefficients(self, sizes, resample):
        axis = fastresize.Axis(*sizes, resample)
        planes = fastresize._planes(axis.kk, axis.bounds)
        assert planes is not None
        plane, bias, groups = planes
        for x, (start, n) in enumerate(axis.bounds):
            assert (axis.kk[x, n:] == 0).all()
            if n < 4:
                assert not plane[x].any()
                continue
            got = np.zeros(n, dtype=np.int64)
            for g in range((n + 3) // 4):
                first = min(4 * g, n - 4)
                k0, k1, k2 = (plane[x, g, i].astype(np.int64) for i in range(3))
                got[first : first + 4] += k0 + 256 * k1 + 65536 * k2
            assert (got == axis.kk[x, :n]).all()
        assert (bias.astype(np.int64) == ((1 << 21) + 128 * axis.kk.astype(np.int64).sum(axis=1) + 2**31) % 2**32 - 2**31).all()

    @needs_lib
    def test_the_same_pixels_with_and_without_the_dot_product_code(self, monkeypatch):
        img = Image.fromarray(np.random.default_rng(3).integers(0, 256, (700, 900, 3), dtype=np.uint8))
        for size in ((384, 384), (300, 50), (900, 100), (1200, 800)):
            for resample in FILTERS:
                monkeypatch.setattr(fastresize, "DOTPROD", True)
                fastresize._axes.clear()
                with_dot = fast(img, *size, resample)
                monkeypatch.setattr(fastresize, "DOTPROD", False)
                fastresize._axes.clear()
                assert np.array_equal(fast(img, *size, resample), with_dot)
                assert np.array_equal(with_dot, pillow(img, *size, resample))
        fastresize._axes.clear()


class TestSafetyNet:
    def test_the_result_is_always_pillows(self):
        for img in pictures(4):
            assert np.array_equal(fastresize.resize(img, 384, 384, R.BICUBIC), pillow(img, 384, 384, R.BICUBIC))

    def test_a_missing_library_means_pillow(self, monkeypatch):
        monkeypatch.setattr(fastresize, "_lib", None)
        fastresize._checked.clear()
        img = pictures(2)[0]
        assert np.array_equal(fastresize.resize(img, 384, 384, R.BICUBIC), pillow(img, 384, 384, R.BICUBIC))

    def test_one_wrong_byte_means_pillow_for_that_size_and_one_warning(self, monkeypatch, caplog):
        img = pictures(2)[0]
        real = fastresize._fast

        def wrong(*args):
            out = real(*args)
            if out is not None:
                out = out.copy()
                out[0, 0, 0] ^= 1
            return out

        monkeypatch.setattr(fastresize, "_fast", wrong)
        fastresize._checked.clear()
        expected = pillow(img, 384, 384, R.BICUBIC)
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                assert np.array_equal(fastresize.resize(img, 384, 384, R.BICUBIC), expected)
        if fastresize._lib is not None:
            assert sum("differs from Pillow" in r.message for r in caplog.records) == 1
            assert fastresize._checked[(*img.size, 384, 384, R.BICUBIC)] is False


class TestOpenOnce:
    @pytest.fixture(autouse=True)
    def clean(self):
        decoded.entries.clear()
        status.stats = status.Stats()
        yield
        decoded.entries.clear()

    async def test_requests_that_arrive_together_wait_for_one_opening(self):
        calls = []

        async def opener():
            calls.append(1)
            await asyncio.sleep(0.05)
            return Image.new("RGB", (4, 4))

        key = b"same"
        pics = await asyncio.gather(*(decoded.open_once(key, opener) for _ in range(2)))
        assert len(calls) == 1 and pics[0] is pics[1]
        assert (status.stats.opened, status.stats.reused) == (1, 1)

    async def test_the_third_use_drops_it(self):
        calls = []

        async def opener():
            calls.append(1)
            return Image.new("RGB", (4, 4))

        for _ in range(3):
            await decoded.open_once(b"k", opener)
        assert len(calls) == 1 and not decoded.entries
        await decoded.open_once(b"k", opener)
        assert len(calls) == 2

    async def test_a_different_picture_is_never_taken_for_the_same(self):
        async def opener_a():
            return Image.new("RGB", (4, 4), "red")

        async def opener_b():
            return Image.new("RGB", (4, 4), "blue")

        a = await decoded.open_once(b"a" * 1000 + b"1", opener_a)
        b = await decoded.open_once(b"a" * 1000 + b"2", opener_b)
        assert a.getpixel((0, 0)) == (255, 0, 0) and b.getpixel((0, 0)) == (0, 0, 255)

    async def test_an_error_is_not_kept_and_every_waiter_gets_it(self):
        calls = []

        async def broken():
            calls.append(1)
            await asyncio.sleep(0.02)
            raise ValueError("not a picture")

        results = await asyncio.gather(*(decoded.open_once(b"x", broken) for _ in range(2)), return_exceptions=True)
        assert all(isinstance(r, ValueError) for r in results) and len(calls) == 1 and not decoded.entries
        with pytest.raises(ValueError):
            await decoded.open_once(b"x", broken)
        assert len(calls) == 2

    async def test_the_oldest_goes_first_when_it_is_too_much(self, monkeypatch):
        monkeypatch.setattr(decoded, "MAX_BYTES", 3 * 100 * 100 * 4)

        async def opener():
            return Image.new("RGB", (100, 100))

        for key in (b"1", b"2", b"3", b"4"):
            await decoded.open_once(key, opener)
            await asyncio.sleep(0)
        assert list(decoded.entries) == [b"2", b"3", b"4"] or list(decoded.entries) == [b"3", b"4"]
        assert b"1" not in decoded.entries

    async def test_an_idle_picture_is_dropped(self, monkeypatch):
        monkeypatch.setattr(decoded, "IDLE_S", 0.05)

        async def opener():
            return Image.new("RGB", (4, 4))

        await decoded.open_once(b"k", opener)
        assert decoded.entries
        await asyncio.sleep(0.15)
        assert not decoded.entries

    async def test_waiting_for_another_opening_counts_as_waiting(self, http, fake, face_image):
        decode = main.decode_pil
        main.decode_pil = lambda data: (time.sleep(0.2), decode(data))[1]
        try:
            await asyncio.gather(predict(http, entries("visual"), face_image), predict(http, entries("faces"), face_image))
        finally:
            main.decode_pil = decode
        recent = (await http.get("/status.json")).json()["recent"]
        assert max(r["wait_ms"] for r in recent) >= 150 and min(r["wait_ms"] for r in recent) < 100

    async def test_status_says_how_many_pictures_were_opened_and_reused(self, http, fake, face_image, text_image):
        for what in ("visual", "faces", "ocr"):
            assert (await predict(http, entries(what), face_image)).status_code == 200
        await predict(http, entries("visual"), text_image)
        data = (await http.get("/status.json")).json()
        assert data["pictures"] == {"opened": 2, "reused": 2}
        assert "2 opened, 2 reused" in (await http.get("/status")).text

    async def test_the_three_tasks_share_one_picture_and_leave_it_unchanged(self, http, fake, face_image):
        shared = []
        real = main.run_inference

        async def spy(payload, entries_):
            shared.append((payload, np.asarray(payload).copy()))
            return await real(payload, entries_)

        main.run_inference = spy
        try:
            results = await asyncio.gather(*(predict(http, entries(w), face_image) for w in ("visual", "faces", "ocr")))
        finally:
            main.run_inference = real
        assert all(r.status_code == 200 for r in results)
        assert shared[0][0] is shared[1][0] is shared[2][0]
        assert np.array_equal(np.asarray(shared[0][0]), shared[0][1])
        assert status.stats.opened == 1 and status.stats.reused == 2


class TestSameModelInputs:
    async def test_the_arrays_handed_to_the_session_are_the_same_with_and_without_the_new_code(
        self, http, fake, monkeypatch
    ):
        got: list = []
        real = fake._run
        monkeypatch.setattr(fake, "_run", lambda model, tensors: got.append((model, [t.copy() for t in tensors])) or real(model, tensors))
        photos = [jpeg(img) for img in pictures(12)]
        runs = []
        for new in (True, False):
            got.clear()
            decoded.entries.clear()
            fastresize._checked.clear()
            if not new:
                monkeypatch.setattr(fastresize, "_lib", None)
                monkeypatch.setattr(decoded, "USES", 1)  # every request opens its own picture
            for photo in photos:
                for what in ("visual", "faces", "ocr"):
                    assert (await predict(http, entries(what), photo)).status_code == 200
            runs.append(sorted(got, key=lambda item: (item[0], item[1][0].tobytes())))
        assert len(runs[0]) == len(runs[1]) >= 36
        for (model_a, a), (model_b, b) in zip(*runs):
            assert model_a == model_b and all(x.dtype == y.dtype and np.array_equal(x, y) for x, y in zip(a, b)), model_a
