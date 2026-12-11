"""
Tests of the phone service against fake_npu_server.py.  Each of the plan's Review Focus cases has tests here:
  1 the NPU service dies mid-request           -> TestNpuFailures
  2 no way to fall back to ONNX                 -> TestNoFallback
  3 two requests at once                        -> TestConcurrency
  4 odd photos                                  -> TestOddPhotos
  5 a different model configured in Immich      -> TestWrongModel
plus the protocol and layouts, /ping, the response format, and the status page.
"""

from __future__ import annotations

import asyncio
import io
import json
import time
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from immich_ml import main, status, timing
from immich_ml.models.base import InferenceModel
from immich_ml.schemas import ModelFormat, ModelTask, ModelType, Shape
from immich_ml.sessions import npu

CLIP = "ViT-SO400M-16-SigLIP2-384__webli"
LIVE = json.loads((Path(__file__).parent / "live_structure.json").read_text())["shape"]


# -- helpers -----------------------------------------------------------------------------------------------------


def jpeg(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "JPEG")
    return out.getvalue()


def png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def entries(*parts: str) -> str:
    wanted = {
        "visual": {"clip": {"visual": {"modelName": CLIP}}},
        "textual": {"clip": {"textual": {"modelName": CLIP}}},
        "faces": {
            "facial-recognition": {
                "detection": {"modelName": "buffalo_l", "options": {"minScore": 0.7}},
                "recognition": {"modelName": "buffalo_l"},
            }
        },
        "ocr": {
            "ocr": {
                "detection": {"modelName": "PP-OCRv5_mobile", "options": {"maxResolution": 736, "minScore": 0.5}},
                "recognition": {"modelName": "PP-OCRv5_mobile", "options": {"minScore": 0.9}},
            }
        },
    }
    merged: dict = {}
    for part in parts:
        merged.update(wanted[part])
    return json.dumps(merged)


async def predict(http, what: str | dict, image: bytes | None = None, text: str | None = None):
    data = {"entries": what if isinstance(what, str) else json.dumps(what)}
    if text is not None:
        data["text"] = text
    files = {"image": ("photo", image, "application/octet-stream")} if image is not None else None
    return await http.post("/predict", data=data, files=files)


def structure(value):
    """The shape of a response: keys, types, and what a list holds; an empty list holds anything."""
    if isinstance(value, dict):
        return {key: structure(item) for key, item in value.items()}
    if isinstance(value, list):
        return ["list", structure(value[0]) if value else None]
    return "str" if isinstance(value, str) else type(value).__name__


def live(value):  # live_structure.json spells lists "list[N]" and strings "str(N)"
    if isinstance(value, dict):
        return {key: live(item) for key, item in value.items() if key != "inner"}
    if isinstance(value, list):
        return ["list", live(value[1]) if len(value) > 1 else None]
    return "str" if value.startswith("str(") else value


def same_structure(actual, expected) -> bool:
    if expected is None or actual is None:
        return True
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            same_structure(actual[k], expected[k]) for k in expected
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and same_structure(actual[1], expected[1])
    return actual == expected


@pytest.fixture(autouse=True)
def clip_files(fake):
    """The SigLIP2 configuration and tokenizer, fetched on first use; skips the test only when offline."""
    pass


# -- protocol and layouts ------------------------------------------------------------------------------------------


class TestProtocol:
    async def test_layouts_and_models(self, http, fake, face_image, text_image):
        photo = jpeg(Image.new("RGB", (500, 400), (90, 120, 150)))
        assert (await predict(http, entries("visual"), photo)).status_code == 200
        assert (await predict(http, entries("textual"), text="a dog on a beach")).status_code == 200
        assert (await predict(http, entries("faces"), face_image)).status_code == 200
        assert (await predict(http, entries("ocr"), text_image)).status_code == 200
        seen = {model: shapes for model, shapes in fake.log}
        assert seen["clip_visual"] == [[1, 384, 384, 3]]
        assert seen["clip_textual"] == [[1, 64]]
        assert seen["face_det"] == [[1, 640, 640, 3]]
        assert seen["face_rec"] == [[1, 112, 112, 3]]
        det = [m for m in seen if m.startswith("ocr_det_")]
        assert det and all(seen[m][0][0] == 1 and seen[m][0][3] == 3 for m in det)
        rec = [m for m in seen if m.startswith("ocr_rec_")]
        assert rec and all(seen[m][0][:2] == [1, 48] and seen[m][0][2] == int(m.split("_")[-1]) for m in rec)

    async def test_a_line_reads_the_same_from_the_small_answer_as_from_the_logits(self, http, fake, text_image, monkeypatch):
        small = (await predict(http, entries("ocr"), text_image)).json()["ocr"]
        assert small["text"]
        from immich_ml.models.ocr import ctc

        def logits_start(self, names, feed, resend=True):  # what the service did before: every logit, decoded here
            arrays = npu.client.run(self.spec.model, [self._layout(next(iter(feed.values())))], None, self.spec.norm)
            return types.SimpleNamespace(result=lambda: arrays, cancel=lambda: None)

        real = npu.NpuGraph.start
        monkeypatch.setattr(
            npu.NpuGraph, "start", lambda self, *a, **k: (logits_start if self.spec.reduce else real)(self, *a, **k)
        )
        monkeypatch.setitem(ctc.GREEDY, "ctc_indices", ctc.logits)
        main.model_cache.clear()
        large = (await predict(http, entries("ocr"), text_image)).json()["ocr"]
        assert small["text"] == large["text"] and small["box"] == large["box"]
        assert np.allclose(small["textScore"], large["textScore"], atol=1e-4)

    def test_characters_that_do_not_exist_are_refused(self, fake, monkeypatch):
        graph = npu.NpuSession("PP-OCRv5_mobile", (ModelType.RECOGNITION, ModelTask.OCR)).for_shape(Shape(1, width=224))
        feed = {"input": np.zeros((1, 3, 48, 224), np.float32)}
        for index, share in ((npu.OCR_CLASSES, 0.5), (-1, 0.5), (5, 1.5)):
            answer = [np.full((1, 28), index, np.int32), np.full((1, 28), share, np.float32)]
            monkeypatch.setattr(npu.Pending, "arrays", lambda self, model: answer)
            with pytest.raises(npu.NpuError):
                graph.run(None, feed)

    def test_the_default_timeout_is_15_seconds(self):
        assert npu.TIMEOUT_S == 15 and npu.NpuClient().timeout_s == 15

    def test_unsupported_tensors_are_refused_before_they_leave(self, fake):
        graph = npu.NpuSession("buffalo_l", (ModelType.RECOGNITION, ModelTask.FACIAL_RECOGNITION)).for_shape(Shape(1))
        with pytest.raises(npu.NpuError, match="takes a"):
            graph.run(None, {"input": np.zeros((1, 3, 100, 100), np.float32)})
        with pytest.raises(npu.NpuError, match="float32|f32"):
            graph.run(None, {"input": np.zeros((1, 3, 112, 112), np.float64)})
        assert fake.log == []

    def test_a_fixed_text_canvas_is_edge_padded_and_other_graphs_keep_black(self, tmp_path):
        from immich_ml.models.ocr.detection import TextDetector

        photo = Image.fromarray((np.random.default_rng(1).random((300, 600, 3)) * 255).astype(np.uint8))
        for edge in (True, False):
            session = npu.NpuSession("PP-OCRv5_mobile", (ModelType.DETECTION, ModelTask.OCR))
            detector = TextDetector(
                "PP-OCRv5_mobile", cache_dir=tmp_path, model_format=ModelFormat.NPU, session=session
            )
            for canvas in npu.OCR_DET_CANVASES:
                session.for_shape(Shape(1, *canvas)).edge_pad = edge
            _, out, (h, w) = detector._transform(photo, 736)
            assert out.dtype == np.uint8 and out.shape[1:3] in npu.OCR_DET_CANVASES and out.shape[1:3] != (h, w)
            rows, cols = out[0, h:, :w], out[0, :, w:]
            assert (rows == (out[0, h - 1 : h, :w] if edge else 0)).all()
            assert (cols == (out[0, :, w - 1 : w] if edge else 0)).all()

    async def test_bytes_become_the_numbers_immich_makes_itself(self, http, fake, face_image, text_image, monkeypatch):
        """Every picture model gets bit for bit what Immich would feed ONNX Runtime."""
        square = jpeg(Image.fromarray((np.random.default_rng(5).random((736, 736, 3)) * 255).astype(np.uint8)))
        got: list = []
        real = fake._run
        monkeypatch.setattr(fake, "_run", lambda model, tensors: got.append((model, tensors)) or real(model, tensors))
        runs = []
        for raw in (True, False):  # False: Immich makes the numbers, npu_session only turns the layout
            got.clear()
            if not raw:
                monkeypatch.setattr(npu.NpuGraph, "normalizes_input", False)
            for what, image in (("visual", face_image), ("faces", face_image), ("ocr", square)):
                assert (await predict(http, entries(what), image)).status_code == 200
            from immich_ml.models.ocr.recognition import TextRecognizer

            boxes = {"boxes": np.array([[[50, 50], [300, 60], [300, 95], [50, 85]], [[80, 200], [700, 200], [700, 230], [80, 230]]], np.float32),
                     "scores": np.ones(2, np.float32)}
            reader = TextRecognizer("PP-OCRv5_mobile", model_format=ModelFormat.NPU,
                                    session=npu.NpuSession("PP-OCRv5_mobile", (ModelType.RECOGNITION, ModelTask.OCR)))
            reader.widths, reader.loaded = npu.OCR_REC_WIDTHS, True
            from immich_ml.schemas import TextRecognitionOptions

            reader._predict(Image.open(io.BytesIO(text_image)).convert("RGB"), boxes, TextRecognitionOptions())
            runs.append(sorted(got, key=lambda g: (g[0], g[1][0].tobytes())))  # lines go to the service side by side
        assert [m for m, _ in runs[0]] == [m for m, _ in runs[1]]
        assert {m.rstrip("0123456789x") for m, _ in runs[0]} == {"clip_visual", "face_det", "face_rec", "ocr_det_", "ocr_rec_"}
        for (model, (a,)), (_, (b,)) in zip(*runs):
            assert a.dtype == b.dtype == np.float32 and np.array_equal(a, b), model

    async def test_searchs_pixel_numbers_are_those_of_its_model(self, http, fake):
        await predict(http, entries("visual"), jpeg(Image.new("RGB", (50, 50))))
        cfg = json.loads(next(Path(main.settings.cache_folder).rglob("preprocess_cfg.json")).read_text())
        assert cfg["mean"] == [0.5] * 3 and cfg["std"] == [0.5] * 3 and npu._HALF_255 == {"div": 255, "mul": 2.0, "sub": 1.0}


# -- /ping, / and the response format ------------------------------------------------------------------------------


class TestEndpoints:
    async def test_root_is_immichs_own_answer(self, http):
        response = await http.get("/")
        assert response.status_code == 200 and response.json() == {"message": "Immich ML"}

    async def test_ping_is_pong_only_when_the_npu_is_ready(self, http, fake):
        assert (await http.get("/ping")).text == "pong"
        fake.healthy = False
        npu._health = None
        response = await http.get("/ping")
        assert response.status_code == 503 and "ocr_rec_1280 is not loaded" in response.text

    async def test_ping_is_503_when_nothing_listens(self, http, fake):
        npu.client.address = "tcp:127.0.0.1:1"
        npu._health = None
        response = await http.get("/ping")
        assert response.status_code == 503 and "not running" in response.text

    async def test_ping_asks_the_npu_at_most_every_5_seconds(self, http, fake):
        for _ in range(5):
            assert (await http.get("/ping")).status_code == 200
        assert [m for m, _ in fake.log].count("_health") == 1
        npu._health = npu.Health(True, "", time.monotonic() - 6)
        assert (await http.get("/ping")).status_code == 200
        assert [m for m, _ in fake.log].count("_health") == 2

    async def test_ping_after_an_outage_recovers(self, http, fake):
        fake.healthy = False
        npu._health = None
        assert (await http.get("/ping")).status_code == 503
        fake.healthy = True
        npu._health = npu.Health(False, "x", time.monotonic() - 6)
        assert (await http.get("/ping")).status_code == 200

    async def test_response_structure_is_the_live_containers(self, http, face_image, text_image):
        photo = jpeg(Image.new("RGB", (500, 400), (90, 120, 150)))
        clip_text = (await predict(http, entries("textual"), text="a dog")).json()
        clip_image = (await predict(http, entries("visual"), photo)).json()
        faces = (await predict(http, entries("faces"), face_image)).json()
        ocr = (await predict(http, entries("ocr"), text_image)).json()
        assert same_structure(structure(clip_text), live(LIVE["clip_text"]))
        assert same_structure(structure(faces), live(LIVE["faces"]))
        assert same_structure(structure(ocr), live(LIVE["ocr"]))
        assert set(clip_image) == {"clip", "imageHeight", "imageWidth"}
        embedding = json.loads(clip_text["clip"])
        assert len(embedding) == 1152 and abs(np.linalg.norm(embedding) - 1) < 1e-4
        assert faces["facial-recognition"] and len(json.loads(faces["facial-recognition"][0]["embedding"])) == 512
        assert ocr["ocr"]["text"] and len(ocr["ocr"]["box"]) == 8 * len(ocr["ocr"]["text"])
        assert (clip_image["imageHeight"], clip_image["imageWidth"]) == (400, 500)


# -- 1. the NPU service dies -------------------------------------------------------------------------------------


class TestNpuFailures:
    @pytest.mark.parametrize("mode", ["die", "empty", "nan", "truncate", "refuse"])
    async def test_a_broken_answer_is_an_error_and_never_an_embedding(self, http, fake, mode):
        fake.mode = mode
        start = time.monotonic()
        response = await predict(http, entries("textual"), text="a dog")
        assert response.status_code == 500 and "clip" not in response.json()
        assert "detail" in response.json() and time.monotonic() - start < 5

    async def test_a_service_that_dies_between_requests_is_found_on_the_next(self, http, fake):
        from fake_npu_server import FakeNpu

        mine = FakeNpu().start()
        npu.client.address = mine.address
        assert (await predict(http, entries("textual"), text="a dog")).status_code == 200  # leaves a pooled connection
        mine.stop()  # also closes that connection, as a dead service would
        start = time.monotonic()
        response = await predict(http, entries("textual"), text="a dog")
        assert response.status_code == 500 and "NPU" in response.json()["detail"] and time.monotonic() - start < 5

    async def test_a_service_that_restarted_is_used_again_without_a_stale_connection_failing_the_request(
        self, http, fake
    ):
        assert (await predict(http, entries("textual"), text="a dog")).status_code == 200
        for conn in list(fake._conns):  # the service restarted: its old connections are gone, a new one listens
            conn.close()
        assert (await predict(http, entries("textual"), text="a dog")).status_code == 200

    async def test_a_service_that_never_answers_gets_an_error_within_the_timeout(self, http, fake):
        fake.mode = "hang"
        npu.client.timeout_s = 1.5
        start = time.monotonic()
        response = await predict(http, entries("textual"), text="a dog")
        elapsed = time.monotonic() - start
        assert response.status_code == 500 and "within 1.5 s" in response.json()["detail"] and 1.4 < elapsed < 4

    @pytest.mark.slow
    async def test_with_the_real_timeout_the_error_comes_within_15_seconds(self, http, fake):
        fake.mode = "hang"
        start = time.monotonic()
        response = await predict(http, entries("textual"), text="a dog")
        elapsed = time.monotonic() - start
        assert response.status_code == 500 and 14.5 < elapsed < 16.5

    async def test_the_service_recovers_when_the_npu_comes_back(self, http, fake):
        fake.mode = "die"
        assert (await predict(http, entries("textual"), text="a dog")).status_code == 500
        fake.mode = "normal"
        assert (await predict(http, entries("textual"), text="a dog")).status_code == 200


# -- 2. no ONNX fallback -------------------------------------------------------------------------------------------


class TestNoFallback:
    async def test_a_missing_socket_is_a_500_and_the_model_stays_on_the_npu(self, http, fake, monkeypatch):
        import socket

        class Missing(socket.socket):
            def connect(self, address):  # what a socket that is not there raises
                raise FileNotFoundError(2, "No such file or directory")

        monkeypatch.setattr(npu.socket, "socket", Missing)
        npu.client.close()
        built = []
        monkeypatch.setattr("immich_ml.models.base.OrtSession", lambda *a, **k: built.append(a) or 1 / 0)
        response = await predict(http, entries("textual"), text="a dog")
        assert response.status_code == 500 and "not running" in response.json()["detail"]
        assert built == []
        model = next(iter(main.model_cache._models.values()))
        assert model.model_format == ModelFormat.NPU

    async def test_every_model_format_default_is_npu(self, tmp_path):
        from immich_ml.models.clip.textual import OpenClipTextualEncoder
        from immich_ml.models.facial_recognition.detection import FaceDetector
        from immich_ml.models.ocr.recognition import TextRecognizer

        for model in (OpenClipTextualEncoder(CLIP), FaceDetector("buffalo_l"), TextRecognizer("PP-OCRv5_mobile")):
            assert model.model_format == ModelFormat.NPU

    async def test_attempt_does_not_turn_to_onnx_on_file_not_found(self, fake):
        model = InferenceModel.__subclasses__()  # noqa: F841  (just to have imported the module)
        from immich_ml.models.clip.textual import OpenClipTextualEncoder

        model = OpenClipTextualEncoder(CLIP)
        calls = []

        def broken():
            calls.append(model.model_format)
            raise FileNotFoundError("x")

        with pytest.raises(FileNotFoundError):
            await main.attempt(model, broken, ())
        assert calls == [ModelFormat.NPU] and model.model_format == ModelFormat.NPU

    async def test_clear_cache_never_removes_anything_for_the_npu(self, tmp_path):
        from immich_ml.models.facial_recognition.detection import FaceDetector

        keep = tmp_path / "keep.txt"
        keep.write_text("x")
        FaceDetector("buffalo_l", cache_dir=tmp_path).clear_cache()
        assert keep.exists()


# -- 3. two requests at once ---------------------------------------------------------------------------------------


class TestConcurrency:
    async def test_simultaneous_requests_each_get_their_own_answer(self, http, fake):
        words = [f"query number {i}" for i in range(12)]
        alone = [(await predict(http, entries("textual"), text=w)).json()["clip"] for w in words]
        assert len(set(alone)) == len(words)  # the fake answers differently for each text
        fake.delay, fake.peak = 0.15, 0
        together = await asyncio.gather(*(predict(http, entries("textual"), text=w) for w in words))
        assert [r.json()["clip"] for r in together] == alone
        assert fake.peak > 1  # they did overlap at the NPU service

    async def test_mixed_tasks_at_once(self, http, fake, face_image, text_image):
        photo = jpeg(Image.new("RGB", (640, 480), (10, 200, 90)))
        fake.delay = 0.05
        jobs = [
            predict(http, entries("faces"), face_image),
            predict(http, entries("ocr"), text_image),
            predict(http, entries("visual"), photo),
            predict(http, entries("textual"), text="beach"),
        ] * 3
        results = await asyncio.gather(*jobs)
        assert all(r.status_code == 200 for r in results)
        for i in range(4):  # the same request, three times, three equal answers
            assert results[i].json() == results[i + 4].json() == results[i + 8].json()

    async def test_one_failing_request_does_not_poison_the_others(self, http, fake):
        fake.delay = 0.1
        good = [predict(http, entries("textual"), text=f"t{i}") for i in range(4)]
        bad = predict(http, {"clip": {"textual": {"modelName": "ViT-B-32__openai"}}}, text="x")
        results = await asyncio.gather(*good, bad)
        assert [r.status_code for r in results] == [200, 200, 200, 200, 500]


# -- 4. odd photos -------------------------------------------------------------------------------------------------


class TestOddPhotos:
    @pytest.fixture
    def odd(self):
        rng = np.random.default_rng(7)
        gradient = np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (480, 1))
        transparent = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
        transparent.paste((255, 0, 0, 255), (50, 50, 150, 120))
        return {
            "grayscale": jpeg(Image.fromarray(gradient, "L")),
            "grayscale_png": png(Image.fromarray(gradient, "L")),
            "transparent": png(transparent),
            "one_pixel_wide": png(Image.fromarray(rng.integers(0, 255, (300, 1, 3), dtype=np.uint8))),
            "one_pixel_tall": png(Image.fromarray(rng.integers(0, 255, (1, 300, 3), dtype=np.uint8))),
            "tiny": png(Image.new("RGB", (8, 8), (1, 2, 3))),
            "panorama": jpeg(Image.fromarray(np.tile(rng.integers(0, 255, (500, 64, 3), dtype=np.uint8), (1, 250, 1)))),
            "nothing": jpeg(Image.new("RGB", (640, 480), (128, 128, 128))),
        }

    @pytest.mark.parametrize("name", ["grayscale", "grayscale_png", "transparent", "panorama", "nothing", "tiny"])
    async def test_every_task_answers(self, http, odd, name):
        for task in ("visual", "faces", "ocr"):
            response = await predict(http, entries(task), odd[name])
            assert response.status_code == 200, (name, task, response.text[:200])
            body = response.json()
            assert body["imageWidth"] > 0 and body["imageHeight"] > 0

    @pytest.mark.parametrize("name", ["one_pixel_wide", "one_pixel_tall"])
    async def test_one_pixel_images_are_answered_or_refused_but_never_hang_or_break_the_service(self, http, odd, name):
        for task in ("visual", "faces", "ocr"):
            response = await asyncio.wait_for(predict(http, entries(task), odd[name]), 30)
            assert response.status_code == 200  # Immich answers these with empty results, as it does without the NPU
        assert (await http.get("/ping")).status_code == 200  # still alive

    async def test_no_faces_and_no_text(self, http, odd):
        faces = (await predict(http, entries("faces"), odd["nothing"])).json()
        ocr = (await predict(http, entries("ocr"), odd["nothing"])).json()
        assert faces["facial-recognition"] == []
        assert ocr["ocr"] == {"box": [], "text": [], "boxScore": [], "textScore": []}
        assert same_structure(structure(ocr), live(LIVE["ocr"]))

    async def test_the_panorama_goes_to_a_canvas_the_npu_has(self, http, fake, odd):
        assert (await predict(http, entries("ocr"), odd["panorama"])).status_code == 200
        names = {m for m, _ in fake.log if m.startswith("ocr_det_")}
        assert names and names <= {f"ocr_det_{h}x{w}" for h, w in npu.OCR_DET_CANVASES}

    async def test_an_image_that_is_not_an_image(self, http):
        response = await predict(http, entries("visual"), b"this is not a picture")
        assert response.status_code >= 400
        assert (await http.get("/ping")).status_code == 200


# -- 5. a different model configured in Immich ---------------------------------------------------------------------


class TestWrongModel:
    @pytest.mark.parametrize(
        "request_",
        [
            {"clip": {"visual": {"modelName": "ViT-B-32__openai"}}},
            {"clip": {"textual": {"modelName": "ViT-L-16-SigLIP2-384__webli"}}},
            {"facial-recognition": {"detection": {"modelName": "buffalo_s"}, "recognition": {"modelName": "buffalo_s"}}},
            {"facial-recognition": {"detection": {"modelName": "antelopev2"}}},
            {"ocr": {"detection": {"modelName": "PP-OCRv5_server"}, "recognition": {"modelName": "PP-OCRv5_server"}}},
            {"ocr": {"detection": {"modelName": "CH__PP-OCRv5_mobile"}, "recognition": {"modelName": "CH__PP-OCRv5_mobile"}}},
        ],
    )
    async def test_a_clear_500_and_nothing_from_another_model(self, http, fake, request_):
        photo = jpeg(Image.new("RGB", (300, 300), (50, 60, 70)))
        is_text = "textual" in json.dumps(request_)
        response = await predict(http, request_, None if is_text else photo, "a dog" if is_text else None)
        assert response.status_code == 500
        detail = response.json()["detail"]
        assert "is not available" in detail and "supported" in detail
        assert not any(model != "_health" for model, _ in fake.log)  # not one tensor went to the NPU

    async def test_the_supported_names_work_with_and_without_the_immich_app_prefix(self, http):
        for name in (CLIP, f"immich-app/{CLIP}"):
            body = {"clip": {"textual": {"modelName": name}}}
            assert (await predict(http, body, text="a dog")).status_code == 200

    async def test_a_model_that_is_nowhere_in_immich_stays_a_422(self, http):
        response = await predict(http, {"clip": {"textual": {"modelName": "no-such-model"}}}, text="x")
        assert response.status_code == 422


# -- the status page -----------------------------------------------------------------------------------------------


class TestStatus:
    async def test_counts_per_task_and_the_last_requests(self, http, fake, face_image, text_image):
        photo = jpeg(Image.new("RGB", (300, 300), (50, 60, 70)))
        await predict(http, entries("visual"), photo)
        await predict(http, entries("textual"), text="a")
        await predict(http, entries("textual"), text="b")
        await predict(http, entries("faces"), face_image)
        await predict(http, entries("ocr"), text_image)
        await predict(http, entries("ocr", "faces"), text_image)  # one request, two tasks
        await http.get("/ping")
        await http.get("/")
        data = (await http.get("/status.json")).json()
        tasks = data["tasks"]
        assert (tasks["photo search"]["requests"], tasks["typed search"]["requests"]) == (1, 2)
        assert (tasks["faces"]["requests"], tasks["OCR"]["requests"]) == (2, 2)
        assert all(t["requests_today"] == t["requests"] and t["errors"] == 0 for t in tasks.values())
        assert tasks["typed search"]["last_ms"] is not None and tasks["typed search"]["avg_ms"] is not None
        assert data["npu"] == {"ready": True, "text": "ready", "reason": ""}
        recent = data["recent"]
        assert len(recent) == 6 and recent[0]["task"] == "faces+OCR" or recent[0]["task"] == "OCR+faces"
        assert {r["ip"] for r in recent} == {"192.0.2.50"} and all(r["ok"] for r in recent)  # /ping not counted
        assert data["last_request_seconds_ago"] < 30

    async def test_errors_are_counted(self, http, fake):
        fake.mode = "die"
        await predict(http, entries("textual"), text="a")
        await predict(http, {"clip": {"textual": {"modelName": "ViT-B-32__openai"}}}, text="a")
        data = (await http.get("/status.json")).json()
        assert data["tasks"]["typed search"]["errors"] == 2 and data["tasks"]["typed search"]["avg_ms"] is None
        assert [r["ok"] for r in data["recent"]] == [False, False]
        assert all(r["error"].startswith("HTTP 500") for r in data["recent"])

    async def test_waiting_for_the_npu_is_told_apart_from_work(self, http, fake):
        fake.delay, fake.wait_ms = 0.1, 80.0
        await predict(http, entries("textual"), text="a")
        data = (await http.get("/status.json")).json()
        task, last = data["tasks"]["typed search"], data["recent"][0]
        assert 80 <= last["wait_ms"] < 100 and last["work_ms"] >= 15
        assert abs(last["wait_ms"] + last["work_ms"] - last["ms"]) < 0.3
        assert abs(task["avg_wait_ms"] + task["avg_work_ms"] - task["avg_ms"]) < 0.3

    async def test_waiting_for_a_thread_counts_as_waiting(self, http, fake):
        await predict(http, entries("textual"), text="warm up")
        status.stats = status.Stats()
        main.thread_pool.shutdown()
        main.thread_pool = timing.ThreadPoolExecutor(1)
        fake.delay = 0.1
        await asyncio.gather(*(predict(http, entries("textual"), text=f"t{i}") for i in range(4)))
        recent = (await http.get("/status.json")).json()["recent"]
        waits = sorted(r["wait_ms"] for r in recent)
        assert waits[0] < 60 and waits[3] > 240  # one thread: the last one waits for the other three
        assert all(r["work_ms"] < 200 for r in recent)

    async def test_only_the_last_20_are_kept(self, http):
        for i in range(25):
            await predict(http, entries("textual"), text=f"q{i}")
        data = (await http.get("/status.json")).json()
        assert len(data["recent"]) == 20 and data["tasks"]["typed search"]["requests"] == 25

    async def test_the_page_is_plain_html_that_refreshes_every_5_seconds(self, http, fake):
        await predict(http, entries("textual"), text="a")
        response = await http.get("/status")
        page = response.text
        assert response.status_code == 200 and response.headers["content-type"].startswith("text/html")
        assert '<meta http-equiv="refresh" content="5">' in page and 'name="viewport"' in page
        assert "ready" in page and "typed search" in page and "192.0.2.50" in page
        for external in ("http://", "https://", "<script", "<link", "src="):
            assert external not in page

    async def test_the_page_shows_when_the_npu_is_not_ready(self, http, fake):
        fake.healthy = False
        page = (await http.get("/status")).text
        assert "not ready" in page and "ocr_rec_1280 is not loaded" in page
        assert (await http.get("/status.json")).json()["npu"]["ready"] is False

    async def test_nothing_private_reaches_the_page_or_the_json(self, http, fake, face_image, text_image):
        secret = "zebra-secret-9f3a-query"
        await predict(http, entries("textual"), text=secret)
        ocr = (await predict(http, entries("ocr"), text_image)).json()["ocr"]
        faces = (await predict(http, entries("faces"), face_image)).json()["facial-recognition"]
        clip = (await predict(http, entries("textual"), text="another private query")).json()["clip"]
        page, data = (await http.get("/status")).text, (await http.get("/status.json")).text
        for shown in (page, data):
            assert secret not in shown and "another private query" not in shown
            assert clip[:60] not in shown and faces[0]["embedding"][:60] not in shown
            for word in ocr["text"]:
                if len(word) > 5:
                    assert word not in shown
        assert set(json.loads(data)) == {
            "npu", "now", "started", "last_request", "last_request_seconds_ago", "pictures", "tasks", "recent",
        }

    def test_a_day_that_ends_resets_today(self, monkeypatch):
        stats = status.Stats()
        monkeypatch.setattr(status, "_day", lambda moment: "2026-12-08")
        stats.record(["OCR"], 0.1, True, "1.2.3.4")
        stats.record(["OCR"], 0.1, False, "1.2.3.4", "x")
        monkeypatch.setattr(status, "_day", lambda moment: "2026-12-09")
        assert stats.snapshot()["tasks"]["OCR"]["requests_today"] == 0
        stats.record(["OCR"], 0.1, True, "1.2.3.4")
        snapshot = stats.snapshot()["tasks"]["OCR"]
        assert (snapshot["requests"], snapshot["requests_today"], snapshot["errors"], snapshot["errors_today"]) == (3, 1, 1, 0)
