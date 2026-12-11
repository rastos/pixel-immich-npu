"""Runs of one request sent without waiting for the answer before: order, errors, bounds, timing, same results as one by one."""

from __future__ import annotations

import asyncio
import random
import threading
import time

import numpy as np
import pytest

from immich_ml import main, status, timing
from immich_ml.schemas import ModelTask, ModelType, Shape
from immich_ml.sessions import npu

from test_service import entries, predict


def textual():
    return npu.NpuSession("ViT-SO400M-16-SigLIP2-384__webli", (ModelType.TEXTUAL, ModelTask.SEARCH)).for_shape(Shape(1))


def tokens(i: int):
    return np.full((1, 64), i + 1, np.int32)


def jobs(graph, n):
    for i in range(n):
        yield graph, {"text": tokens(i)}, i


def one_by_one(graph, n):
    return [graph.run(None, {"text": tokens(i)})[0] for i in range(n)]


@pytest.fixture
def jittery(fake, monkeypatch):
    """Every run takes a time that depends on its input, so answers finish out of order."""
    real = fake._run

    def slow(model, tensors):
        if model == "clip_textual":
            time.sleep(random.Random(int(tensors[0][0, 0])).random() * 0.03)
        return real(model, tensors)

    monkeypatch.setattr(fake, "_run", slow)


class TestOrder:
    def test_answers_come_in_the_order_sent_whatever_the_order_they_finish_in(self, jittery):
        graph = textual()
        want = one_by_one(graph, 30)
        got = list(npu.pipelined(jobs(graph, 30), ahead=4))
        assert [tag for tag, _ in got] == list(range(30))
        assert all(np.array_equal(a[0], b) for (_, a), b in zip(got, want))

    def test_no_more_than_the_bound_are_on_their_way(self, jittery, fake):
        graph = textual()
        fake.peak = base = fake.in_flight
        list(npu.pipelined(jobs(graph, 40), ahead=3))
        assert 2 <= fake.peak - base <= 3
        fake.peak = base
        list(npu.pipelined(jobs(graph, 10), ahead=1))
        assert fake.peak - base == 1

    def test_many_lines(self, jittery):
        graph = textual()
        got = list(npu.pipelined(jobs(graph, 300), ahead=5))
        assert [tag for tag, _ in got] == list(range(300))
        assert np.array_equal(got[299][1][0], graph.run(None, {"text": tokens(299)})[0])

    def test_none_and_one(self, fake):
        graph = textual()
        assert list(npu.pipelined(iter(()), ahead=3)) == []
        (tag, out), = npu.pipelined(jobs(graph, 1), ahead=3)
        assert len(fake.log) == 1 and tag == 0 and np.array_equal(out[0], one_by_one(graph, 1)[0])

    def test_the_input_buffer_may_be_reused_at_once(self, jittery):
        graph, buffer = textual(), np.zeros((1, 64), np.int32)

        def reusing():
            for i in range(20):
                buffer[:] = i + 1
                yield graph, {"text": buffer}, i

        got = list(npu.pipelined(reusing(), ahead=4))
        assert all(np.array_equal(out[0], want) for (_, out), want in zip(got, one_by_one(graph, 20)))


class TestFailure:
    def test_an_error_in_the_middle_fails_the_request_at_that_run_and_leaves_no_wrong_answer_behind(self, fake, monkeypatch):
        graph = textual()
        real = fake._run

        def bad(model, tensors):
            if model == "clip_textual" and int(tensors[0][0, 0]) == 7:
                raise ValueError("fake refusal")
            time.sleep(0.01)
            return real(model, tensors)

        monkeypatch.setattr(fake, "_run", bad)
        seen = []
        with pytest.raises(npu.NpuError, match="fake refusal"):
            for tag, _ in npu.pipelined(jobs(graph, 20), ahead=4):
                seen.append(tag)
        assert seen == list(range(6))
        monkeypatch.setattr(fake, "_run", real)
        for i in range(12):  # connections that had runs on their way must not give the next request their old answers
            assert np.array_equal(graph.run(None, {"text": tokens(i + 30)})[0], one_by_one(graph, 31 + i)[-1])

    def test_a_consumer_that_stops_drops_what_is_on_its_way(self, jittery):
        graph = textual()
        stream = npu.pipelined(jobs(graph, 20), ahead=4)
        assert next(stream)[0] == 0
        stream.close()
        for i in range(12):
            assert np.array_equal(graph.run(None, {"text": tokens(i)})[0], one_by_one(graph, i + 1)[-1])
        assert not npu.client._idle or all(c.sock.fileno() >= 0 for c in npu.client._idle)

    def test_a_consumer_that_raises_drops_what_is_on_its_way(self, jittery):
        graph = textual()
        with pytest.raises(RuntimeError):
            for tag, _ in npu.pipelined(jobs(graph, 20), ahead=4):
                raise RuntimeError("decoding failed")
        assert np.array_equal(graph.run(None, {"text": tokens(3)})[0], one_by_one(graph, 4)[-1])

    def test_a_service_that_hangs_ends_in_the_timeout_for_every_run_on_its_way(self, fake):
        graph, fake.mode = textual(), "hang"
        npu.client.timeout_s = 0.5
        start = time.monotonic()
        with pytest.raises(npu.NpuError, match="did not answer"):
            list(npu.pipelined(jobs(graph, 6), ahead=3))
        assert time.monotonic() - start < 2

    def test_a_run_lost_after_sending_is_never_sent_again_from_a_buffer_that_may_have_changed(self, fake, monkeypatch):
        graph = textual()
        for resend, sends in ((False, 1), (True, 2)):
            run = graph.start(None, {"text": tokens(1)}, resend=resend)
            run.sent.reused = True  # as if the connection came from the pool
            sent, receive = [], npu.client._receive
            real_send = npu.Pending._send
            monkeypatch.setattr(npu.Pending, "_send", lambda self, d: (sent.append(1), real_send(self, d))[1])

            def lost_once(conn, deadline, first=[True]):
                if first[0]:
                    first[0] = False
                    raise npu._StaleConnection
                return receive(conn, deadline)

            monkeypatch.setattr(npu.client, "_receive", lost_once)
            if resend:
                run.result()  # a plain call may send its own unchanged inputs once more
            else:
                with pytest.raises(npu.NpuError, match="closed the connection"):
                    run.result()
            assert 1 + len(sent) == sends
            monkeypatch.undo()

    def test_a_service_that_restarted_is_found_by_the_runs_on_the_old_connections(self, fake):
        from fake_npu_server import FakeNpu

        graph, mine = textual(), FakeNpu().start()
        npu.client.address = mine.address
        list(npu.pipelined(jobs(graph, 6), ahead=3))  # pool holds connections now
        mine.stop()
        with pytest.raises(npu.NpuError, match="NPU"):
            list(npu.pipelined(jobs(graph, 6), ahead=3))


class TestRequests:
    async def test_the_same_text_and_faces_one_run_at_a_time_as_ahead(self, http, fake, text_image, face_image, monkeypatch):
        got, peak = {}, {}
        for ahead in (1, 4):
            monkeypatch.setattr(npu, "AHEAD", ahead)
            monkeypatch.setattr(npu.pipelined, "__defaults__", (ahead,))
            main.model_cache.clear()
            fake.peak = base = fake.in_flight  # runs that hang in an earlier test are still counted
            got[ahead] = [(await predict(http, entries(what), image)).json() for what, image in (("ocr", text_image), ("faces", face_image))]
            peak[ahead] = fake.peak - base
        assert peak[1] == 1 and peak[4] > 1
        assert got[1][0]["ocr"] == got[4][0]["ocr"] and got[1][0]["ocr"]["text"]
        assert got[1][1]["facial-recognition"] == got[4][1]["facial-recognition"] and got[1][1]["facial-recognition"]

    async def test_one_thread_for_everything_does_not_deadlock(self, http, fake, text_image, face_image):
        main.thread_pool.shutdown()
        main.thread_pool = timing.ThreadPoolExecutor(1)  # a run on its way needs no thread of the pool
        answers = await asyncio.wait_for(
            asyncio.gather(*(predict(http, entries(w), i) for w, i in (("ocr", text_image), ("faces", face_image)) * 3)), 120
        )
        assert all(a.status_code == 200 for a in answers)

    async def test_all_threads_busy_with_many_lines(self, http, fake, text_image):
        main.thread_pool.shutdown()
        main.thread_pool = timing.ThreadPoolExecutor(3)
        answers = await asyncio.wait_for(asyncio.gather(*(predict(http, entries("ocr"), text_image) for _ in range(12))), 120)
        assert {a.status_code for a in answers} == {200} and len({a.text for a in answers}) == 1

    async def test_a_request_that_is_cancelled_leaves_the_service_usable(self, http, fake, text_image):
        fake.delay = 0.05
        task = asyncio.ensure_future(predict(http, entries("ocr"), text_image))
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        fake.delay = 0.0
        await asyncio.sleep(1.5)  # the thread finishes its work, as it does in the service
        for _ in range(3):
            assert (await predict(http, entries("ocr"), text_image)).status_code == 200

    async def test_an_error_in_one_line_fails_the_request(self, http, fake, text_image, monkeypatch):
        real, count = fake._run, [0]

        def bad(model, tensors):
            if model.startswith("ocr_rec"):
                count[0] += 1
                if count[0] == 2:
                    raise ValueError("fake refusal")
            return real(model, tensors)

        monkeypatch.setattr(fake, "_run", bad)
        response = await predict(http, entries("ocr"), text_image)
        assert response.status_code == 500 and "fake refusal" in response.json()["detail"]
        monkeypatch.setattr(fake, "_run", real)
        assert (await predict(http, entries("ocr"), text_image)).status_code == 200


class TestTiming:
    def test_runs_one_after_the_other_count_as_before(self):
        split = timing.Split()
        timing.current.set(split)
        timing.add_job(1000.0, 30.0, 10.0)  # queued at 1000, waited 30, ran 10
        timing.add_job(1040.0, 5.0, 10.0)
        assert split.wait_ms == pytest.approx(35) and split.npu_ms == pytest.approx(20)

    def test_runs_waiting_side_by_side_are_counted_once(self):
        split = timing.Split()
        timing.current.set(split)
        for k in range(3):  # all queued at 1000 behind someone else's run, then run one after the other
            timing.add_job(1000.0, 50.0 + 10 * k, 10.0)
        assert split.wait_ms == pytest.approx(50) and split.npu_ms == pytest.approx(30)

    def test_a_wait_behind_ones_own_run_is_not_a_wait(self):
        split = timing.Split()
        timing.current.set(split)
        timing.add_job(1000.0, 0.0, 10.0)
        timing.add_job(1001.0, 9.0, 10.0)  # queued behind the first, which is the request's own work
        assert split.wait_ms == pytest.approx(0) and split.npu_ms == pytest.approx(20)

    def test_an_answer_without_a_clock_counts_alone_and_pool_waits_are_added(self):
        split = timing.Split()
        timing.current.set(split)
        timing.add(wait_ms=40)
        timing.add_job(None, 7.0, 3.0)
        timing.add_job(None, 7.0, 3.0)
        assert split.wait_ms == pytest.approx(54) and split.npu_ms == pytest.approx(6)

    async def test_wait_and_work_still_add_up_to_the_time_of_a_request_with_many_runs(self, http, fake, text_image):
        fake.delay = 0.02
        await predict(http, entries("ocr"), text_image)
        data = (await http.get("/status.json")).json()
        last = data["recent"][0]
        assert abs(last["wait_ms"] + last["work_ms"] - last["ms"]) < 0.3 and last["work_ms"] > 0
