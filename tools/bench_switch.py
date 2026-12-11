"""Does changing the model between requests cost time on the phone, and does grouping requests by task help?

  uv run --no-project --with pillow python tools/bench_switch.py http://<PHONE_IP>:3003

One command, about 5 minutes.  Talks to the ML port only, with generated pictures; writes nothing to Immich, only adds to
the counters on /status.  Stops by itself if the phone is not ready, is busy, or gives an error.  The last lines are
the verdict; exit 0 = valid result, 1 = not valid (the reason is printed).
  Part 1: one request at a time, random order: each task's time after the same task and after a different one.
  Part 2: 60 pictures x 3 tasks, 4 requests at once: mixed order against groups of 5 per task (mixed, grouped, grouped, mixed).
"""
import http.client, io, json, random, statistics as st, sys, threading, time
from urllib.parse import urlparse

from PIL import Image, ImageDraw, ImageFont

CLIP, FACE, OCR = "ViT-SO400M-16-SigLIP2-384__webli", "buffalo_l", "PP-OCRv5_mobile"
ENTRIES = {
    "search": {"clip": {"visual": {"modelName": CLIP}}},
    "typed": {"clip": {"textual": {"modelName": CLIP}}},
    "faces": {"facial-recognition": {"detection": {"modelName": FACE, "options": {"minScore": 0.7}},
                                     "recognition": {"modelName": FACE}}},
    "ocr": {"ocr": {"detection": {"modelName": OCR, "options": {"minScore": 0.5, "maxResolution": 736}},
                    "recognition": {"modelName": OCR, "options": {"minScore": 0.8}}}},
}
WORDS = ["harbour", "window", "seven", "market", "yellow", "station", "paper", "garden", "silver", "bridge"]
SINGLE, PICTURES, GROUP, AT_ONCE = 480, 60, 5, 4
sent, count_lock = 0, threading.Lock()


def stop(reason):
    print(f"\nNOT VALID: {reason}", flush=True)
    sys.exit(1)


def picture(seed, lines):
    rnd, img = random.Random(seed), Image.effect_noise((1440, 1080), 20).convert("RGB")
    draw, font = ImageDraw.Draw(img), ImageFont.load_default(44)
    for i in range(lines):
        y = 90 + i * 150
        draw.rectangle((80, y - 10, 1000, y + 70), fill="white")
        draw.text((100, y), " ".join(rnd.sample(WORDS, 4)), fill="black", font=font)
    out = io.BytesIO()
    img.save(out, "JPEG", quality=80)
    return out.getvalue()


def send(host, task, image):
    """Milliseconds from the first byte sent to the last byte received, and the answer."""
    global sent
    mark, parts = "benchboundary", [("entries", "", json.dumps(ENTRIES[task]).encode())]
    parts.append(("text", "", b"a yellow boat in the harbour") if task == "typed" else ("image", '; filename="p.jpg"', image))
    data = b"".join(f'--{mark}\r\nContent-Disposition: form-data; name="{n}"{x}\r\n\r\n'.encode() + d + b"\r\n" for n, x, d in parts)
    conn = http.client.HTTPConnection(host, timeout=60)
    conn.connect()
    started = time.perf_counter()
    conn.request("POST", "/predict", data + f"--{mark}--\r\n".encode(), {"Content-Type": f"multipart/form-data; boundary={mark}"})
    reply = conn.getresponse()
    answer = reply.read()
    ms = (time.perf_counter() - started) * 1000
    conn.close()
    if reply.status != 200:
        raise RuntimeError(f"{task}: HTTP {reply.status} {answer[:200]!r}")
    with count_lock:
        sent += 1
    return ms, json.loads(answer)


def status(host):
    conn = http.client.HTTPConnection(host, timeout=10)
    conn.request("GET", "/status.json")
    return json.loads(conn.getresponse().read())


def total(state):
    return sum(t["requests"] for t in state["tasks"].values())


def switch(host):
    rnd, image = random.Random(3), picture(1, 3)
    lines = len(send(host, "ocr", image)[1]["ocr"]["text"])
    if not lines:
        stop("OCR read no text in the test picture, so reading lines would not be tested")
    for task in ENTRIES:
        send(host, task, image)
    previous, seen = "ocr", {(t, same): [] for t in ENTRIES for same in (True, False)}
    for _ in range(SINGLE):
        task = previous if rnd.random() < 0.5 else rnd.choice([t for t in ENTRIES if t != previous])
        seen[task, task == previous].append(send(host, task, image)[0])
        previous = task
    print(f"\nPart 1: one at a time ({lines} text lines per picture), median ms\n{'task':8}{'same before':>13}{'other before':>14}{'extra':>8}   95% range of extra")
    extra = {}
    for task in ENTRIES:
        same, other = seen[task, True], seen[task, False]
        draws = sorted(st.median(rnd.choices(other, k=len(other))) - st.median(rnd.choices(same, k=len(same))) for _ in range(2000))
        extra[task] = (st.median(other) - st.median(same), draws[50], draws[1949])
        print(f"{task:8}{st.median(same):13.0f}{st.median(other):14.0f}{extra[task][0]:+8.1f}   {draws[50]:+.1f} to {draws[1949]:+.1f}", flush=True)
    return extra


def run(host, order, pictures):
    todo, lock, times, errors = list(order), threading.Lock(), [], []

    def work():
        while not errors:
            with lock:
                if not todo:
                    return
                task, i = todo.pop(0)
            try:
                times.append(send(host, task, pictures[i])[0])
            except Exception as e:
                errors.append(e)

    threads, started = [threading.Thread(target=work) for _ in range(AT_ONCE)], time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return (time.perf_counter() - started) / len(pictures) * 1000, st.mean(times)


def batch(host):
    pictures, tasks = [picture(i, i % 4) for i in range(PICTURES)], ("search", "faces", "ocr")
    mixed = [(t, i) for i in range(PICTURES) for t in tasks]
    grouped = [(t, i) for g in range(0, PICTURES, GROUP) for t in tasks for i in range(g, min(g + GROUP, PICTURES))]
    print(f"\nPart 2: {AT_ONCE} requests at once\n{'order':13}{'ms per picture':>15}{'mean request ms':>17}")
    result = {"mixed": [], "grouped": []}
    for name in ("mixed", "grouped", "grouped", "mixed"):
        wall, mean = run(host, mixed if name == "mixed" else grouped, pictures)
        result[name].append(wall)
        print(f"{name:13}{wall:15.0f}{mean:17.0f}", flush=True)
    return result


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    host = urlparse(sys.argv[1]).netloc
    try:
        before = status(host)
        if not before["npu"]["ready"]:
            stop(f"the NPU is not ready: {before['npu']['reason']}")
        ago = before["last_request_seconds_ago"]
        if ago is not None and ago < 120:
            stop(f"the phone is busy (last request {ago} s ago); try again when it has been idle for 2 minutes")
        extra, result = switch(host), batch(host)
        others = total(status(host)) - total(before) - sent
    except (OSError, RuntimeError, KeyError, ValueError, http.client.HTTPException) as e:
        stop(f"{type(e).__name__}: {e}")
    if others:
        stop(f"{others} requests from elsewhere arrived during the test; run it again")
    gain = (1 - st.mean(result["grouped"]) / st.mean(result["mixed"])) * 100
    clear = max(result["grouped"]) < min(result["mixed"])  # both grouped runs beat both mixed runs
    costly = [f"{t} {d:+.0f} ms" for t, (d, low, _) in extra.items() if low > 0 and d >= 2]
    print("\nVERDICT")
    print("  Model switch: " + (f"extra time after a different task: {', '.join(costly)}" if costly else "no measurable delay"))
    print(f"  Grouping by {GROUP}: {gain:+.1f}% time saved per picture -> "
          + ("WORTH IT" if gain >= 5 and clear else "NOT WORTH IT (needs at least 5% and both grouped runs faster)"))


if __name__ == "__main__":
    main()
