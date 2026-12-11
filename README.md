# Immich machine learning on a Pixel 7 Pro NPU

Runs [Immich's](https://immich.app) remote machine learning server on a Pixel 7 Pro. Everything executes on the Tensor G2 NPU, dropping total processing time from ~4.7s per photo on an old laptop (Intel Core i5-8350U, limited to 2 threads) down to ~0.7s over Wi-Fi.

What runs on the NPU:
- Smart search (`ViT-SO400M-16-SigLIP2-384__webli`) for both image indexing and text queries
- Face detection and recognition (`buffalo_l`)
- OCR (`PP-OCRv5_mobile`)

## Performance

| Task (end-to-end) | i5-8350U laptop (2 threads) | Pixel NPU (Wi-Fi) | vs. laptop | vs. Pi 4 (est.) |
|---|---|---|---|---|
| Image indexing | 4210 ms | 415–440 ms | ~10x | ~50–100x |
| Faces | 265 ms | 122–129 ms | ~2x | ~10–20x |
| OCR (no text in photo) | 261 ms | 171 ms | ~1.5x | ~8–15x |
| **All three (1 photo)** | **4736 ms** | **714 ms** | **~6.6x** | **~35–65x** |
| Text search query | — | 61–65 ms | — | — |

A few caveats on the numbers:
- **Pi 4 numbers are rough estimates:** I haven't actually benchmarked a Pi 4 here, just assumed it's 5–10x slower than the laptop (roughly 25–50s per photo).
- **Text-heavy images are the bottleneck:** An image with 19 lines of text took 1.5s on the phone. A different text-heavy image took 0.95s on the laptop, so the CPU can actually beat the NPU when there's a lot of text to parse.

The table was measured before the optimizations below.

## Optimizations

Measured on the phone over Wi-Fi with public, text-heavy pictures (half of them mostly menus and signs), so photos with little text gain less. Text, boxes, faces and search results were identical before and after.

| Change | Before | After | Needs root |
|---|---|---|---|
| `npu_server` pinned to CPU cores 4-7, instead of Android's 0-5 | 899 ms per picture in an import, 2014 ms one task at a time | 648 ms, 1191 ms | **yes** |
| OCR lines return the best character per step, not 18,385 scores (up to 12 MB a line) | 634 ms OCR per picture with text | 532 ms | no |
| Pictures go to `npu_server` as bytes, not floats (a quarter of the data) | | about 18 ms less per picture for all three tasks | no |
| Results are read and checked off the thread that feeds the NPU | | not measured on its own | no |

The last two together: 601 to 575 ms per picture in an import, 1270 to 1244 ms one task at a time. That is close to the noise between runs.

A second round, compared by switching between both versions six times (three rounds each, 120 pictures per round):

| Change | Before | After | Needs root |
|---|---|---|---|
| Shared memory between the ML service and `npu_server`, instead of copying through a socket | 22.2 ms around finding text, 13.8 ms around finding faces | 3.5 ms, 1.7 ms | no |
| A JPEG that photo search, faces and OCR all ask for is opened once | three times about 20 ms | once | no |
| Best characters picked with NEON | 2.1 ms for a long line | 0.7 ms | no |
| Pictures shrunk with NEON, same pixels as Pillow | 24 ms for OCR | 16 ms | no |

Together: 645 to 594 ms per picture in an import, 1332 to 1155 ms one task at a time, OCR 672 to 512 ms. The first round ran on a rested phone; without it the import gains 4%, not 8%. The NPU is busy about 90% of an import, so little more can be gained outside it.

A third round, compared the same way (three rounds each, 120 pictures per round):

| Change | Before | After | Needs root |
|---|---|---|---|
| Text lines and faces of one picture go to the NPU without waiting for the answer before (up to 3, `MACHINE_LEARNING_NPU_AHEAD`) | OCR of one picture with text 513 ms | 445 ms | no |
| `npu_server` copies the next input in place before its turn, and its connection threads run at nice 10, so the NPU no longer waits between two runs | NPU busy 96% of an import | 98% | no |
| Typed search goes ahead of the queue (nothing waits more than a second behind it); 9 request threads instead of 4 | typed search during an import: 280-310 ms on average, 970-1200 ms at worst | 200-230 ms, 420-660 ms | no |
| Pictures shrunk with dot-product instructions (`asimddp`), same pixels as Pillow | 4.2 ms for photo search in a loop | 2.9 ms | no |

Together: 641 to 622 ms per picture in an import (94 to 97 pictures a minute), 1196 to 1063 ms one task at a time, faces 182 to 136 ms. The NPU now computes about 98% of an import, so an import only gets faster if the NPU's own work does.

Immich job settings for this phone: Smart Search 2, Face Detection 3, OCR 3 (Administration, Settings, Job Settings). With all three queues running, 1/1/1 already keeps the NPU busy; the higher values matter when one queue runs alone. Higher values gave nothing; double them still worked without errors.

- **Root:** only the pinning uses it, for `npu_server` (cores 4-7) and for the ML service (cores 6-7), through `su` (Magisk) at every start. Without root everything still works, but unpinned and clearly slower.
- **Waiting and work apart:** `/status` splits each time into waiting (for a thread or the NPU) and work. When many photos arrive at once the waiting grows, not the work.
- **Tried, no gain:** grouping requests by task. Changing the model between requests costs nothing measurable (`tools/bench_switch.py`).
- **Tried, slower:** a minimum CPU clock for the ML service (`uclampset`, 50% and 75%). Single OCR and face requests got 15-30% faster, but the NPU slowed down and an import lost about 5%.
- **Tried, worse results:** decoding JPEGs at half size. Photo search stayed as good, but OCR lost a quarter of its text lines and small faces changed, for at most a few ms that an import hides behind the NPU anyway.
- **Tried, too little gain:** faces and text finding on the phone's GPU next to the NPU. 6% faster at first, 1% under sustained load, because photo search takes three quarters of the NPU time and slows down while the GPU works. Text reading does not run on the GPU.

## Accuracy

Tested against the stock CPU models on 200 public photos:

| Metric | Result |
|---|---|
| Faces detected | 478 / 478 |
| Face embedding similarity (median cosine) | 0.99995 |
| Smart search similarity (median cosine) | 0.9998 |
| Identical top search result | 50 / 50 queries |
| OCR (713 lines total) | 575 exact, 70 off by 1 char, 29 different, 39 missed, 38 extra |
| 30-min load test | 8,292 requests, 0 errors |

## How it works

```
Immich -> phone:3003 -> Immich ML 3.4.2 (patched, Debian in proot)
       -> Unix socket -> npu_server (C++, TFLite -> NNAPI -> google-edgetpu)
```

- **Strict NPU-only execution:** Models never fall back to the phone's CPU. If the NPU hangs or errors out, `/ping` fails so Immich cleanly routes requests to the next ML server in your list.
- **Monitoring:** Hit `/status` to see incoming requests from Immich, and how long they waited and worked.

## Versions

| Part | Version |
|---|---|
| Immich server | 3.4.2 (`ghcr.io/immich-app/immich-server:v3.4.2`) |
| ML container on the laptop (comparison baseline) | 3.4.2, CPU (`ghcr.io/immich-app/immich-machine-learning:v3.4.2`) |
| ML service on the phone | Immich ML 3.4.2 from source, patched, in Debian trixie (proot, not Docker) |

Other Immich versions are untested. After an Immich update, the phone's patch may need porting (see [AGENTS.md](AGENTS.md)).

## Setup

Check out [AGENTS.md](AGENTS.md) for setup instructions, or just hand that file to your coding agent. *(Note: I haven't done a clean-slate rebuild and install from scratch yet, so expect some rough edges.)*

## License

AGPL-3.0 (matching Immich). Model weights aren't bundled in this repo and carry their own licenses (note that `buffalo_l` is non-commercial). The NPU runtime setup builds on [Google-Tensor-Chips](https://github.com/qbnasasn/Google-Tensor-Chips).