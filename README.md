# Immich machine learning on a Pixel 7 Pro NPU

Runs **all** of [Immich](https://immich.app)'s ML (photo search, typed search, faces, OCR) on the Tensor G2 NPU of a spare Pixel 7 Pro, as a normal remote ML server.

**Why:** Immich's best search model takes over 4 s per photo on an old laptop CPU. A phone in a drawer has an NPU that does it in 0.4 s.

## Speedup

| Task, end to end | Old laptop CPU, 2 threads | Pixel 7 Pro NPU, Wi-Fi | vs laptop | vs Raspberry Pi 4 (estimate) |
|---|---|---|---|---|
| Photo search (`ViT-SO400M-16-SigLIP2-384__webli`) | 4210 ms | 415-440 ms | **10x** | **~50-100x** (Pi: 20-40 s) |
| Faces (`buffalo_l`) | 265 ms | 122-129 ms | 2x | ~10-20x |
| OCR, no text (`PP-OCRv5_mobile`) | 261 ms | 171 ms | 1.5x | ~8-15x |
| **Whole photo** (same photo, all three) | 4736 ms | 714 ms | **6.6x** | **~35-65x** (Pi: 25-50 s) |
| Typed search | not measured | 61-65 ms | | |

The Pi was not tested: the estimate assumes a Pi 4 (4x Cortex-A72) is 5-10x slower than the laptop's two threads.
Text-heavy photos are the weak spot: 19 lines took 1.5 s (another text photo took the laptop 0.95 s).

## Accuracy against the original models (200 public photos)

Faces found 478/478. Median cosine: faces 0.99995, photo search 0.9998. Top search result the same for 50/50 queries.
OCR, 713 lines: 575 identical, 70 one character off, 29 different, 39 missed, 38 extra. 30 minutes of load: 8292 requests, 0 errors.

## How

Immich -> phone `:3003` -> Immich's ML service 3.4.2 (patched, Debian in proot) -> Unix socket -> `npu_server` (C++, TFLite -> NNAPI -> `google-edgetpu`).
Nothing falls back to the CPU: if the NPU fails, `/ping` fails and Immich uses its next server. `/status` shows what Immich has sent.

To reproduce it, follow (or give your agent) [AGENTS.md](AGENTS.md).

## License

AGPL-3.0, as Immich. No model weights are included; they have their own licenses (`buffalo_l` is non-commercial). NPU groundwork: [Google-Tensor-Chips](https://github.com/qbnasasn/Google-Tensor-Chips).
