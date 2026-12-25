# Agent instructions

Goal: Immich's ML on a Pixel 7 Pro NPU. Ask the owner for `<PHONE_IP>` and SSH access. Never commit addresses, keys, logs or photos.

## Needs

- Pixel 7 Pro, 12 GB RAM, Android 17 (built on `CP3A.261005.002.A1`); other Tensor phones are untested. At least 15 GB free, nothing else heavy running.
- Termux and Termux:Boot (F-Droid). `pkg install openssh clang curl termux-services`, restart Termux, `sshd` (port 8022).
- Root (Magisk `su` for Termux) is needed for the CPU pinning only: `npu_server` on cores 4-7 (`npu_server/start.sh`), the ML service on 6-7 (`run.sh`). Without it both run unpinned, and an import takes about 40% longer per picture.
- PC: Python 3.12, bash (Git Bash works), 16 GB RAM, 40 GB free.
- Immich 3.4.2 with models `ViT-SO400M-16-SigLIP2-384__webli`, `buffalo_l`, `PP-OCRv5_mobile`, OCR max resolution 736. Others get HTTP 500.

## Steps

1. PC: `python -m venv .venv`, activate it, `pip install -r requirements.txt`, `pip install --no-deps onnx2tf==2.6.9` (it pins another numpy), `bash tools/build_all.sh`. Downloads are hash-checked.
   `models.sha256` lists the reference build; different hashes are fine if step 3 passes.
2. Copy: `ssh -p 8022 <PHONE_IP> mkdir -p npu`, then `scp -P 8022 -r work/phone/* <PHONE_IP>:npu/`
3. Phone: `bash ~/npu/deploy.sh`. It must end in `READY`: 17 models on the NPU, each matching the original's output (cosine >= 0.999).
   If the Debian download is gone, set `ROOTFS_URL` and `ROOTFS_SHA256` to the current trixie arm64 build on images.linuxcontainers.org.
4. Keep Termux alive: battery use "Unrestricted", open Termux:Boot once, limit charging if permanently plugged in.
5. Immich, with the owner's OK: Administration -> Settings -> Machine Learning, add `http://<PHONE_IP>:3003` above the existing URL. Keep the old one as backup.
6. Verify: search in Immich; the typed search count on `http://<PHONE_IP>:3003/status` goes up.

Port 3003 has no login: LAN only, never forward it.

## Operate

- `sv status|restart|down|up immich-npu` (NPU program) and `immich-ml` (port 3003). Logs: `$PREFIX/var/log/sv/<name>/current`.
- `npu_server` exits: 1 = wrong or failed NPU result, 2 = model not fully on the NPU, 3 = under 1.2 GB memory left. runit restarts it.
- Undo: remove the URL in Immich, `touch $PREFIX/var/service/{immich-npu,immich-ml}/down`, `sv down` both.
- Check the pinning: `grep Cpus_allowed_list /proc/$(cat $PREFIX/var/service/immich-npu/supervise/pid)/status` says `4-7`. `PIN_MASK=0` turns it off.
- Update an existing install: `deploy.sh` leaves existing services alone, so replace `$PREFIX/var/service/immich-npu/run` by the one in `deploy.sh`, run `server/build.sh` and `install.sh app`, restart both. `npu_session.py` needs the `npu_server` of the same version.
- After an Immich update: port `immich-ml-3.4.2.patch` if ML changed, change the tag and commit in `install.sh`, rerun `install.sh app`.
- Service tests (PC): `IMMICH_REPO=<immich clone with tag v3.4.2>`, then `pytest phone/immich_ml_npu/tests`; needs Immich ML's own dependencies.

## Rules that cost time to learn

- Never let a model fall back to the CPU or skip the known-input check: wrong embeddings would go silently into Immich's database.
- Float models need NNAPI `allow_fp16`, else they run on the CPU. Proof of NPU use: `Replacing N out of N node(s)`.
- The driver stops compiling after about 60 s: split big models (SigLIP2 image: 9+9+9 blocks plus pooling).
- Keep activations `[1,H,W,C]`, dense layers as 1x1 convs, attention one head at a time. Avoid MIN/MAX, rank 5, nearest resize, channel MEAN.
- FP16 LayerNorm overflows on SigLIP2: take the variance of values divided by 16 (text: 4).
- Use FP32 files (FP16 ones need more RAM). Never copy the compile cache between folders; it is rejected.
- INT8 was too inaccurate for faces and OCR.
- Pictures reach `npu_server` as bytes; `norm` in `npu_session.py` must give bit for bit Immich's own numbers (a test checks it).
- Results must stay bit for bit the same when code outside the NPU changes. `fastresize.py` compares the first picture of each size with Pillow and leaves that size to Pillow if a byte differs (a warning in the log).
- Tensors go through a memory file per connection (`_shm` in `npu_server.cc`); without it, over the socket. `MACHINE_LEARNING_NPU_SHM=0` turns it off.
- `decoded.py` shares one opened picture between requests: nothing may change it. `/status` shows how many were reused.
- Compare versions by switching back and forth: under load the NPU itself gets up to 17% slower, so "before, then after" misleads.
- A model's result stays in its own memory until read (`hold`/`release` in `npu_server.cc`): never let it run again before that, or requests get each other's results.
- `/status` milliseconds include waiting. Judge speed by work, or by pictures per minute.
- OCR lines and faces of one request run ahead (`pipelined` in `npu_session.py`), each on its own connection. Inputs may be overwritten once sent, so such a request is never sent twice (`resend=False`): a lost connection fails it.
- `npu_server` puts an input in the model's tensor before its turn only while that model is idle (`precopy`, `slot_*`); a test version that trusts a stale copy must be caught by the stress test.
- Connection threads of `npu_server` run at nice 10: at normal priority, reading one result delayed the next NPU run (2% of an import).
