"""Real SigLIP2 SO400M text encoder in the NPU block form (Task 6, step 5).

64 tokens are laid out as an 8x8 grid: activation [1,8,8,1152] (token t = row*8+col), dense layers 1x1 convs, attention per head
(same as the visual blocks, T=64).  Host work: tokenisation (Immich) and the token-embedding table lookup (tokens_to_embeds).
In the model: + positional embedding, 27 blocks (open_clip TextTransformer, no causal mask, tanh GELU), then pool_type 'last' = token 63
(picked by a one-hot mask multiply + sum, an exact selection), text_projection; L2 normalisation stays on the host.
pieces: A = pos + blocks 0..8, B = blocks 9..17, C = blocks 18..26 + ln_final + pooling + projection.
LayerNorm: the residual stream has a ~503 channel from block 0 on (254K squared), so blocks >= 1 and ln_final take the variance on (x-m)/4.

CLI: python bench/siglip_text.py build OUT_DIR fp32|fp16 ...   then   chain OUT_DIR variant ...
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import siglip_real as sr  # noqa: E402
from make_siglip_blocks import C, HD, HEADS, _dense  # noqa: E402

WDIR = Path((__import__("os").environ.get("NPU_WORK", "work") + "/siglip_work/tw"))
T, G = 64, 8
SHAPE = [1, G, G, C]
FORM = sr.FORM
TEXT_ALPHA = 0.25


def block_alpha(b):
    return TEXT_ALPHA if b >= 1 else 1.0


def attn(h, w):
    s = float(1 / np.sqrt(HD))
    acc = None
    for hh in range(HEADS):
        def pr(i):
            c0 = i * C + hh * HD
            return tf.reshape(_dense(h, w["qkv_w"][:, c0:c0 + HD], w["qkv_b"][c0:c0 + HD], FORM), [1, T, HD])
        q, k, v = pr(0), pr(1), pr(2)
        a = tf.nn.softmax(tf.matmul(q * s, k, transpose_b=True), axis=-1)
        o = tf.reshape(tf.matmul(a, v), [1, G, G, HD])
        p = tf.nn.conv2d(o, tf.constant(w["proj_w"][hh * HD:(hh + 1) * HD].reshape(1, 1, HD, C)), strides=1, padding="VALID")
        acc = p if acc is None else acc + p
    return acc + tf.constant(w["proj_b"])


def block(x, w, alpha):
    x = x + attn(sr.ln(x, w["ln1_g"], w["ln1_b"], alpha), w)
    h = _dense(sr.ln(x, w["ln2_g"], w["ln2_b"], alpha), w["fc1_w"], w["fc1_b"], FORM)
    return x + _dense(sr.gelu(h, None), w["fc2_w"], w["fc2_b"], FORM)


def _load(b):
    return dict(np.load(WDIR / f"tb_{b:02d}.npz"))


def build_block(b, path, variant):
    w = _load(b)

    @tf.function(input_signature=[tf.TensorSpec(SHAPE, tf.float32, name="x")])
    def f(x):
        return {"y": block(x, w, block_alpha(b))}
    return sr._convert(f, path, variant)


def build_pos(path, variant):  # token embeddings [1,8,8,C] + positional embedding
    t = dict(np.load(WDIR / "ttail.npz"))
    pos = t["pos"].reshape(SHAPE)

    @tf.function(input_signature=[tf.TensorSpec(SHAPE, tf.float32, name="x")])
    def f(x):
        return {"y": x + tf.constant(pos)}
    return sr._convert(f, path, variant)


def build_tail(path, variant):
    t = dict(np.load(WDIR / "ttail.npz"))
    mask = np.zeros(SHAPE[:3] + [1], np.float32)
    mask[0, G - 1, G - 1, 0] = 1.0  # token 63 = last position

    @tf.function(input_signature=[tf.TensorSpec(SHAPE, tf.float32, name="x")])
    def f(x):
        last = tf.reduce_sum(x * tf.constant(mask), axis=[1, 2], keepdims=True)  # [1,1,1,C]
        h = sr.ln(last, t["lnf_g"], t["lnf_b"], TEXT_ALPHA)
        return {"y": _dense(h, t["proj_w"], t["proj_b"], FORM)}
    return sr._convert(f, path, variant)


def piece_files(d, v):
    blk = lambda i: d / f"tblock_{i:02d}_{v}.tflite"
    return {"TA": [d / f"tpos_{v}.tflite"] + [blk(i) for i in range(0, 9)], "TB": [blk(i) for i in range(9, 18)],
            "TC": [blk(i) for i in range(18, 27)] + [d / f"ttail_{v}.tflite"]}


def main(argv):
    cmd, d = argv[0], Path(argv[1])
    d.mkdir(parents=True, exist_ok=True)
    for v in argv[2:] or ["fp32", "fp16"]:
        if cmd == "build":
            jobs = [("tpos", lambda p: build_pos(p, v)), ("ttail", lambda p: build_tail(p, v))] + [("tblock_%02d" % i, (lambda i: lambda p: build_block(i, p, v))(i)) for i in range(27)]
            for name, fn in jobs:
                p = d / f"{name}_{v}.tflite"
                if not p.exists():
                    t0 = time.time(); n = fn(p); print(p.name, n, "%.1fs" % (time.time() - t0), flush=True)
        elif cmd == "chain":
            for k, ps in piece_files(d, v).items():
                out = d / f"piece_{k}_{v}.tflite"
                sr.chain(ps, out)
                print(out.name, out.stat().st_size, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
