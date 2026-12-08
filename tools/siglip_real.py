"""Real SigLIP2 SO400M visual weights in the NPU block form (Task 6).

Same form as make_siglip_blocks.BEST (activation [1,24,24,C], dense layers as 1x1 convs, attention per head, per-head
output projection summed) with real weights from siglip_extract_weights.py, plus rewrites that are mathematically identical to
the ONNX graph (the real model has a residual-stream channel of ~2060 from block 10's input on and MLP pre-activations up to 330):

  LN   : from block 10 on, the variance is taken of (x-m)*a (a = 1/16) and multiplied back by 1/a^2, so (x-m)^2 stays < 65504 in
         FP16 (plain LN was 4.4% off on the NPU for such tokens; a = 1/32 underflows for normal tokens; all measured, see report)
  GELU : 0.5(1+tanh z) = sigmoid(2z), so  gelu(x) = x*sigmoid(x*(1.5957691 + 0.0713548*x*x))  (no clip: measured finite on the NPU)
  pool : the attention-pool query is input independent, so q.k_h is one 1x1 conv (W_k,h q_h / sqrt(72)) per head, softmax over
         the 24x24 grid by max/exp/sum, and the value path is applied after the weighted sum (sum_p a_p (W_v x_p + b) = W_v sum_p a_p x_p + b)

pieces:  head   image NHWC [1,384,384,3] -> patch conv 16x16/16 + bias + pos_embed -> [1,24,24,1152]
         block  [1,24,24,1152] -> [1,24,24,1152]            (one per real block, kept separate for RAM, chained by flatbuffer)
         tail   [1,24,24,1152] -> final LN + attention pool -> [1,1,1,1152]  (before the L2 normalisation, which stays on the host)
CLI: python bench/siglip_real.py build OUT_DIR [fp32|fp16 ...]   (builds block_NN_{variant}.tflite, head, tail)
     python bench/siglip_real.py chain OUT_DIR variant           (piece_A/B/C_{variant}.tflite = head+0..8, 9..17, 18..26+tail)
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
import make_siglip_blocks as msb  # noqa: E402
from make_siglip_blocks import C, EPS, HD, HEADS, _attn_perhead, _dense  # noqa: E402

WDIR = Path((__import__("os").environ.get("NPU_WORK", "work") + "/siglip_work/w"))
FORM = msb.Form(dense="conv24", attn="perhead_sum", gelu="tanh", parts="both")
LN_A = 1.0 / 16.0
GELU_CLIP = None   # measured on the NPU: x*sigmoid(u(x)) with x up to +-400 gives no Inf/NaN, so no clip is needed
MASSIVE_FROM = 10  # blocks from this index see the ~2060 residual channel: LN variance is taken on (x-m)/16 there (measured on the NPU)
SHAPE = [1, 24, 24, C]


def ln(x, g, b, alpha=LN_A):
    m = tf.reduce_mean(x, axis=-1, keepdims=True)
    xc = x - m
    if alpha >= 1.0:  # plain LayerNorm
        var = tf.reduce_mean(xc * xc, axis=-1, keepdims=True)
        return xc * tf.math.rsqrt(var + EPS) * tf.constant(g) + tf.constant(b)
    xs = xc * alpha
    var = tf.reduce_mean(xs * xs, axis=-1, keepdims=True) * (1.0 / (alpha * alpha))
    return xc * tf.math.rsqrt(var + EPS) * tf.constant(g) + tf.constant(b)


def gelu(x, clip=GELU_CLIP):
    """x*sigmoid(u(c)).  clip: float -> c = clip(x,-clip,clip) via MINIMUM/MAXIMUM (the NNAPI delegate refuses these on this
    phone), "relu6" -> c = relu6(x+6)-6 = clip(x,-6,6), "scaled" -> no clip, x^2 formed from 0.1x (no overflow below |x| = 2560)."""
    if clip == "relu6":
        c = tf.nn.relu6(x + 6.0) - 6.0
        u = c * (1.5957691216057308 + 0.07135481395 * (c * c))
    elif clip == "scaled":
        t = x * 0.1
        u = x * (1.5957691216057308 + 7.135481395 * (t * t))
    elif clip:
        c = tf.minimum(tf.maximum(x, -clip), clip)
        u = c * (1.5957691216057308 + 0.07135481395 * (c * c))
    else:
        u = x * (1.5957691216057308 + 0.07135481395 * (x * x))
    return x * tf.sigmoid(u)


def block(x, w, alpha=LN_A, clip=GELU_CLIP):
    x = x + _attn_perhead(ln(x, w["ln1_g"], w["ln1_b"], alpha), w, FORM)
    h = _dense(ln(x, w["ln2_g"], w["ln2_b"], alpha), w["fc1_w"], w["fc1_b"], FORM)
    return x + _dense(gelu(h, clip), w["fc2_w"], w["fc2_b"], FORM)


def head(img, h):
    k = tf.constant(h["conv_w"])
    y = tf.nn.conv2d(img, k, strides=16, padding="VALID") + tf.constant(h["conv_b"])
    return y + tf.constant(h["pos"])


def tail(x, t, alpha=LN_A, clip=GELU_CLIP):
    xn = ln(x, t["norm_g"], t["norm_b"], alpha)  # block-26 output carries the big channel
    q = t["latent"].reshape(-1).astype(np.float64) @ t["q_w"].astype(np.float64) + t["q_b"]
    scale = 1.0 / np.sqrt(HD)
    kw, vw = t["kv_w"][:, :C], t["kv_w"][:, C:]
    kb, vb = t["kv_b"][:C], t["kv_b"][C:]
    acc = None
    for hh in range(HEADS):
        s = slice(hh * HD, (hh + 1) * HD)
        ws = (kw[:, s].astype(np.float64) @ q[s]) * scale
        bs = float(kb[s].astype(np.float64) @ q[s]) * scale
        sc = tf.nn.conv2d(xn, tf.constant(ws.astype(np.float32).reshape(1, 1, C, 1)), 1, "VALID") + tf.constant(np.float32(bs))
        e = tf.exp(sc - tf.reduce_max(sc, axis=[1, 2], keepdims=True))
        pooled = tf.reduce_sum(xn * e, axis=[1, 2], keepdims=True) / tf.reduce_sum(e, axis=[1, 2], keepdims=True)  # [1,1,1,C]
        v = tf.nn.conv2d(pooled, tf.constant(vw[:, s].reshape(1, 1, C, HD)), 1, "VALID") + tf.constant(vb[s])
        o = tf.nn.conv2d(v, tf.constant(t["proj_w"][s].reshape(1, 1, HD, C)), 1, "VALID")
        acc = o if acc is None else acc + o
    y = acc + tf.constant(t["proj_b"])
    h = _dense(ln(y, t["pn_g"], t["pn_b"], 1.0), t["fc1_w"], t["fc1_b"], FORM)
    return y + _dense(gelu(h, clip), t["fc2_w"], t["fc2_b"], FORM)


def _convert(fn, path: Path, variant: str):
    cf = fn.get_concrete_function()
    conv = tf.lite.TFLiteConverter.from_concrete_functions([cf], None)
    if variant == "fp16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    elif variant != "fp32":
        raise ValueError(variant)
    data = conv.convert()
    Path(path).write_bytes(data)
    return len(data)


def block_alpha(b: int) -> float:
    return LN_A if b >= MASSIVE_FROM else 1.0


def build_block(b: int, path: Path, variant: str, **kw):
    w = dict(np.load(WDIR / ("blk_%02d.npz" % b)))
    kw.setdefault("alpha", block_alpha(b))

    @tf.function(input_signature=[tf.TensorSpec(SHAPE, tf.float32, name="x")])
    def f(x):
        return {"y": block(x, w, **kw)}
    return _convert(f, path, variant)


def build_head(path: Path, variant: str):
    h = dict(np.load(WDIR / "head.npz"))

    @tf.function(input_signature=[tf.TensorSpec([1, 384, 384, 3], tf.float32, name="x")])
    def f(x):
        return {"y": head(x, h)}
    return _convert(f, path, variant)


def build_tail(path: Path, variant: str, **kw):
    t = dict(np.load(WDIR / "tail.npz"))

    @tf.function(input_signature=[tf.TensorSpec(SHAPE, tf.float32, name="x")])
    def f(x):
        return {"y": tail(x, t, **kw)}
    return _convert(f, path, variant)


# --------------------------------------------------------------------------- chaining of single-input single-output files
def chain(paths, out, in_name=b"x_in", out_name=b"y_out"):
    from tensorflow.lite.tools import flatbuffer_utils as fu
    ms = [fu.read_model(str(p)) for p in paths]
    base = ms[0]
    sg = base.subgraphs[0]
    assert len(sg.inputs) == 1 and len(sg.outputs) == 1
    key = lambda c: (c.builtinCode, c.deprecatedBuiltinCode, c.customCode, c.version)
    codes = {key(c): i for i, c in enumerate(base.operatorCodes)}
    prev_out = int(sg.outputs[0])
    sg.tensors[int(sg.inputs[0])].name = in_name
    for m in ms[1:]:
        s = m.subgraphs[0]
        assert len(s.inputs) == 1 and len(s.outputs) == 1
        cmap = {}
        for i, c in enumerate(m.operatorCodes):
            if key(c) not in codes:
                base.operatorCodes.append(c)
                codes[key(c)] = len(base.operatorCodes) - 1
            cmap[i] = codes[key(c)]
        boff = len(base.buffers)
        base.buffers.extend(m.buffers[1:])
        in_t = int(s.inputs[0])
        tmap = {}
        for i, t in enumerate(s.tensors):
            if i == in_t:
                tmap[i] = prev_out
                continue
            t.buffer = 0 if t.buffer == 0 else boff + t.buffer - 1
            sg.tensors.append(t)
            tmap[i] = len(sg.tensors) - 1
        for op in s.operators:
            op.opcodeIndex = cmap[op.opcodeIndex]
            op.inputs = np.array([tmap[int(i)] if int(i) >= 0 else -1 for i in op.inputs], dtype=np.int32)
            op.outputs = np.array([tmap[int(i)] for i in op.outputs], dtype=np.int32)
            sg.operators.append(op)
        prev_out = tmap[int(s.outputs[0])]
    sg.outputs = np.array([prev_out], dtype=np.int32)
    sg.tensors[prev_out].name = out_name
    base.signatureDefs = []
    fu.write_model(base, str(out))


def piece_files(d: Path, variant: str):
    blk = lambda i: d / f"block_{i:02d}_{variant}.tflite"
    return {"A": [d / f"head_{variant}.tflite"] + [blk(i) for i in range(0, 9)],
            "B": [blk(i) for i in range(9, 18)],
            "C": [blk(i) for i in range(18, 27)],
            "D": [d / f"tail_{variant}.tflite"]}   # 9 blocks + tail in one model is 3459 nodes: NNAPI compile MISSED_DEADLINE (60 s)


def main(argv):
    cmd, d = argv[0], Path(argv[1])
    d.mkdir(parents=True, exist_ok=True)
    variants = argv[2:] or ["fp32", "fp16"]
    if cmd == "build":
        for v in variants:
            for name, fn in [("head", lambda p: build_head(p, v)), ("tail", lambda p: build_tail(p, v))] + \
                    [("block_%02d" % i, (lambda i: lambda p: build_block(i, p, v))(i)) for i in range(27)]:
                p = d / f"{name}_{v}.tflite"
                if p.exists():
                    continue
                t0 = time.time()
                n = fn(p)
                print(p.name, n, "%.1fs" % (time.time() - t0), flush=True)
    elif cmd == "chain":
        for v in variants:
            for k, ps in piece_files(d, v).items():
                out = d / f"piece_{k}_{v}.tflite"
                chain(ps, out)
                print(out.name, out.stat().st_size, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
