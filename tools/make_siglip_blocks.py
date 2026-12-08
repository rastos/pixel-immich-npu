"""Build SigLIP2 SO400M vision-block stand-ins (real shapes, random weights) as TFLite files.

Real model (immich-app/ViT-SO400M-16-SigLIP2-384__webli, visual/model.onnx graph): 27 pre-norm blocks,
width 1152, 16 heads x 72, 576 tokens (384/16 = 24x24), qkv 1152->3456, proj 1152->1152, MLP 1152->4304->1152
with tanh-GELU, LayerNorm eps 1e-6, MAP attention-pool head (excluded here), patch-embed conv 16x16 (excluded).

One block, `x:[1,576,1152] -> x + attn(LN1(x)) -> + mlp(LN2(.))`, in several mathematically equivalent forms:

  dense  : fc3d   x stays [1,576,1152], matmul with a 2-D weight (what the ONNX graph does)
           fc2d   x reshaped to [576,1152] once, every dense is a 2-D FULLY_CONNECTED
           conv   x is [1,1,576,1152] NHWC, every dense is a 1x1 CONV_2D
           conv24 x is [1,24,24,1152] NHWC (the real 24x24 patch grid), every dense is a 1x1 CONV_2D
  attn   : perhead / perhead_sum  per-head convs + batch-1 BATCH_MATMUL (the form that compiles on the NPU)
           faithful  qkv in one dense, 5-D reshape/transpose, unstack (exactly the ONNX graph)
           qkv3      q, k, v as three dense layers (column slices of the same qkv weight), heads as a batch dim
                     of a 3-D BATCH_MATMUL
  gelu   : tanh  the 9 elementwise ops of the ONNX graph;  sig  x*sigmoid(2z) (exactly the same function,
           since 0.5*(1+tanh z) = sigmoid(2 z));  none = identity (timing probe only, not equivalent)
  ln     : LayerNorm from mean / sub / mul / rsqrt (TFLite has no LayerNorm op)

Weights are random and identical for every form (seeded per block), scaled 1/sqrt(fan_in) so activations stay O(1)
and FP16 does not overflow.  Speed does not depend on weight values.

Usage (library):  from make_siglip_blocks import build_tflite
CLI:               python bench/make_siglip_blocks.py [OUT_DIR]   (builds the Task 4 deliverable files)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

T, C, HEADS, HD, MLP = 576, 1152, 16, 72, 4304
EPS = 1e-6
OUT = Path((__import__("os").environ.get("NPU_WORK", "work") + "/models"))


# --------------------------------------------------------------------------- weights
def make_weights(n_blocks: int, seed: int = 0) -> list[dict]:
    ws = []
    for b in range(n_blocks):
        r = np.random.default_rng(1000 * seed + b)
        f = lambda shape, fan: r.normal(0, 1 / np.sqrt(fan), shape).astype(np.float32)
        ws.append(dict(
            ln1_g=(1 + 0.1 * r.normal(size=C)).astype(np.float32), ln1_b=(0.1 * r.normal(size=C)).astype(np.float32),
            qkv_w=f((C, 3 * C), C), qkv_b=(0.1 * r.normal(size=3 * C)).astype(np.float32),
            proj_w=f((C, C), C), proj_b=(0.1 * r.normal(size=C)).astype(np.float32),
            ln2_g=(1 + 0.1 * r.normal(size=C)).astype(np.float32), ln2_b=(0.1 * r.normal(size=C)).astype(np.float32),
            fc1_w=f((C, MLP), C), fc1_b=(0.1 * r.normal(size=MLP)).astype(np.float32),
            fc2_w=f((MLP, C), MLP), fc2_b=(0.1 * r.normal(size=C)).astype(np.float32),
        ))
    return ws


def make_input(seed: int = 123) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 1, (1, T, C)).astype(np.float32)


# --------------------------------------------------------------------------- numpy reference (the ONNX graph)
def _ln_np(x, g, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + EPS) * g + b


def _gelu_np(x):
    return 0.5 * x * (1 + np.tanh(0.7978845834732056 * (x + 0.044715 * x ** 3)))


def reference_np(ws: list[dict], x: np.ndarray, parts: str = "both") -> np.ndarray:
    """float64 numpy implementation of the ONNX block graph (independent of TensorFlow)."""
    x = x.astype(np.float64)
    for w in ws:
        w = {k: v.astype(np.float64) for k, v in w.items()}
        if parts in ("both", "attn"):
            h = _ln_np(x, w["ln1_g"], w["ln1_b"])
            qkv = (h @ w["qkv_w"] + w["qkv_b"]).reshape(1, T, 3, HEADS, HD).transpose(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]  # [1,16,576,72]
            s = 1 / np.sqrt(HD)
            a = (q * np.sqrt(s)) @ (k.transpose(0, 1, 3, 2) * np.sqrt(s))
            a = np.exp(a - a.max(-1, keepdims=True))
            a /= a.sum(-1, keepdims=True)
            o = (a @ v).transpose(0, 2, 1, 3).reshape(1, T, C)
            x = x + o @ w["proj_w"] + w["proj_b"]
        if parts in ("both", "mlp"):
            h = _ln_np(x, w["ln2_g"], w["ln2_b"])
            x = x + _gelu_np(h @ w["fc1_w"] + w["fc1_b"]) @ w["fc2_w"] + w["fc2_b"]
    return x.astype(np.float32)


# --------------------------------------------------------------------------- TF block forms
class Form:
    def __init__(self, dense="fc2d", attn="qkv3", gelu="tanh", parts="both", ln="plain"):
        self.dense, self.attn, self.gelu, self.parts, self.ln = dense, attn, gelu, parts, ln

    def tag(self):
        return f"{self.dense}-{self.attn}-{self.gelu}-{self.parts}" + ("" if self.ln == "plain" else "-" + self.ln)


def _ln(x, g, b, form):
    c = lambda a: tf.constant(a)
    m = tf.reduce_mean(x, axis=-1, keepdims=True)
    xc = x - m
    var = tf.reduce_mean(xc * xc, axis=-1, keepdims=True)
    return xc * tf.math.rsqrt(var + EPS) * c(g) + c(b)


def _dense(x, w, b, form):
    """x is [1,T,I] (fc3d), [T,I] (fc2d) or [1,1,T,I] (conv)."""
    if form.dense in ("conv", "conv24"):
        k = tf.constant(w.reshape(1, 1, *w.shape))  # HWIO
        return tf.nn.conv2d(x, k, strides=1, padding="VALID") + tf.constant(b)
    return tf.matmul(x, tf.constant(w)) + tf.constant(b)


def _gelu(x, form):
    if form.gelu == "none":
        return x
    if form.gelu == "tanh":  # exactly the ONNX op sequence
        x3 = x * (x * x)
        z = (x + 0.044715 * x3) * 0.7978845834732056
        return 0.5 * (x * (1.0 + tf.tanh(z)))
    if form.gelu == "sig":  # x*sigmoid(2z) == 0.5*x*(1+tanh z)
        x2 = x * x
        return x * tf.sigmoid(x * (1.5957691216057308 + 0.07135481395 * x2))
    raise ValueError(form.gelu)


def _to_tokens2d(x, form):  # [T, C] view of the activation, for head reshapes
    return tf.reshape(x, [T, -1])


def _attn(h, w, form):
    s_each = float(np.sqrt(1 / np.sqrt(HD)))
    if form.attn == "faithful":
        qkv = _dense(h, w["qkv_w"], w["qkv_b"], form)
        qkv = tf.reshape(qkv, [1, T, 3, HEADS, HD])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])
        q, k, v = tf.unstack(qkv, axis=0)  # each [1,16,576,72]
        k = tf.transpose(k, [0, 1, 3, 2])
        a = tf.nn.softmax(tf.matmul(q * s_each, k * s_each), axis=-1)
        o = tf.reshape(tf.transpose(tf.matmul(a, v), [0, 2, 1, 3]), [1, T, C])
        return _dense(o, w["proj_w"], w["proj_b"], form)
    if form.attn in ("perhead", "perhead_sum"):
        return _attn_perhead(h, w, form)
    # qkv3: three dense layers from column slices of the same weight; heads are the batch dim of a 3-D BMM
    outs = []
    for i in range(3):
        sl = slice(i * C, (i + 1) * C)
        t = _dense(h, w["qkv_w"][:, sl], w["qkv_b"][sl], form)
        t = tf.reshape(t, [T, HEADS, HD])
        outs.append(tf.transpose(t, [1, 0, 2]))  # [16,576,72]
    q, k, v = outs
    a = tf.nn.softmax(tf.matmul(q * (s_each * s_each), k, transpose_b=True), axis=-1)  # [16,576,576]
    o = tf.reshape(tf.transpose(tf.matmul(a, v), [1, 0, 2]), _act_shape(form))  # back to the dense layout
    return _dense(o, w["proj_w"], w["proj_b"], form)


def _attn_perhead(h, w, form):
    """Each head on its own: q,k,v are 1x1 convs of 72 output channels (column slices of the qkv weight), the
    score/value products are 3-D BATCH_MATMULs with batch 1 (the Tensor G2 driver refuses a BATCH_MATMUL whose
    operand comes from a TRANSPOSE/CONCAT in the same graph, see siglip_shapes.md).  perhead: concat heads, one
    proj conv.  perhead_sum: proj applied per head (72->1152) and summed - the same linear map."""
    assert form.dense in ("conv", "conv24")
    s = float(1 / np.sqrt(HD))
    outs = []
    for hh in range(HEADS):
        def pr(i):
            c0 = i * C + hh * HD
            return tf.reshape(_dense(h, w["qkv_w"][:, c0:c0 + HD], w["qkv_b"][c0:c0 + HD], form), [1, T, HD])
        q, k, v = pr(0), pr(1), pr(2)
        a = tf.nn.softmax(tf.matmul(q * s, k, transpose_b=True), axis=-1)  # [1,576,576]
        outs.append(tf.matmul(a, v))  # [1,576,72]
    shape = _act_shape(form)
    if form.attn == "perhead":
        return _dense(tf.reshape(tf.concat(outs, axis=2), shape), w["proj_w"], w["proj_b"], form)
    acc = None
    for hh, o in enumerate(outs):
        k_ = tf.constant(w["proj_w"][hh * HD:(hh + 1) * HD].reshape(1, 1, HD, C))
        p = tf.nn.conv2d(tf.reshape(o, shape[:-1] + [HD]), k_, strides=1, padding="VALID")
        acc = p if acc is None else acc + p
    return acc + tf.constant(w["proj_b"])


def _act_shape(form):
    return {"fc3d": [1, T, C], "fc2d": [T, C], "conv": [1, 1, T, C], "conv24": [1, 24, 24, C]}[form.dense]


def block(x, w, form):
    if form.parts in ("both", "attn"):
        x = x + _attn(_ln(x, w["ln1_g"], w["ln1_b"], form), w, form)
    if form.parts in ("both", "mlp"):
        h = _dense(_ln(x, w["ln2_g"], w["ln2_b"], form), w["fc1_w"], w["fc1_b"], form)
        x = x + _dense(_gelu(h, form), w["fc2_w"], w["fc2_b"], form)
    return x


def model_fn(ws, form):
    @tf.function(input_signature=[tf.TensorSpec([1, T, C], tf.float32, name="x")])
    def f(x):
        h = tf.reshape(x, _act_shape(form))
        for w in ws:
            h = block(h, w, form)
        return {"y": tf.reshape(h, [1, T, C])}
    return f


# --------------------------------------------------------------------------- conversion
def rep_data(n=8, seed=7):
    r = np.random.default_rng(seed)
    for _ in range(n):
        yield [r.normal(0, 1, (1, T, C)).astype(np.float32)]


def build_tflite(ws, form: Form, path: Path, variant: str = "fp32") -> int:
    """variant: fp32 | fp16 (fp16 weights) | int8pc (per-channel) | int8dense (per-tensor dense) ."""
    f = model_fn(ws, form)
    cf = f.get_concrete_function()
    conv = tf.lite.TFLiteConverter.from_concrete_functions([cf], None)
    if variant == "fp16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    elif variant in ("int8pc", "int8dense"):
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_data
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        if variant == "int8dense":
            # the dense-only flag affects FULLY_CONNECTED; the conv forms use CONV_2D for every dense layer, so
            # per-tensor is requested for all weighted ops (these are the only weighted ops in the graph)
            conv._experimental_disable_per_channel_quantization_for_dense_layers = True
            conv._experimental_disable_per_channel = True
    elif variant != "fp32":
        raise ValueError(variant)
    data = conv.convert()
    Path(path).write_bytes(data)
    return len(data)


def op_list(path: Path) -> dict[str, int]:
    """Operator histogram of a .tflite (names as the TFLite schema)."""
    from tensorflow.lite.python import schema_py_generated as sc
    buf = bytearray(Path(path).read_bytes())
    m = sc.Model.GetRootAsModel(buf, 0)
    names = {v: k for k, v in vars(sc.BuiltinOperator).items() if not k.startswith("_")}
    hist: dict[str, int] = {}
    for si in range(m.SubgraphsLength()):
        sg = m.Subgraphs(si)
        for i in range(sg.OperatorsLength()):
            oc = m.OperatorCodes(sg.Operators(i).OpcodeIndex())
            code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
            n = names.get(code, str(code))
            hist[n] = hist.get(n, 0) + 1
    return hist


def run_tflite(path: Path, x: np.ndarray, threads: int = 4) -> np.ndarray:
    it = tf.lite.Interpreter(model_path=str(path), num_threads=threads,
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def cosine(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# --------------------------------------------------------------------------- CLI
BEST = Form(dense="conv24", attn="perhead_sum", gelu="tanh", parts="both")


def main(argv):
    """Task 4 deliverables: siglip_{1,4}blk_{fp32,fp16,int8pc,int8dense}.tflite in the best form (BEST).

    1-block files come from the TFLite converter (the weights are shared between the forms through make_weights, and
    each form was checked against the numpy graph).  4-block files are made by stack_blocks.py (4 copies of the 1-block
    graph, same weights in every block) because converting 4 blocks natively needs more than the 4 GB PC RAM limit
    for int8; a natively built 4-block FP16 file (different weights per block) timed the same, see siglip_shapes.md."""
    import stack_blocks
    out = Path(argv[0]) if argv else OUT
    out.mkdir(parents=True, exist_ok=True)
    ws = make_weights(1)
    for v in ("fp32", "fp16", "int8pc", "int8dense"):
        p1 = out / f"siglip_1blk_{v}.tflite"
        print(p1.name, build_tflite(ws, BEST, p1, v), op_list(p1))
        p4 = out / f"siglip_4blk_{v}.tflite"
        stack_blocks.stack(str(p1), 4, str(p4), keep_ends=v.startswith("int8"))
        print(p4.name, p4.stat().st_size, op_list(p4))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main(sys.argv[1:])
