"""make_canaries.py: ONNX references, canary files and models.json for npu_server (run on the PC, CPU only).

    venv-onnx\\Scripts\\python.exe phone\\npu_server\\make_canaries.py [--out DIR] [--pick model=idx ...]

Writes (default OUT = $NPU_WORK/server_work):
  refs/<model>.npz      test inputs (as the socket takes them: NHWC f32 / i32 ids) and the ONNX outputs in the ONNX order and layout
  canary/<model>.in, canary/<model>.out<k>   the known-input check (first candidate unless --pick says otherwise); push to ~/npu/server/canary
  models.json           the server's model table, next to this script (phone/npu_server/models.json)

Sources: SigLIP2 references from the task-6 work (siglip_work/ref, tref: ONNX Runtime outputs, already L2-normalised), buffalo_l and PP-OCRv5 ONNX
models from dl_onnx, inputs from data/*/test (Immich preprocessing, NCHW float32 .npy).  OCR recognition canaries compare LOGITS: the original
ONNX graph ends in a Softmax, its input is added as a second output here; refs also keep the original probabilities.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

W = Path((__import__("os").environ.get("NPU_WORK", "work") + ""))
OUT = W / "server_work"
SW = W / "siglip_work"
HERE = Path(__file__).resolve().parent
picks = {}
args = sys.argv[1:]
while args:
    a = args.pop(0)
    if a == "--out":
        OUT = Path(args.pop(0))
    elif a == "--pick":
        k, v = args.pop(0).split("=")
        picks[k] = int(v)
(OUT / "refs").mkdir(parents=True, exist_ok=True)
(OUT / "canary").mkdir(parents=True, exist_ok=True)

so = ort.SessionOptions()
so.intra_op_num_threads = 4


def sess(p):
    return ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])


def nhwc(a):
    return np.ascontiguousarray(np.transpose(a, (0, 2, 3, 1)).astype(np.float32))


def save_ref(name, ins, outs, **extra):
    d = {f"in{i}": x for i, x in enumerate(ins)}
    for i, o in enumerate(outs):  # outs[i] = list of output tensors for input i
        for k, t in enumerate(o):
            d[f"out{i}_{k}"] = t
    d.update(extra)
    np.savez(OUT / "refs" / f"{name}.npz", **d)


def canary(name, ins, outs):
    i = picks.get(name, 0)
    ins[i].tofile(OUT / "canary" / f"{name}.in")
    for k, t in enumerate(outs[i]):
        np.ascontiguousarray(t.astype(np.float32)).tofile(OUT / "canary" / f"{name}.out{k}")


models = []


def add(name, pieces, in_dtype, in_shape, outputs, **kw):
    e = {"name": name, "pieces": pieces, "input": {"dtype": in_dtype, "shape": in_shape}, "outputs": outputs,
         "canary": {"input": f"canary/{name}.in", "outputs": [f"canary/{name}.out{k}" for k in range(len(outputs))], "min_cos": 0.999}}
    e.update(kw)
    models.append(e)


# ---- SigLIP2 visual / textual (task 6 references: ONNX Runtime, L2-normalised)
ref = np.load(SW / "ref" / "emb_ref.npy")
ins = [nhwc(np.load(SW / "ref" / f"in_{i:02d}.npy")) for i in range(24)]
outs = [[ref[i].reshape(1, 1152).astype(np.float32)] for i in range(24)]
save_ref("clip_visual", ins, outs)
canary("clip_visual", ins, outs)
add("clip_visual", [f"piece_{k}_fp32.tflite" for k in "ABCD"], "f32", [1, 384, 384, 3], [{"name": "embedding", "shape": [1, 1152], "tflite_index": 0}], l2=True,
    notes="4 chained pieces (blocks 0-8, 9-17, 18-26, attention pool); the pool output is L2-normalised here")
tref = np.load(SW / "tref" / "emb_ref.npy")
ids = np.load(SW / "tref" / "ids.npy").astype(np.int32)
ins = [ids[i].reshape(1, 64).copy() for i in range(len(ids))]
outs = [[tref[i].reshape(1, 1152).astype(np.float32)] for i in range(len(ids))]
save_ref("clip_textual", ins, outs)
canary("clip_textual", ins, outs)
add("clip_textual", [f"piece_{k}_fp32.tflite" for k in ("TA", "TB", "TC")], "i32", [1, 64], [{"name": "embedding", "shape": [1, 1152], "tflite_index": 0}], l2=True,
    embed={"table": "text.token_embedding.weight", "rows": 256000, "dim": 1152},
    notes="token ids -> rows of the fp32 token table (mmap) -> [1,8,8,1152] -> 3 chained pieces; output L2-normalised here")

# ---- faces (buffalo_l)
fd = sess(W / "dl_onnx/buffalo_l/detection/model.onnx")
fr = sess(W / "dl_onnx/buffalo_l/recognition/model.onnx")
fd_names = [o.name for o in fd.get_outputs()]
fd_shapes = [list(o.shape) for o in fd.get_outputs()]
ins, outs = [], []
for i in range(5):
    x = np.load(W / "data/face_det/test" / f"{i:04d}.npy")
    ins.append(nhwc(x))
    outs.append([o.astype(np.float32) for o in fd.run(None, {"input.1": x})])
save_ref("face_det", ins, outs)
canary("face_det", ins, outs)
# the NPU model's outputs come in another order: tflite output index of each ONNX output (matched by shape, all 9 shapes differ)
tfl_shapes = [[800, 1], [3200, 10], [12800, 1], [800, 10], [3200, 4], [12800, 4], [3200, 1], [800, 4], [12800, 10]]
idx = [tfl_shapes.index(s) for s in fd_shapes]
add("face_det", ["face_det_fp32.tflite"], "f32", [1, 640, 640, 3],
    [{"name": n, "shape": s, "tflite_index": k} for n, s, k in zip(fd_names, fd_shapes, idx)],
    notes="outputs returned in the ONNX order (score 8/16/32, bbox 8/16/32, kps 8/16/32); tflite_index = position of each in the NPU file's output list (matched by shape)")
ins, outs = [], []
for i in range(5):
    x = np.load(W / "data/face_rec/test" / f"{i:04d}.npy")
    ins.append(nhwc(x))
    outs.append([o.astype(np.float32) for o in fr.run(None, {"input.1": x})])
save_ref("face_rec", ins, outs)
canary("face_rec", ins, outs)
add("face_rec", ["face_rec_fp32.tflite"], "f32", [1, 112, 112, 3], [{"name": fr.get_outputs()[0].name, "shape": [1, 512], "tflite_index": 0}], notes="raw 512-d output as the ONNX model, not normalised")

# ---- OCR detection: 7 canvases, tiled real text images, -1 padding as Immich does
det_path = W / "dl_onnx/ocr/det.onnx"
det = sess(det_path)
base = [np.load(W / "data/ocr_det/test" / f"{i:04d}.npy") for i in range(8)]
for H, Wd in ((736, 736), (992, 736), (1120, 736), (1472, 736), (736, 992), (736, 1120), (736, 1472)):
    name = f"ocr_det_{H}x{Wd}"
    ins, outs = [], []
    for c in range(3):
        cv = np.full((1, 3, H, Wd), -1.0, np.float32)
        if (H, Wd) == (736, 736):
            cv[:] = base[c]
        else:
            if H > Wd:
                for t in range(H // 736):
                    cv[:, :, t * 736:(t + 1) * 736, :] = base[(c + t) % 8][:, :, :, :Wd]
            else:
                for t in range(Wd // 736):
                    cv[:, :, :, t * 736:(t + 1) * 736] = base[(c + t) % 8][:, :, :H, :]
        o = det.run(None, {"x": cv})[0].astype(np.float32)
        ins.append(nhwc(cv))
        outs.append([o])
        assert o.shape == (1, 1, H, Wd), o.shape
    save_ref(name, ins, outs)
    canary(name, ins, outs)
    add(name, [f"{name}.tflite"], "f32", [1, H, Wd, 3], [{"name": "fetch_name_0", "shape": [1, 1, H, Wd], "tflite_index": 0}],
        notes="NPU output is [1,H,W,1]; one channel, so the bytes equal the ONNX [1,1,H,W] probability map")

# ---- OCR recognition: 6 widths, crops tiled to the width; logits = input of the final Softmax
m = onnx.load(str(W / "dl_onnx/ocr/rec.onnx"))
sm = [n for n in m.graph.node if n.op_type == "Softmax" and n.output[0] == m.graph.output[0].name][0]
m.graph.output.append(onnx.helper.make_tensor_value_info(sm.input[0], onnx.TensorProto.FLOAT, None))
rec = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
crops = [np.load(W / "data/ocr_rec/test" / f"{i:04d}.npy") for i in range(40)]
for Wd in (224, 320, 448, 640, 960, 1280):
    name = f"ocr_rec_{Wd}"
    ins, outs, probs = [], [], []
    for c in range(4):
        x = np.concatenate([crops[(c * 7 + t) % 40] for t in range(12)], axis=3)[:, :, :, :Wd].astype(np.float32)
        p, lg = rec.run(None, {"x": x})
        assert lg.shape == (1, Wd // 8, 18385), lg.shape
        ins.append(nhwc(x))
        outs.append([lg.astype(np.float32)])
        probs.append(p.astype(np.float32))
    save_ref(name, ins, outs, probs=np.stack(probs))
    canary(name, ins, outs)
    add(name, [f"{name}.tflite"], "f32", [1, 48, Wd, 3], [{"name": "fetch_name_0", "shape": [1, Wd // 8, 18385], "tflite_index": 0, "transpose_ct": True}],
        notes="logits (no softmax). NPU output is [1,18385,T]; transposed to [1,T,18385] = the ONNX layout. The ONNX model's own output is softmax of this")

cfg = {"version": 1, "models_dir": "models", "cache_dir": "cache", "models": models,
       "notes": "outputs are in the original ONNX order and layout; tflite_index maps each to the NPU file's output tensor; transpose_ct: [1,C,T] -> [1,T,C]"}
(HERE / "models.json").write_text(json.dumps(cfg, indent=1))
print("models:", len(models), "refs/canaries in", OUT)
