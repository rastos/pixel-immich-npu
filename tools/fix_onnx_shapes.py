"""Fix the ONNX input shapes of the four models (and simplify with onnxsim) so onnx2tf sees static shapes.
Usage: python -I fix_onnx_shapes.py DL_DIR OUT_DIR"""
import sys, os, onnx
from onnxsim import simplify

SPEC = {  # name: (path under DL_DIR, input name, fixed shape)
    "face_det": ("buffalo_l/detection/model.onnx", "input.1", [1, 3, 640, 640]),
    "face_rec": ("buffalo_l/recognition/model.onnx", "input.1", [1, 3, 112, 112]),
    "ocr_det": ("ocr/det.onnx", "x", [1, 3, 736, 736]),
    "ocr_rec": ("ocr/rec.onnx", "x", [1, 3, 48, 320]),
}
dl, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for name, (rel, inp, shape) in SPEC.items():
    m = onnx.load(os.path.join(dl, rel))
    del m.graph.value_info[:]
    for o in m.graph.output:  # drop stale dynamic output shapes (named dims), keep static ones
        if any(d.dim_param for d in o.type.tensor_type.shape.dim):
            del o.type.tensor_type.shape.dim[:]
    sm, ok = simplify(m, overwrite_input_shapes={inp: shape})
    assert ok, name
    onnx.checker.check_model(sm)
    onnx.save(sm, os.path.join(out, name + ".onnx"))
    print(name, "ok", len(sm.graph.node), "nodes",
          [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in sm.graph.output][:3])
