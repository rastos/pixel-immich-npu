"""Fix OCR ONNX input to a given static shape (own copy of fix_onnx_shapes.py): python -I fixshape.py det|rec H W OUT.onnx"""
import sys, onnx
from onnxsim import simplify
kind, H, W, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
path = (__import__("os").environ.get("NPU_WORK", "work") + "/dl_onnx/ocr/%s.onnx") % kind
m = onnx.load(path)
del m.graph.value_info[:]
for o in m.graph.output:
    if any(d.dim_param for d in o.type.tensor_type.shape.dim): del o.type.tensor_type.shape.dim[:]
sm, ok = simplify(m, overwrite_input_shapes={"x": [1, 3, H, W]})
assert ok; onnx.checker.check_model(sm); onnx.save(sm, out); print("ok", len(sm.graph.node))
