"""TFLite flatbuffer surgery for the OCR bisect (Task 7): cut a model at an intermediate tensor.
  cut(src, dst, out_tensors)  -> keeps only the operators needed to compute those tensors, makes them the outputs
"""
from __future__ import annotations
import sys
from tensorflow.lite.python import schema_py_generated as S
import flatbuffers


def load(path):
    buf = open(path, "rb").read()
    return S.ModelT.InitFromObj(S.Model.GetRootAsModel(bytearray(buf), 0))


def save(m, path):
    b = flatbuffers.Builder(1 << 20)
    b.Finish(m.Pack(b), b"TFL3")
    open(path, "wb").write(bytes(b.Output()))


def cut_model(m, out_tensors):
    sg = m.subgraphs[0]
    need = set(out_tensors)
    keep = []
    for op in reversed(sg.operators):
        if any(o in need for o in op.outputs):
            keep.append(op)
            need.update(i for i in op.inputs if i >= 0)
    keep.reverse()
    sg.operators = keep
    sg.outputs = list(out_tensors)
    return m


def cut(src, dst, out_tensors):
    m = load(src)
    cut_model(m, out_tensors)
    save(m, dst)
    return len(m.subgraphs[0].operators)


if __name__ == "__main__":
    print(cut(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]]))
