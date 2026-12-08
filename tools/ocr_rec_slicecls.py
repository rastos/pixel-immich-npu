"""Task 7b: classifier in slices of 40 steps inside one model: SLICE x -> BATCH_MATMUL(const) -> ADD bias per slice.
  python ocr_rec_slicecls.py SRC.tflite DST.tflite [S=40] [concat]   (concat: join the slices on the step axis)"""
import sys, copy, numpy as np
import tfl_edit as E
from tensorflow.lite.python import schema_py_generated as S
src, dst = sys.argv[1], sys.argv[2]; SL = int(sys.argv[3]) if len(sys.argv) > 3 else 40; CC = "concat" in sys.argv
m = E.load(src); sg = m.subgraphs[0]
bmm = [o for o in sg.operators if E.code_of(m, o) == 126][-1]
add = [o for o in sg.operators if bmm.outputs[0] in o.inputs][0]
xi = [i for i in bmm.inputs if m.buffers[sg.tensors[i].buffer].data is None][0]
wi = [i for i in bmm.inputs if i != xi][0]
bi = [i for i in add.inputs if i != bmm.outputs[0]][0]
T = sg.tensors[xi].shape[1]; C = sg.tensors[xi].shape[2]; N = sg.tensors[bmm.outputs[0]].shape[1]
n = T // SL; assert n * SL == T
newops, outs = [], []
for k in range(n):
    b = E.const(m, "sl_begin%d" % k, np.array([0, k * SL, 0], np.int32)); s = E.const(m, "sl_size%d" % k, np.array([1, SL, C], np.int32))
    xs = E.tensor(m, "x_s%d" % k, [1, SL, C]); y = E.tensor(m, "y_s%d" % k, [1, N, SL]); z = E.tensor(m, "z_s%d" % k, [1, N, SL])
    newops.append(E.op(m, 65, [xi, b, s], [xs]))                        # SLICE
    ob = copy.deepcopy(bmm); ob.inputs = [wi, xs] if bmm.inputs[0] == wi else [xs, wi]; ob.outputs = [y]
    newops.append(ob)
    oa = copy.deepcopy(add); oa.inputs = [y if i == bmm.outputs[0] else i for i in add.inputs]; oa.outputs = [z]
    newops.append(oa); outs.append(z)
if CC:
    co = S.ConcatenationOptionsT(); co.axis = 2; co.fusedActivationFunction = 0
    zc = E.tensor(m, "z_cat", [1, N, T]); newops.append(E.op(m, 2, outs, [zc], S.BuiltinOptions.ConcatenationOptions, co)); outs = [zc]
i = list(sg.operators).index(bmm)
sg.operators = list(sg.operators)[:i] + newops + list(sg.operators)[i + 2:]
sg.outputs = outs
E.prune_unused(m); E.save(m, dst); print("slices", n, "ops", len(sg.operators), "outputs", outs)
