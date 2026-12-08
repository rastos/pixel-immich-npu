"""Rewrite ocr_det_fp32_alt.tflite into NPU-friendly operators (Task 7).  Each step is mathematically exact.
  python ocr_det_rewrite.py SRC DST [--steps a,b,c] [--resize tconv|d2s]
steps:
  fold_add   ADD(const) directly after TRANSPOSE_CONV is folded into the following MUL/ADD constants
  relu01     RELU_0_TO_1 -> (ADD with fused RELU6 on constants scaled by 6) + MUL by 1/6
  resize     RESIZE_NEAREST_NEIGHBOR (integer factor) -> TRANSPOSE_CONV with identity filter  |  CONCAT copies + DEPTH_TO_SPACE
"""
from __future__ import annotations
import sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import tfl_edit as E
from tfl_edit import BO, OPT, S


def uses(sg):
    from collections import Counter
    c = Counter()
    for o in sg.operators:
        for i in o.inputs:
            if i >= 0: c[i] += 1
    for i in sg.outputs: c[i] += 1
    return c


def step_fold_add(m):
    sg = m.subgraphs[0]; ops = sg.operators; n = 0
    prod = {t: k for k, o in enumerate(ops) for t in o.outputs}
    drop = set()
    for k, o in enumerate(ops):
        if E.code_of(m, o) != BO.ADD or k in drop: continue
        a, b = o.inputs
        if a not in prod or E.code_of(m, ops[prod[a]]) != BO.TRANSPOSE_CONV: continue
        if o.builtinOptions.fusedActivationFunction != 0: continue
        cst = E.get_const(m, b)
        # consumer chain MUL -> ADD (batchnorm) : (t + c) * s + d  ->  t * s + (c*s + d)
        cons = [j for j, p in enumerate(ops) if o.outputs[0] in p.inputs]
        if not (len(cons) == 1 and E.code_of(m, ops[cons[0]]) == BO.MUL): continue
        mul = ops[cons[0]]; sidx = [i for i in mul.inputs if i != o.outputs[0]][0]
        cons2 = [j for j, p in enumerate(ops) if mul.outputs[0] in p.inputs]
        assert len(cons2) == 1 and E.code_of(m, ops[cons2[0]]) == BO.ADD
        add2 = ops[cons2[0]]; didx = [i for i in add2.inputs if i != mul.outputs[0]][0]
        s, d = E.get_const(m, sidx), E.get_const(m, didx)
        E.set_const(m, didx, cst * s + d)
        mul.inputs = [a if i == o.outputs[0] else i for i in mul.inputs]
        drop.add(k); n += 1
    sg.operators = [o for k, o in enumerate(ops) if k not in drop]
    return n


def step_relu01(m):
    sg = m.subgraphs[0]; ops = sg.operators; n = 0
    prod = {t: k for k, o in enumerate(ops) for t in o.outputs}
    cnt = uses(sg)
    new = []
    for k, o in enumerate(ops):
        if E.code_of(m, o) != BO.RELU_0_TO_1:
            new.append(o); continue
        z = o.inputs[0]; add = ops[prod[z]]
        assert E.code_of(m, add) == BO.ADD and add.builtinOptions.fusedActivationFunction == 0
        # scale the two constants feeding z = r*s + c  by 6
        mul = ops[prod[add.inputs[0]]]
        assert E.code_of(m, mul) == BO.MUL
        cs = [i for i in mul.inputs if sg.tensors[i].buffer and m.buffers[sg.tensors[i].buffer].data is not None and len(m.buffers[sg.tensors[i].buffer].data)][0]
        cc = add.inputs[1]
        assert cnt[cs] == 1 and cnt[cc] == 1, (cnt[cs], cnt[cc])
        E.set_const(m, cs, E.get_const(m, cs) * 6); E.set_const(m, cc, E.get_const(m, cc) * 6)
        add.builtinOptions.fusedActivationFunction = 3  # RELU6
        t6 = E.tensor(m, "att6_%d" % k, sg.tensors[z].shape)
        # re-point the ADD output (already tensor z) -> keep z as RELU6 output, MUL 1/6 -> original relu output
        kc = E.const(m, "inv6_%d" % k, np.full([1], 1 / 6, np.float32))
        mo = S.MulOptionsT(); mo.fusedActivationFunction = 0
        new.append(E.op(m, BO.MUL, [z, kc], [o.outputs[0]], OPT.MulOptions, mo))
        n += 1
    sg.operators = new
    return n


def step_drop_transposes(m, before_code=None):
    """Remove TRANSPOSE(NHWC->NCHW) ... TRANSPOSE(NCHW->NHWC) pairs: the region in between is rewritten to NHWC
    (MEAN axes (2,3)->(1,2), RESHAPE targets and declared tensor shapes permuted)."""
    sg = m.subgraphs[0]; ops = sg.operators; n = 0
    def perm_of(o): return list(E.get_const_i(m, o.inputs[1]))
    while True:
        lim = len(ops)
        if before_code is not None:
            lim = [k for k, o in enumerate(ops) if E.code_of(m, o) == before_code][0]
        ks = [k for k, o in enumerate(ops) if k < lim and E.code_of(m, o) == BO.TRANSPOSE and perm_of(o) == [0, 3, 1, 2]]
        if not ks: break
        k = ks[0]; fwd = ops[k]; src, dst = fwd.inputs[0], fwd.outputs[0]
        region, frontier, end = [], {dst}, None
        for j in range(k + 1, len(ops)):
            o = ops[j]
            if not any(i in frontier for i in o.inputs): continue
            if E.code_of(m, o) == BO.TRANSPOSE and perm_of(o) == [0, 2, 3, 1]:
                end = j; break
            region.append(j); frontier.update(o.outputs)
        assert end is not None
        bwd = ops[end]
        def nhwc(t):
            sh = list(sg.tensors[t].shape)
            if len(sh) == 4: sg.tensors[t].shape = [sh[0], sh[2], sh[3], sh[1]]
        for j in region:
            o = ops[j]; c = E.code_of(m, o)
            o.inputs = [src if i == dst else i for i in o.inputs]
            for t in o.outputs: nhwc(t)
            if c == BO.MEAN:
                E.set_const_i(m, o.inputs[1], [1, 2])
            if c == BO.RESHAPE:
                sh = list(E.get_const_i(m, o.inputs[1])); assert len(sh) == 4
                E.set_const_i(m, o.inputs[1], [1, 1, 1, sh[1]] if sh[2] == sh[3] == 1 else sh)
        # consumers of the backward transpose's output now take the region result directly
        res, old = bwd.inputs[0], bwd.outputs[0]
        for o in ops:
            o.inputs = [res if i == old else i for i in o.inputs]
        for i, t in enumerate(sg.outputs):
            if t == old: sg.outputs[i] = res
        ops = [o for j, o in enumerate(ops) if j not in (k, end)]
        sg.operators = ops; n += 1
    return n


def _resize_factor(m, o):
    sg = m.subgraphs[0]
    ishape = sg.tensors[o.inputs[0]].shape; oshape = sg.tensors[o.outputs[0]].shape
    assert oshape[1] % ishape[1] == 0 and oshape[2] % ishape[2] == 0 and oshape[1] // ishape[1] == oshape[2] // ishape[2]
    return int(oshape[1] // ishape[1]), list(ishape), list(oshape)


def step_resize(m, mode="tconv"):
    sg = m.subgraphs[0]; ops = sg.operators; new = []; n = 0
    for k, o in enumerate(ops):
        if E.code_of(m, o) != BO.RESIZE_NEAREST_NEIGHBOR:
            new.append(o); continue
        f, ish, osh = _resize_factor(m, o)
        x, y = o.inputs[0], o.outputs[0]; C = int(ish[3])
        if mode == "tconv":
            w = np.zeros([C, f, f, C], np.float32)
            for c in range(C): w[c, :, :, c] = 1
            shp = E.const(m, "up_shape_%d" % k, np.array(osh, np.int32))
            wt = E.const(m, "up_w_%d" % k, w)
            to = S.TransposeConvOptionsT(); to.padding = 1; to.strideH = f; to.strideW = f; to.fusedActivationFunction = 0
            new.append(E.op(m, BO.TRANSPOSE_CONV, [shp, wt, x], [y], OPT.TransposeConvOptions, to))
        else:  # concat copies + depth_to_space, in stages of 2
            cur, cshape, left = x, ish, f
            while left > 1:
                st = 2 if left % 2 == 0 else left
                cat = E.tensor(m, "up_cat_%d_%d" % (k, left), [1, cshape[1], cshape[2], C * st * st])
                co = S.ConcatenationOptionsT(); co.axis = 3; co.fusedActivationFunction = 0
                new.append(E.op(m, BO.CONCATENATION, [cur] * (st * st), [cat], OPT.ConcatenationOptions, co))
                nshape = [1, cshape[1] * st, cshape[2] * st, C]
                out = y if left == st else E.tensor(m, "up_d2s_%d_%d" % (k, left), nshape)
                do = S.DepthToSpaceOptionsT(); do.blockSize = st
                new.append(E.op(m, BO.DEPTH_TO_SPACE, [cat], [out], OPT.DepthToSpaceOptions, do))
                cur, cshape, left = out, nshape, left // st
        n += 1
    sg.operators = new
    return n


if __name__ == "__main__":
    a = sys.argv[1:]
    src, dst = a[0], a[1]
    steps = "fold_add,relu01,drop_transposes,resize".split(",")
    resize = "tconv"
    if "--steps" in a: steps = a[a.index("--steps") + 1].split(",") if a[a.index("--steps") + 1] else []
    if "--resize" in a: resize = a[a.index("--resize") + 1]
    m = E.load(src)
    for s in steps:
        r = {"fold_add": step_fold_add, "relu01": step_relu01, "resize": lambda mm: step_resize(mm, resize), "drop_transposes": step_drop_transposes}[s](m)
        print(s, "->", r, "ops now", len(m.subgraphs[0].operators))
    E.prune_unused(m)
    E.save(m, dst)
