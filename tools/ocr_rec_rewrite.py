"""Rewrite ocr_rec_fp32_alt.tflite into NPU-friendly operators (Task 7).  Exact (FP32 parity checked separately).
  python ocr_rec_rewrite.py SRC DST [--steps ...] [--layout 1x1xT]
Steps:
  relu01, drop_transposes   as in ocr_det_rewrite (SE blocks of the backbone)
  neck                      SVTR neck rebuilt: no rank-5 tensors, no TRANSPOSE, every activation 4-D [1,1,T,C],
                            dense layers as 1x1 CONV_2D, layer norm over the channel axis, per-head attention
                            (3 convs + RESHAPE + BATCH_MATMUL(adjY) + SOFTMAX + BATCH_MATMUL per head, output
                            projection per head and summed - same form that compiled for SigLIP), classifier as 1x1 conv.
"""
from __future__ import annotations
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tfl_edit as E
from tfl_edit import BO, OPT, S
import ocr_det_rewrite as D


class B:
    """tiny graph builder appending operators to a list"""
    def __init__(self, m, shape_t):
        self.m, self.ops, self.n, self.T = m, [], 0, shape_t

    def nm(self, p):
        self.n += 1; return "%s_%d" % (p, self.n)

    def t(self, shape, p="t"):
        return E.tensor(self.m, self.nm(p), shape)

    def c(self, arr, p="c"):
        return E.const(self.m, self.nm(p), arr)

    def add(self, code, ins, outshape, opts_type=None, opts=None, p="o"):
        o = self.t(outshape, p)
        self.ops.append(E.op(self.m, code, ins, [o], opts_type, opts)); return o

    def binop(self, code, a, b, shape, otype, ocls):
        op = ocls(); op.fusedActivationFunction = 0
        return self.add(code, [a, b], shape, otype, op)

    def addt(self, a, b, shape): return self.binop(BO.ADD, a, b, shape, OPT.AddOptions, S.AddOptionsT)
    def sub(self, a, b, shape): return self.binop(BO.SUB, a, b, shape, OPT.SubOptions, S.SubOptionsT)
    def mul(self, a, b, shape): return self.binop(BO.MUL, a, b, shape, OPT.MulOptions, S.MulOptionsT)
    def div(self, a, b, shape): return self.binop(BO.DIV, a, b, shape, OPT.DivOptions, S.DivOptionsT)

    def mean(self, x, axis, shape):
        o = S.ReducerOptionsT(); o.keepDims = True
        return self.add(BO.MEAN, [x, self.c(np.array([axis], np.int32))], shape, OPT.ReducerOptions, o)

    def reshape(self, x, shape):
        o = S.ReshapeOptionsT(); o.newShape = list(shape)
        return self.add(BO.RESHAPE, [x, self.c(np.array(shape, np.int32))], shape, OPT.ReshapeOptions, o)

    def conv(self, x, w_in_out, bias, shape_out):
        """1x1 conv; w_in_out [in,out]"""
        w = np.ascontiguousarray(w_in_out.T.reshape(w_in_out.shape[1], 1, 1, w_in_out.shape[0]).astype(np.float32))
        o = S.Conv2DOptionsT(); o.padding = 1; o.strideH = o.strideW = 1; o.fusedActivationFunction = 0
        o.dilationHFactor = o.dilationWFactor = 1
        b = self.c(np.zeros(w.shape[0], np.float32) if bias is None else bias.astype(np.float32))
        return self.add(BO.CONV_2D, [x, self.c(w), b], shape_out, OPT.Conv2DOptions, o)

    def swish(self, x, shape):
        s = self.add(BO.LOGISTIC, [x], shape)
        return self.mul(x, s, shape)

    def ln(self, x, g, b, eps, C):
        sh = [1, 1, self.T, C]; sh1 = [1, 1, self.T, 1]
        avg = np.full([C, 1], 1.0 / C, np.float32)  # MEAN over channels is not supported by the driver: 1x1 conv with 1/C weights
        mu = self.conv(x, avg, None, sh1); d = self.sub(x, mu, sh); sq = self.mul(d, d, sh)
        var = self.conv(sq, avg, None, sh1); ve = self.addt(var, self.c(np.array([eps], np.float32)), sh1)
        sd = self.add(BO.SQRT, [ve], sh1); n = self.div(d, sd, sh)
        return self.addt(self.mul(n, self.c(g.astype(np.float32)), sh), self.c(b.astype(np.float32)), sh)

    def bmm(self, a, b, shape, adj_y=False):
        o = S.BatchMatMulOptionsT(); o.adjX = False; o.adjY = adj_y
        return self.add(BO.BATCH_MATMUL, [a, b], shape, OPT.BatchMatMulOptions, o)

    def softmax(self, x, shape):
        o = S.SoftmaxOptionsT(); o.beta = 1.0
        return self.add(BO.SOFTMAX, [x], shape, OPT.SoftmaxOptions, o)


def step_neck(m, heads=8, head='bmm'):
    sg = m.subgraphs[0]; ops = sg.operators
    # locate the region: AVERAGE_POOL output -> end
    k_pool = [k for k, o in enumerate(ops) if E.code_of(m, o) == BO.AVERAGE_POOL_2D][0]
    pooled = ops[k_pool].outputs[0]                       # [1,1,T,480]
    T = int(sg.tensors[pooled].shape[2]); assert sg.tensors[pooled].shape[1] == 1
    # constants, read by tensor name from the original neck ops (matmul weights are [in,out])
    cst = {}
    for o in ops[k_pool + 1:]:
        for i in o.inputs:
            if i >= 0 and sg.tensors[i].buffer and m.buffers[sg.tensors[i].buffer].data is not None and len(m.buffers[sg.tensors[i].buffer].data) \
               and sg.tensors[i].type == S.TensorType.FLOAT32:
                cst[i] = E.get_const(m, i)
    def op_by(code, nth):
        return [o for o in ops[k_pool + 1:] if E.code_of(m, o) == code][nth]
    # --- the first two (conv 480->60 [1x3], swish, conv 60->120, swish) stay as they are: ops after the 4 transposes/reshapes
    convs = [o for o in ops[k_pool + 1:] if E.code_of(m, o) == BO.CONV_2D]
    assert len(convs) == 5, len(convs)
    b = B(m, T)
    # keep conv1 (1x3) + swish, conv2 + swish exactly, but reading `pooled` directly
    keep = []
    def clone_conv(o, x, shape):
        c2 = E.op(m, BO.CONV_2D, [x, o.inputs[1], o.inputs[2]], [b.t(shape, "cv")], OPT.Conv2DOptions, o.builtinOptions)
        b.ops.append(c2); return c2.outputs[0]
    x = clone_conv(convs[0], pooled, [1, 1, T, 60]); x = b.swish(x, [1, 1, T, 60])
    x = clone_conv(convs[1], x, [1, 1, T, 120]); x = b.swish(x, [1, 1, T, 120])
    C = 120; sh = [1, 1, T, C]
    # the neck's matmul/LN constants by their order of appearance
    bms = [o for o in ops[k_pool + 1:] if E.code_of(m, o) == BO.BATCH_MATMUL]
    # BATCH_MATMUL order: qkv1, qk1, av1, proj1, fc1_1, fc2_1, qkv2, qk2, av2, proj2, fc1_2, fc2_2, classifier  (13)
    assert len(bms) == 13
    def wb(o):   # weight const (second input), bias const = the ADD that follows
        w = cst[o.inputs[1]]
        nxt = [p for p in ops if o.outputs[0] in p.inputs and E.code_of(m, p) == BO.ADD][0]
        bi = cst[[i for i in nxt.inputs if i != o.outputs[0]][0]]
        return w, bi
    order = {"qkv": [0, 6], "proj": [3, 9], "fc1": [4, 10], "fc2": [5, 11]}
    lns = [o for o in ops[k_pool + 1:] if E.code_of(m, o) == BO.SQRT]   # 5 layer norms: pre-attn1, pre-mlp1, pre-attn2... see below
    def ln_consts(k):
        """gamma, beta, eps of the k-th layer norm (SQRT op k): DIV -> MUL(gamma) -> ADD(beta)"""
        sq = lns[k]; div = [p for p in ops if sq.outputs[0] in p.inputs][0]
        mul = [p for p in ops if div.outputs[0] in p.inputs][0]; add = [p for p in ops if mul.outputs[0] in p.inputs][0]
        g = cst[[i for i in mul.inputs if i != div.outputs[0]][0]]; be = cst[[i for i in add.inputs if i != mul.outputs[0]][0]]
        eps_add = [p for p in ops if sq.inputs[0] in p.outputs][0]
        eps = float(cst[[i for i in eps_add.inputs if i in cst][0]][0])
        return g, be, eps
    scale = float(cst[[i for o in ops if E.code_of(m, o) == BO.MUL for i in o.inputs if i in cst and cst[i].shape == (1,) and abs(cst[i][0] - 15 ** -0.5) < 1e-6][0]][0])
    hd = C // heads
    for blk in range(2):
        g1, be1, e1 = ln_consts(blk * 2)
        h = b.ln(x, g1, be1, e1, C)
        wq, bq = wb(bms[order["qkv"][blk]])
        outs = None
        for hh in range(heads):
            def pr(i, s=1.0):
                c0 = i * C + hh * hd
                y = b.conv(h, wq[:, c0:c0 + hd] * s, bq[c0:c0 + hd] * s, [1, 1, T, hd])
                return b.reshape(y, [1, T, hd])
            q, k, v = pr(0, scale), pr(1), pr(2)
            a = b.softmax(b.bmm(q, k, [1, T, T], adj_y=True), [1, T, T])
            o = b.reshape(b.bmm(a, v, [1, T, hd]), [1, 1, T, hd])
            wp, bp = wb(bms[order["proj"][blk]])
            p = b.conv(o, wp[hh * hd:(hh + 1) * hd], None, sh)
            outs = p if outs is None else b.addt(outs, p, sh)
        outs = b.addt(outs, b.c(bp.astype(np.float32)), sh)
        x = b.addt(x, outs, sh)
        g2, be2, e2 = ln_consts(blk * 2 + 1)
        h = b.ln(x, g2, be2, e2, C)
        w1, b1 = wb(bms[order["fc1"][blk]]); w2, b2 = wb(bms[order["fc2"][blk]])
        y = b.swish(b.conv(h, w1, b1, [1, 1, T, w1.shape[1]]), [1, 1, T, w1.shape[1]])
        y = b.conv(y, w2, b2, sh)
        x = b.addt(x, y, sh)
    g, be, e = ln_consts(4)
    h = b.ln(x, g, be, e, C)
    y = clone_conv(convs[2], h, [1, 1, T, 480]); y = b.swish(y, [1, 1, T, 480])
    cat = S.ConcatenationOptionsT(); cat.axis = 3; cat.fusedActivationFunction = 0
    z = b.add(BO.CONCATENATION, [pooled, y], [1, 1, T, 960], OPT.ConcatenationOptions, cat)
    z = clone_conv(convs[3], z, [1, 1, T, 60]); z = b.swish(z, [1, 1, T, 60])
    z = clone_conv(convs[4], z, [1, 1, T, 120]); z = b.swish(z, [1, 1, T, 120])
    wc, bc = wb(bms[12])
    Nc = wc.shape[1]
    if head == 'bmm':      # logits [1,T,N]: plain BATCH_MATMUL against the constant [C,N] weights (one conv with 18385 outputs does not compile)
        zz = b.reshape(z, [1, T, C])
        final = b.addt(b.bmm(zz, b.c(wc.astype(np.float32)), [1, T, Nc]), b.c(bc.astype(np.float32)), [1, T, Nc])
    elif head == 'bmmT':   # logits [1,N,T] (classes first)
        zz = b.reshape(z, [1, T, C])
        final = b.addt(b.bmm(b.c(np.ascontiguousarray(wc.T[None].astype(np.float32))), zz, [1, Nc, T], adj_y=True), b.c(bc.astype(np.float32).reshape(1, Nc, 1)), [1, Nc, T])
    else:                  # conv3: three 1x1 convs of ~6128 outputs, concatenated
        cuts = [0, Nc // 3, 2 * (Nc // 3), Nc]
        parts = [b.conv(z, wc[:, cuts[i]:cuts[i + 1]], bc[cuts[i]:cuts[i + 1]], [1, 1, T, cuts[i + 1] - cuts[i]]) for i in range(3)]
        cat2 = S.ConcatenationOptionsT(); cat2.axis = 3; cat2.fusedActivationFunction = 0
        final = b.add(BO.CONCATENATION, parts, [1, 1, T, Nc], OPT.ConcatenationOptions, cat2)
    sg.operators = ops[:k_pool + 1] + b.ops
    sg.outputs = [final]
    return len(b.ops)


if __name__ == "__main__":
    a = sys.argv[1:]
    src, dst = a[0], a[1]
    steps = "relu01,drop_transposes,neck".split(",")
    if "--steps" in a: steps = a[a.index("--steps") + 1].split(",")
    m = E.load(src)
    fn = {"relu01": D.step_relu01, "drop_transposes": lambda mm: D.step_drop_transposes(mm, BO.AVERAGE_POOL_2D), "neck": step_neck, "neck_bmmT": lambda mm: step_neck(mm, head='bmmT'), "neck_conv3": lambda mm: step_neck(mm, head='conv3'), "fold_add": D.step_fold_add}
    for s in steps:
        print(s, "->", fn[s](m), "ops now", len(m.subgraphs[0].operators))
    E.prune_unused(m)
    E.save(m, dst)
