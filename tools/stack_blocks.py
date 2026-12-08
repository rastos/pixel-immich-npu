"""Chain N copies of a 1-block SigLIP TFLite model into an N-block model by flatbuffer surgery.

Why: building N>=8 blocks through tf.lite.TFLiteConverter needed many GB of RAM (peak 20 GB for N=16 by
GetProcessMemoryInfo), over the 4 GB PC limit.  This copies the 1-block graph N times instead (RAM ~ 2 x file).
Block k+1 reads the activation block k produced (the first op of block k+1 - the input RESHAPE, or QUANTIZE in int8 models - and the last
op of block k are dropped, so the graph has the same operators as a natively built N-block model).  Every copy gets its own copy of the
weight buffers (identical values in every block; speed does not depend on values).

    python bench/stack_blocks.py SRC_1BLK.tflite N OUT.tflite [--keep-ends]

--keep-ends keeps every copy's first/last op (RESHAPE, or QUANTIZE/DEQUANTIZE for int8) so each block
starts from a float activation; used for int8 where dropping them left tensors with mismatched quantization
parameters that the driver refused (OP_FAILED).
"""
from __future__ import annotations

import copy
import sys

import numpy as np
from tensorflow.lite.tools import flatbuffer_utils as fu


def stack(src: str, n: int, out: str, keep_ends: bool = False):
    m = fu.read_model(src)
    sg = m.subgraphs[0]
    ops, tensors = list(sg.operators), list(sg.tensors)
    assert len(sg.inputs) == 1 and len(sg.outputs) == 1
    x_in, y_out = int(sg.inputs[0]), int(sg.outputs[0])
    first = next(o for o in ops if x_in in [int(i) for i in o.inputs])
    last = next(o for o in ops if y_out in [int(i) for i in o.outputs])
    a_t = int(first.outputs[0])      # tensor after the input reshape  (block input, NHWC)
    b_t = int(last.inputs[0])        # tensor before the output reshape (block output)
    body = [copy.deepcopy(o) for o in ops if o is not first and o is not last]  # pristine templates
    first, last = copy.deepcopy(first), copy.deepcopy(last)
    base_nt = len(tensors)
    new_tensors, new_ops, new_buffers = [], [], []
    nbuf0 = len(m.buffers)
    prev_out = None
    prev_y = None
    for k in range(n):
        remap = {}
        for ti, t in enumerate(tensors):
            if keep_ends and ti == x_in:
                remap[ti] = x_in if k == 0 else prev_y
                continue
            if keep_ends and ti == y_out and k == n - 1:
                remap[ti] = y_out
                continue
            if ti in (x_in, y_out) and not keep_ends:
                continue
            if k > 0 and ti == a_t and not keep_ends:
                remap[ti] = prev_out  # block input is the previous block's output
                continue
            if k == 0 and not (keep_ends and ti == y_out):  # in keep_ends mode y_out of a non-last block is a clone
                remap[ti] = ti  # first copy reuses the original tensors/buffers
                continue
            t2 = copy.deepcopy(t)
            t2.name = (t.name or b"") + (b"_b%d" % k)
            if t.buffer and m.buffers[t.buffer].data is not None and len(m.buffers[t.buffer].data) > 0:
                bf = copy.deepcopy(m.buffers[t.buffer])
                bf.data = np.array(bf.data, copy=True)
                new_buffers.append(bf)
                t2.buffer = nbuf0 + len(new_buffers) - 1
            new_tensors.append(t2)
            remap[ti] = base_nt + len(new_tensors) - 1
        if k == 0:
            remap[a_t] = a_t
        prev_y = remap.get(y_out)
        if keep_ends:  # every copy keeps its own first/last op (RESHAPE, or QUANTIZE/DEQUANTIZE in int8 models)
            for o in [copy.deepcopy(first)]:
                o.inputs = np.array([remap.get(int(i), int(i)) for i in o.inputs], dtype=np.int32)
                o.outputs = np.array([remap[int(i)] for i in o.outputs], dtype=np.int32)
                new_ops.append(o)
        for o in body:
            o2 = copy.deepcopy(o)
            o2.inputs = np.array([remap.get(int(i), int(i)) if int(i) >= 0 else -1 for i in o.inputs], dtype=np.int32)
            o2.outputs = np.array([remap[int(i)] for i in o.outputs], dtype=np.int32)
            new_ops.append(o2)
        prev_out = remap[b_t]
        if keep_ends:
            for o in [copy.deepcopy(last)]:
                o.inputs = np.array([remap.get(int(i), int(i)) for i in o.inputs], dtype=np.int32)
                o.outputs = np.array([remap[int(i)] for i in o.outputs], dtype=np.int32)
                new_ops.append(o)
    if keep_ends:
        sg.tensors = tensors + new_tensors
        sg.operators = new_ops
        m.buffers = list(m.buffers) + new_buffers
        fu.write_model(m, out)
        return
    out_reshape = copy.deepcopy(last)
    out_reshape.inputs = np.array([prev_out if int(i) == b_t else int(i) for i in last.inputs], dtype=np.int32)
    sg.tensors = tensors + new_tensors
    sg.operators = [first] + new_ops + [out_reshape]
    m.buffers = list(m.buffers) + new_buffers
    fu.write_model(m, out)


if __name__ == "__main__":
    stack(sys.argv[1], int(sys.argv[2]), sys.argv[3], "--keep-ends" in sys.argv)
