"""Small helpers to rewrite operators inside a TFLite flatbuffer (Task 7).  Uses tfl_cut.load/save (object API)."""
from __future__ import annotations
import numpy as np
from tensorflow.lite.python import schema_py_generated as S
from tfl_cut import load, save, cut_model  # noqa: F401

BO = S.BuiltinOperator
OPT = S.BuiltinOptions


def opcode(m, code, version=1):
    for i, c in enumerate(m.operatorCodes):
        if max(c.builtinCode, c.deprecatedBuiltinCode) == code:
            return i
    c = S.OperatorCodeT()
    c.builtinCode = code
    c.deprecatedBuiltinCode = min(code, 127)
    c.version = version
    m.operatorCodes.append(c)
    return len(m.operatorCodes) - 1


def const(m, name, arr):
    arr = np.ascontiguousarray(arr)
    b = S.BufferT(); b.data = np.frombuffer(arr.tobytes(), np.uint8)
    m.buffers.append(b)
    t = S.TensorT(); t.name = name.encode(); t.shape = list(arr.shape)
    t.type = {np.dtype('float32'): S.TensorType.FLOAT32, np.dtype('int32'): S.TensorType.INT32}[arr.dtype]
    t.buffer = len(m.buffers) - 1
    m.subgraphs[0].tensors.append(t)
    return len(m.subgraphs[0].tensors) - 1


def tensor(m, name, shape):
    t = S.TensorT(); t.name = name.encode(); t.shape = list(shape); t.type = S.TensorType.FLOAT32; t.buffer = 0
    m.subgraphs[0].tensors.append(t)
    return len(m.subgraphs[0].tensors) - 1


def op(m, code, inputs, outputs, opts_type=None, opts=None, version=1):
    o = S.OperatorT()
    o.opcodeIndex = opcode(m, code, version)
    o.inputs = list(inputs); o.outputs = list(outputs)
    if opts_type is not None:
        o.builtinOptionsType = opts_type; o.builtinOptions = opts
    return o


def get_const(m, ti):
    t = m.subgraphs[0].tensors[ti]
    return np.frombuffer(bytes(m.buffers[t.buffer].data), np.float32).reshape(list(t.shape)).copy()


def set_const(m, ti, arr):
    t = m.subgraphs[0].tensors[ti]
    m.buffers[t.buffer].data = np.frombuffer(np.ascontiguousarray(arr, np.float32).tobytes(), np.uint8)
    t.shape = list(arr.shape)


def code_of(m, o):
    c = m.operatorCodes[o.opcodeIndex]
    return max(c.builtinCode, c.deprecatedBuiltinCode)


def prune_unused(m):
    """Drop tensors/buffers no operator or graph input/output refers to is NOT done (indices would shift);
    only empties the data of unreferenced buffers so the file stays small."""
    sg = m.subgraphs[0]
    used = set(sg.inputs) | set(sg.outputs)
    for o in sg.operators:
        used.update(i for i in list(o.inputs) + list(o.outputs) if i >= 0)
    for i, t in enumerate(sg.tensors):
        if i not in used and t.buffer:
            m.buffers[t.buffer].data = None


def get_const_i(m, ti):
    t = m.subgraphs[0].tensors[ti]
    return np.frombuffer(bytes(m.buffers[t.buffer].data), np.int32).copy()


def set_const_i(m, ti, vals):
    t = m.subgraphs[0].tensors[ti]
    a = np.asarray(vals, np.int32)
    m.buffers[t.buffer].data = np.frombuffer(a.tobytes(), np.uint8); t.shape = list(a.shape)
