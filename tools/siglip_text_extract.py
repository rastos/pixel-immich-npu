"""Pull the real SigLIP2 text-encoder weights out of the Immich ONNX (graph + external-data files) into npz files.
    venv-onnx python bench/siglip_text_extract.py [TEXTUAL_DIR] [OUT_DIR]
tb_NN.npz: same keys as the visual blocks (qkv_w [in,out] ...; out_proj/text_projection are Gemm transB=1 -> transposed here).
ttail.npz: pos_embed [64,1152], ln_final, text_projection.   The 1.18 GB token table is NOT copied (host-side lookup: tokens_to_embeds)."""
import sys
from pathlib import Path

import numpy as np
import onnx

D = Path(sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("NPU_WORK", "work") + "/siglip_hf/textual"))
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else (__import__("os").environ.get("NPU_WORK", "work") + "/siglip_work/tw"))
OUT.mkdir(parents=True, exist_ok=True)
m = onnx.load(str(D / "model.onnx"), load_external_data=False)
inits = {i.name: i for i in m.graph.initializer}
nodes = {n.name: n for n in m.graph.node}


def arr(name):
    t = inits[name]
    dt = onnx.helper.tensor_dtype_to_np_dtype(t.data_type)
    if t.external_data:
        e = {x.key: x.value for x in t.external_data}
        return np.fromfile(D / e["location"], dtype=dt, offset=int(e.get("offset", 0)), count=int(np.prod(t.dims))).reshape(tuple(t.dims)).astype(np.float32)
    return onnx.numpy_helper.to_array(t).astype(np.float32)


mm = lambda node: arr(nodes[node].input[1])
for b in range(27):
    r = f"text.transformer.resblocks.{b}."
    n = f"/text/transformer/resblocks.{b}/"
    og = [x for x in nodes if x.startswith(n + "attn/") and nodes[x].op_type == "Gemm"]
    proj = arr(r + "attn.out_proj.weight").T.copy()  # Gemm transB=1: y = x W^T + b
    np.savez(OUT / f"tb_{b:02d}.npz", ln1_g=arr(r + "ln_1.weight"), ln1_b=arr(r + "ln_1.bias"), qkv_w=mm(n + "attn/MatMul"), qkv_b=arr(r + "attn.in_proj_bias"),
             proj_w=proj, proj_b=arr(r + "attn.out_proj.bias"), ln2_g=arr(r + "ln_2.weight"), ln2_b=arr(r + "ln_2.bias"),
             fc1_w=mm(n + "mlp/c_fc/MatMul"), fc1_b=arr(r + "mlp.c_fc.bias"), fc2_w=mm(n + "mlp/c_proj/MatMul"), fc2_b=arr(r + "mlp.c_proj.bias"))
    print("block", b, [nodes[x].op_type for x in og], flush=True) if b == 0 else None
pos = arr(nodes["/text/Add"].input[1])
np.savez(OUT / "ttail.npz", pos=pos, lnf_g=arr("text.ln_final.weight"), lnf_b=arr("text.ln_final.bias"), proj_w=arr("text.text_projection.weight").T.copy(),
         proj_b=arr("text.text_projection.bias"))
print("done", pos.shape)
