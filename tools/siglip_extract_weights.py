"""Pull the real SigLIP2 SO400M visual weights out of the Immich ONNX into per-piece .npz files (fp32, (in,out) layout).

    venv-onnx python bench/siglip_extract_weights.py [MODEL.onnx] [OUT_DIR]

blk_NN.npz  -> the keys make_siglip_blocks.make_weights() uses (ln1_g, ln1_b, qkv_w, qkv_b, proj_w, proj_b, ln2_g, ...)
head.npz    -> patch conv kernel [16,16,3,1152] (HWIO), bias, pos_embed [1,24,24,1152]
tail.npz    -> final norm, attention pool (latent, q/kv/proj, norm, mlp)
MatMul weights have anonymous names (onnx::MatMul_NNNN) so they are found through the node that uses them.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("NPU_WORK", "work") + "/siglip_hf/visual/model.onnx"))
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else (__import__("os").environ.get("NPU_WORK", "work") + "/siglip_work/w"))
OUT.mkdir(parents=True, exist_ok=True)
m = onnx.load(str(SRC))
inits = {i.name: i for i in m.graph.initializer}
nodes = {n.name: n for n in m.graph.node}
arr = lambda name: numpy_helper.to_array(inits[name]).astype(np.float32)


def mm(node_name):  # weight of a MatMul node
    return arr(nodes[node_name].input[1])


P = "visual.trunk."
for b in range(27):
    n = "/visual/trunk/blocks/blocks.%d/" % b
    np.savez(OUT / ("blk_%02d.npz" % b),
             ln1_g=arr(f"{P}blocks.{b}.norm1.weight"), ln1_b=arr(f"{P}blocks.{b}.norm1.bias"),
             qkv_w=mm(n + "attn/qkv/MatMul"), qkv_b=arr(f"{P}blocks.{b}.attn.qkv.bias"),
             proj_w=mm(n + "attn/proj/MatMul"), proj_b=arr(f"{P}blocks.{b}.attn.proj.bias"),
             ln2_g=arr(f"{P}blocks.{b}.norm2.weight"), ln2_b=arr(f"{P}blocks.{b}.norm2.bias"),
             fc1_w=mm(n + "mlp/fc1/MatMul"), fc1_b=arr(f"{P}blocks.{b}.mlp.fc1.bias"),
             fc2_w=mm(n + "mlp/fc2/MatMul"), fc2_b=arr(f"{P}blocks.{b}.mlp.fc2.bias"))
    print("block", b, flush=True)
np.savez(OUT / "head.npz", conv_w=arr(P + "patch_embed.proj.weight").transpose(2, 3, 1, 0).copy(), conv_b=arr(P + "patch_embed.proj.bias"),
         pos=arr(P + "pos_embed").reshape(1, 24, 24, 1152))
a = "/visual/trunk/attn_pool/"
np.savez(OUT / "tail.npz", norm_g=arr(P + "norm.weight"), norm_b=arr(P + "norm.bias"), latent=arr(P + "attn_pool.latent"),
         q_w=mm(a + "q/MatMul"), q_b=arr(P + "attn_pool.q.bias"), kv_w=mm(a + "kv/MatMul"), kv_b=arr(P + "attn_pool.kv.bias"),
         proj_w=mm(a + "proj/MatMul"), proj_b=arr(P + "attn_pool.proj.bias"),
         pn_g=arr(P + "attn_pool.norm.weight"), pn_b=arr(P + "attn_pool.norm.bias"),
         fc1_w=mm(a + "mlp/fc1/MatMul"), fc1_b=arr(P + "attn_pool.mlp.fc1.bias"),
         fc2_w=mm(a + "mlp/fc2/MatMul"), fc2_b=arr(P + "attn_pool.mlp.fc2.bias"))
print("done")
