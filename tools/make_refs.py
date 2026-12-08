"""Reference inputs and outputs of the original SigLIP2 ONNX models (PC CPU), read by phone/npu_server/make_canaries.py."""
import glob, json, os, string
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer
W = Path(os.environ.get("NPU_WORK", "work")); R, T = W / "siglip_work/ref", W / "siglip_work/tref"
R.mkdir(parents=True, exist_ok=True); T.mkdir(parents=True, exist_ok=True)
CPU = ["CPUExecutionProvider"]
imgs = [p for k in ("faces", "text") for p in sorted(glob.glob(str(W / "dl_images" / k / "*.jpg")))[:12]]
assert len(imgs) == 24, "need 12 photos of each kind from fetch_images.py"
s = ort.InferenceSession(str(W / "siglip_hf/visual/model.onnx"), providers=CPU); emb = []
for i, p in enumerate(imgs):  # Immich preprocessing: squash to 384x384, bicubic, mean = std = 0.5
    im = Image.open(p).convert("RGB").resize((384, 384), resample=Image.Resampling.BICUBIC)
    x = np.ascontiguousarray((np.asarray(im, np.float32) / 255.0 * 2 - 1).transpose(2, 0, 1)[None])
    np.save(R / f"in_{i:02d}.npy", x); emb.append(s.run(["embedding"], {"image": x})[0][0])
np.save(R / "emb_ref.npy", np.stack(emb)); del s
Q = ["a dog playing in the snow", "birthday cake with candles", "sunset over the ocean", "two people shaking hands", "a red car parked in front of a house"]
D = W / "siglip_hf/textual"; pad = json.load(open(D / "tokenizer_config.json", encoding="utf-8"))["pad_token"]
tok = Tokenizer.from_file(str(D / "tokenizer.json"))
tok.enable_padding(length=64, pad_token=pad, pad_id=tok.token_to_id(pad)); tok.enable_truncation(max_length=64)
strip = str.maketrans("", "", string.punctuation)
ids = np.array([tok.encode(" ".join(q.split()).translate(strip).lower()).ids for q in Q], np.int32)
s = ort.InferenceSession(str(D / "model.onnx"), providers=CPU)
np.save(T / "ids.npy", ids); np.save(T / "emb_ref.npy", np.stack([s.run(["embedding"], {"text": ids[i:i + 1]})[0][0] for i in range(len(ids))]))
