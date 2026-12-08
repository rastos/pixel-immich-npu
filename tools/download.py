"""Fetch the public inputs into $NPU_WORK (default: work): ONNX models (hash-checked), TFLite 2.16.1 AAR and headers."""
import hashlib, os, shutil, subprocess, sys, urllib.request, zipfile
from pathlib import Path
from huggingface_hub import snapshot_download
W = Path(os.environ.get("NPU_WORK", "work")); W.mkdir(parents=True, exist_ok=True)
OCR = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/"
AAR = "https://repo1.maven.org/maven2/org/tensorflow/tensorflow-lite/2.16.1/tensorflow-lite-2.16.1.aar"
def check(p, want):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24): h.update(b)
    if h.hexdigest() != want: sys.exit(f"STOP: {p} has sha256 {h.hexdigest()}, expected {want}")
def get(url, p, want):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists(): urllib.request.urlretrieve(url, p)
    check(p, want)
snapshot_download("immich-app/ViT-SO400M-16-SigLIP2-384__webli", local_dir=W / "siglip_hf", allow_patterns=["config.json", "visual/*", "textual/*"], ignore_patterns=["*.rknn", "*.armnn", "*/rknpu/*", "*/fp16/*"])
check(W / "siglip_hf/visual/model.onnx", "c801892ee1737a913b729ac19f4b1ed69bbcc80755b568e7cd8266e9c8f32b6e")
check(W / "siglip_hf/textual/text.token_embedding.weight", "2881ff04ecbfda40bdc8d59ca4efaec8f1c0ca9fc6204e078544f063f0986e62")
snapshot_download("immich-app/buffalo_l", local_dir=W / "dl_onnx/buffalo_l", allow_patterns=["detection/model.onnx", "recognition/model.onnx"])
check(W / "dl_onnx/buffalo_l/detection/model.onnx", "a1b3da44d0399b154ca1dd84363b176e68bd99429c409185733f9c43334b8470")
check(W / "dl_onnx/buffalo_l/recognition/model.onnx", "debd594728efbf7ff5f7bb334d524ba606bcd30aca267fb7147d2cc26f514879")
get(OCR + "det/ch_PP-OCRv5_det_mobile.onnx", W / "dl_onnx/ocr/det.onnx", "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae")
get(OCR + "rec/ch_PP-OCRv5_rec_mobile.onnx", W / "dl_onnx/ocr/rec.onnx", "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5")
A = W / "tflite_aar"
get(AAR, A / "tflite.aar", "34b065817e294e7dd3569504e8b9454938ceae453b6a459da54d5f6e45d3c94e")
zipfile.ZipFile(A / "tflite.aar").extractall(A / "x")
subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "fetch_headers.py")], cwd=A, check=True)
