"""Build calibration / held-out test tensors (NCHW float32 .npy, one per sample) from downloaded public images.
Usage: python -I prep_data.py DL_ONNX_DIR IMAGES_DIR DATA_OUT
Face split : images with >=1 detected face; 40 test images (seeded), rest calibration.
OCR split  : images with >=1 text box; 40 test images, rest calibration.
face_rec / ocr_rec samples are crops found by running the ONNX det model + Immich's post-processing."""
import json, os, random, sys
import numpy as np
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import immich_pre as P

dl, imgs, out = sys.argv[1:4]
so = ort.SessionOptions(); so.intra_op_num_threads = 4
def sess(p): return ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
rng = random.Random(1234)

def save(model, split, i, arr):
    d = os.path.join(out, model, split); os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, f"{i:04d}.npy"), arr.astype(np.float32))

# ---------------- faces
fdet = sess(os.path.join(dl, "buffalo_l/detection/model.onnx"))
files = sorted(f for f in os.listdir(os.path.join(imgs, "faces")) if f.endswith(".jpg"))
found = {}
for f in files:
    pil = P.load_rgb(os.path.join(imgs, "faces", f))
    blob, scale = P.face_det_input(pil)
    heads = fdet.run(None, {"input.1": blob})
    s, b, k = P.detect_faces(heads, scale)
    if len(s):
        found[f] = (pil, blob, s, k)
print("face images with >=1 face:", len(found), "of", len(files))
names = sorted(found); rng.shuffle(names)
test_n, cal_n = names[:40], names[40:]
meta = {"faces_test_images": test_n, "faces_calib_images": cal_n[:100]}
for i, f in enumerate(cal_n[:100]): save("face_det", "calib", i, found[f][1])
for i, f in enumerate(test_n): save("face_det", "test", i, found[f][1])
def crops(names, cap):
    res = []
    for f in names:
        pil, _, s, k = found[f]
        arr = np.asarray(pil)
        for kk in k: res.append(P.face_rec_input(P.align_face(arr, kk)))
        if len(res) >= cap: break
    return res[:cap]
cc, tc = crops(cal_n, 300), crops(test_n, 80)
for i, a in enumerate(cc): save("face_rec", "calib", i, a)
for i, a in enumerate(tc): save("face_rec", "test", i, a)
meta["face_rec_counts"] = [len(cc), len(tc)]
print("face_rec calib/test crops", len(cc), len(tc), "| det calib/test", len(cal_n[:100]), len(test_n))
del found

# ---------------- OCR
odet = sess(os.path.join(dl, "ocr/det.onnx"))
files = sorted(f for f in os.listdir(os.path.join(imgs, "text")) if f.endswith(".jpg"))
found = {}
for f in files:
    pil = P.load_rgb(os.path.join(imgs, "text", f))
    if min(pil.size) < 32: continue
    blob, content = P.ocr_det_input(pil)
    prob = odet.run(None, {"x": blob})[0][0, 0]
    boxes, scores = P.ocr_boxes(prob, content, (pil.height, pil.width))
    if len(boxes):
        found[f] = (pil, blob, boxes)
print("text images with >=1 box:", len(found), "of", len(files))
names = sorted(found); rng.shuffle(names)
test_n, cal_n = names[:40], names[40:]
meta["ocr_test_images"] = test_n; meta["ocr_calib_images"] = cal_n[:100]
for i, f in enumerate(cal_n[:100]): save("ocr_det", "calib", i, found[f][1])
for i, f in enumerate(test_n): save("ocr_det", "test", i, found[f][1])
def tcrops(names, cap, per_img=8):
    res = []
    for f in names:
        pil, _, boxes = found[f]
        idx = list(range(len(boxes))); rng.shuffle(idx)
        for j in idx[:per_img]:
            c = P.text_crop(pil, boxes[j])
            if c is None or min(c[0].shape[:2]) < 4: continue
            res.append(P.ocr_rec_input(*c))
        if len(res) >= cap: break
    return res[:cap]
cc, tc = tcrops(cal_n, 300), tcrops(test_n, 80)
for i, a in enumerate(cc): save("ocr_rec", "calib", i, a)
for i, a in enumerate(tc): save("ocr_rec", "test", i, a)
meta["ocr_rec_counts"] = [len(cc), len(tc)]
print("ocr_rec calib/test crops", len(cc), len(tc), "| det calib/test", len(cal_n[:100]), len(test_n))
json.dump(meta, open(os.path.join(out, "split.json"), "w"), indent=1)
