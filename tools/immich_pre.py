"""Immich-style pre/post processing, re-implemented from immich_ml/models/{facial_recognition,ocr} (legacy ONNX path,
session.normalizes_input == False). Used to build real calibration / test tensors for the converted models.
All tensors returned here are NCHW float32 exactly as the ONNX models take them."""
import math
import cv2
import numpy as np
from PIL import Image
from immich_postprocess import DBPostProcess

FACE_DET = 640
ALIGNED = 112
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655],
                        [70.7299, 92.2041]], dtype=np.float32)
STRIDES = (8, 16, 32)


def load_rgb(path):
    im = Image.open(path); im.load()
    return im.convert("RGB")


# ---- faces -------------------------------------------------------------------------------------------------
def letterbox(image, size):
    image = np.asarray(image)
    h, w = image.shape[:2]
    if h > w:
        nh, nw = size, int(size * w / h)
    else:
        nw, nh = size, int(size * h / w)
    canvas = np.zeros((size, size, 3), np.uint8)
    cv2.resize(image, (nw, nh), dst=canvas[:nh, :nw])
    return canvas, nh / h


def face_det_input(pil):
    """RGB letterbox 640 (zero padded), (x-127.5)/128, CHW."""
    canvas, scale = letterbox(pil, FACE_DET)
    blob = ((canvas.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(blob), scale


def _centers(size, stride):
    ys, xs = np.mgrid[: size // stride, : size // stride]
    c = np.stack([xs, ys], -1, dtype=np.float32).reshape(-1, 2) * stride
    return np.repeat(c, 2, axis=0)


def decode_scrfd(heads, size=FACE_DET):
    scores, boxes, kps = [], [], []
    for lvl, s in enumerate(STRIDES):
        c = _centers(size, s)
        d = heads[lvl + 3].reshape(-1, 4) * s
        o = heads[lvl + 6].reshape(-1, 10) * s
        scores.append(heads[lvl].reshape(-1))
        boxes.append(np.concatenate([c - d[:, :2], c + d[:, 2:]], 1))
        kps.append(np.tile(c, 5) + o)
    return np.concatenate(scores), np.concatenate(boxes), np.concatenate(kps)


def nms(boxes, scores, thr=0.4):
    wh = np.column_stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]])
    keep = cv2.dnn.NMSBoxes(wh.tolist(), scores.tolist(), 0.0, thr)
    return np.asarray(keep, dtype=np.intp).reshape(-1)


def detect_faces(heads, scale, min_score=0.7):
    s, b, k = decode_scrfd(heads)
    m = s >= min_score
    s, b, k = s[m], b[m] / scale, k[m] / scale
    if len(s) == 0:
        return s, b, k.reshape(-1, 5, 2)
    keep = nms(b, s)
    return s[keep], b[keep], k[keep].reshape(-1, 5, 2)


def umeyama(src, dst):
    sm, dm = src.mean(0), dst.mean(0)
    sc, dc = src - sm, dst - dm
    cov = dc.T @ sc / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    diag = np.diag([1.0, d])
    rot = u @ diag @ vt
    scale = np.trace(np.diag(s) @ diag) / (sc ** 2).sum() * len(src)
    tr = dm - scale * rot @ sm
    return np.hstack([scale * rot, tr[:, None]], dtype=np.float32)


def align_face(rgb_u8, kps):
    crop = np.empty((ALIGNED, ALIGNED, 3), np.uint8)
    cv2.warpAffine(rgb_u8, umeyama(kps.astype(np.float32), ARCFACE_DST), (ALIGNED, ALIGNED), dst=crop)
    return crop


def face_rec_input(crop_u8):
    """(x-127.5)/127.5, RGB, CHW (Immich: normalize(mean=127.5, std=127.5))."""
    return np.ascontiguousarray(((crop_u8.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None])


# ---- OCR ---------------------------------------------------------------------------------------------------
OCR_DET = 736
OCR_REC_H, OCR_REC_W = 48, 320
_DB = DBPostProcess(thresh=0.3, max_candidates=1000, unclip_ratio=1.6, use_dilation=True)


def _r32(v):
    return int(round(v / 32) * 32)


def ocr_det_input(pil, max_resolution=OCR_DET):
    """Immich TextDetector._transform with a fixed OCR_DET x OCR_DET canvas: short side -> max_resolution (never
    upscaled), multiples of 32, shrunk to fit the canvas, LANCZOS, BGR plane order, x/127.5 - 1, pad = -1."""
    w, h = pil.size
    ratio = min(max_resolution / min(h, w), 1.0)
    ch, cw = max(_r32(h * ratio), 32), max(_r32(w * ratio), 32)
    sc = min(OCR_DET / ch, OCR_DET / cw, 1.0)
    ch = min(max(_r32(ch * sc), 32), OCR_DET)
    cw = min(max(_r32(cw * sc), 32), OCR_DET)
    arr = np.asarray(pil.resize((cw, ch), resample=Image.Resampling.LANCZOS))
    out = np.full((1, 3, OCR_DET, OCR_DET), -1.0, np.float32)
    for c in range(3):
        out[0, 2 - c, :ch, :cw] = arr[:, :, c] * np.float32(1 / 127.5) - 1.0
    return out, (ch, cw)


def ocr_boxes(prob_map, content, size_hw, min_score=0.5):
    probs = prob_map[: content[0], : content[1]]
    return _DB(probs, size_hw, min_score)


def _persp(src, dst):
    A = np.zeros((8, 8), np.float32); b = np.empty((8, 1), np.float32)
    x, y, u, v = src[:, 0], src[:, 1], dst[:, 0], dst[:, 1]
    A[::2, 0] = x; A[::2, 1] = y; A[::2, 2] = 1; A[::2, 6] = -u * x; A[::2, 7] = -u * y; b[::2, 0] = u
    A[1::2, 3] = x; A[1::2, 4] = y; A[1::2, 5] = 1; A[1::2, 6] = -v * x; A[1::2, 7] = -v * y; b[1::2, 0] = v
    return np.linalg.solve(A, b)[:, 0]


def text_crop(pil, box):
    """Immich TextRecognizer._crop_geometry/_crop for one box (4x2, clockwise from top-left)."""
    w = int(max(np.linalg.norm(box[1] - box[0]), np.linalg.norm(box[2] - box[3])))
    h = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    if w < 1 or h < 1:
        return None
    std = np.zeros((4, 2), np.float32); std[1:3, 0] = w; std[2:4, 1] = h
    crop = pil.transform((w, h), Image.Transform.PERSPECTIVE, _persp(std, box).tolist(), resample=Image.Resampling.BICUBIC)
    upright = h * 2 >= w * 3
    return np.asarray(crop.rotate(90, expand=True) if upright else crop), (h / w if upright else w / h)


def ocr_rec_input(crop_u8, ratio):
    """Height 48, width min(320, ceil(48*ratio)), BGR, x/127.5 - 1, pad 0 (Immich TextRecognizer._predict)."""
    rw = max(1, min(OCR_REC_W, math.ceil(OCR_REC_H * ratio)))
    rs = cv2.resize(crop_u8, (rw, OCR_REC_H))
    out = np.zeros((1, 3, OCR_REC_H, OCR_REC_W), np.float32)
    view = out[0, :, :, :rw]
    np.multiply(rs.transpose(2, 0, 1)[::-1], np.float32(1 / 127.5), out=view)
    view -= 1.0
    return out
