"""
Pillow's Image.resize for RGB pictures with the same pixels, faster (Pillow has no NEON in its 8-bit resampling).
Installed as immich_ml/fastresize.py, next to libfastresize.so (see install.sh and fastresize.c).

The coefficients are made like Pillow's precompute_coeffs and normalize_coeffs_8bpc, in double precision with `math`.
Where the CPU has the dot product instructions (asimddp, read from /proc/cpuinfo) the library also gets the coefficients cut into
three signed bytes (_planes) and uses SDOT; the result is the same sum modulo 2^32.
Safety net: the first picture of every new (size in, size out, filter) is resized both ways; if one byte differs, or the
library is missing, Pillow does that size from then on and one warning is logged.
"""

from __future__ import annotations

import ctypes
import math
import platform
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

from immich_ml.config import log

PRECISION_BITS = 32 - 8 - 2
SUPPORT = {Image.Resampling.BILINEAR: 1.0, Image.Resampling.BICUBIC: 2.0, Image.Resampling.LANCZOS: 3.0}
MAX_AXES = 256


def _bilinear(x: float) -> float:
    x = -x if x < 0.0 else x
    return 1.0 - x if x < 1.0 else 0.0


def _bicubic(x: float) -> float:
    x = -x if x < 0.0 else x
    if x < 1.0:
        return ((-0.5 + 2.0) * x - (-0.5 + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5) * x + 8) * x - 4) * -0.5
    return 0.0


def _sinc(x: float) -> float:
    if x == 0.0:
        return 1.0
    x = x * math.pi
    return math.sin(x) / x


def _lanczos(x: float) -> float:
    return _sinc(x) * _sinc(x / 3) if -3.0 <= x < 3.0 else 0.0


FILTERS = {Image.Resampling.BILINEAR: _bilinear, Image.Resampling.BICUBIC: _bicubic, Image.Resampling.LANCZOS: _lanczos}


def _dotprod() -> bool:
    try:
        with open("/proc/cpuinfo") as f:
            return platform.machine() == "aarch64" and any("asimddp" in line.split() for line in f if line.startswith("Features"))
    except OSError:
        return False


DOTPROD = _dotprod()


def _planes(kk: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Coefficients cut into three signed bytes for the SDOT code in fastresize.c: 16 bytes per output pixel and group of
    four taps (the bytes of the four taps for k0, k1, k2 and four spare), the start value, and groups; None if one does
    not fit."""
    k = kk.astype(np.int64)
    k0 = ((k + 128) & 255) - 128
    rest = (k - k0) >> 8
    k1 = ((rest + 128) & 255) - 128
    k2 = (rest - k1) >> 8
    if k2.min() < -128 or k2.max() > 127:
        return None
    size_out, ksize = kk.shape
    groups = (ksize + 3) // 4
    n = bounds[:, 1].astype(np.int64)
    plane = np.zeros((size_out, groups, 4, 4), dtype=np.int8)
    rows = np.arange(size_out)[:, None]
    for g in range(groups):
        start = np.minimum(4 * g, n - 4)
        taps = np.clip(start[:, None] + np.arange(4), 0, ksize - 1)
        live = ((start[:, None] + np.arange(4)) >= 4 * g) & (g * 4 < n)[:, None] & (n >= 4)[:, None]
        for i, kp in enumerate((k0, k1, k2)):
            plane[:, g, i, :] = np.where(live, kp[rows, taps], 0)
    bias = ((1 << (PRECISION_BITS - 1)) + 128 * k.sum(axis=1)) & 0xFFFFFFFF
    return plane, bias.astype(np.uint32).view(np.int32), groups


class Axis:
    """What one direction of one resize needs: taps per output pixel, bounds, int32 coefficients, rows the pass reads."""

    def __init__(self, size_in: int, size_out: int, resample: Image.Resampling) -> None:
        func, scale = FILTERS[resample], size_in / size_out  # Pillow's box is (0, size_in): the same double division
        filterscale = max(scale, 1.0)
        support = SUPPORT[resample] * filterscale
        self.ksize = math.ceil(support) * 2 + 1
        bounds = np.zeros((size_out, 2), dtype=np.int32)
        kk = np.zeros((size_out, self.ksize), dtype=np.int32)
        ss = 1.0 / filterscale
        for xx in range(size_out):
            center = (xx + 0.5) * scale
            xmin = max(int(center - support + 0.5), 0)
            xmax = min(int(center + support + 0.5), size_in) - xmin
            weights = [func((x + xmin - center + 0.5) * ss) for x in range(xmax)]
            total = 0.0
            for w in weights:  # one after the other like Pillow's ww += w (sum() adds with compensation)
                total += w
            row = []
            for w in weights:
                if total != 0.0:
                    w /= total
                row.append(int(-0.5 + w * (1 << PRECISION_BITS)) if w < 0 else int(0.5 + w * (1 << PRECISION_BITS)))
            kk[xx, :xmax] = row
            bounds[xx] = xmin, xmax
        self.kk = kk
        self.first = int(bounds[0, 0])
        self.last = int(bounds[-1, 0] + bounds[-1, 1])
        self.bounds = bounds
        self.shifted = bounds.copy()
        self.shifted[:, 0] -= self.first
        self.planes = _planes(kk, bounds) if DOTPROD else None


def _load() -> ctypes.CDLL | None:
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name("libfastresize.so")))
        lib.fastresize_rgb.restype = ctypes.c_int
        lib.fastresize_rgb.argtypes = [
            ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ]  # fmt: skip
        return lib
    except (OSError, AttributeError) as e:
        log.warning(f"fastresize library not usable, Pillow resizes: {e}")
        return None


_lib = _load()
_axes: OrderedDict[tuple[int, int, Image.Resampling], Axis] = OrderedDict()
_checked: dict[tuple[int, int, int, int, Image.Resampling], bool] = {}  # size pair -> the library matched Pillow
_lock = threading.Lock()


class _ArrowSchema(ctypes.Structure):
    pass


class _ArrowArray(ctypes.Structure):
    pass


_ArrowSchema._fields_ = [("format", ctypes.c_char_p), ("name", ctypes.c_char_p), ("metadata", ctypes.c_char_p),
                         ("flags", ctypes.c_int64), ("n_children", ctypes.c_int64),
                         ("children", ctypes.POINTER(ctypes.POINTER(_ArrowSchema))),
                         ("dictionary", ctypes.c_void_p), ("release", ctypes.c_void_p),
                         ("private_data", ctypes.c_void_p)]  # fmt: skip
_ArrowArray._fields_ = [("length", ctypes.c_int64), ("null_count", ctypes.c_int64), ("offset", ctypes.c_int64),
                        ("n_buffers", ctypes.c_int64), ("n_children", ctypes.c_int64),
                        ("buffers", ctypes.POINTER(ctypes.c_void_p)),
                        ("children", ctypes.POINTER(ctypes.POINTER(_ArrowArray))),
                        ("dictionary", ctypes.c_void_p), ("release", ctypes.c_void_p),
                        ("private_data", ctypes.c_void_p)]  # fmt: skip
_capsule = ctypes.pythonapi.PyCapsule_GetPointer
_capsule.restype, _capsule.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]


def _pixels(img: Image.Image, owner: list[object]) -> tuple[int, int, int] | None:
    """Address, row length in bytes and bytes per pixel of the picture's own memory (Pillow's Arrow export: four bytes
    per pixel, one block), or None.  `owner` takes what keeps the memory alive."""
    try:
        schema, array = img.__arrow_c_array__()
        owner += [schema, array]
        sch = ctypes.cast(_capsule(schema, b"arrow_schema"), ctypes.POINTER(_ArrowSchema)).contents
        arr = ctypes.cast(_capsule(array, b"arrow_array"), ctypes.POINTER(_ArrowArray)).contents
        if sch.format != b"+w:4" or arr.n_children != 1 or arr.offset or arr.length != img.width * img.height:
            return None
        child = arr.children[0].contents
        if child.offset or child.length != 4 * arr.length or child.n_buffers != 2 or not child.buffers[1]:
            return None
        return child.buffers[1], 4 * img.width, 4
    except (AttributeError, ValueError, OSError):
        return None


def _axis(size_in: int, size_out: int, resample: Image.Resampling) -> Axis:
    key = (size_in, size_out, resample)
    with _lock:
        axis = _axes.get(key)
        if axis is not None:
            _axes.move_to_end(key)
            return axis
    axis = Axis(*key)
    with _lock:
        _axes[key] = axis
        while len(_axes) > MAX_AXES:
            _axes.popitem(last=False)
    return axis


def _fast(img: Image.Image, width: int, height: int, resample: Image.Resampling) -> np.ndarray | None:
    """The picture resized by the library, or None where it does not apply."""
    if _lib is None or img.mode != "RGB" or resample not in FILTERS or (width, height) == img.size or min(width, height) < 1:
        return None
    ax, ay = _axis(img.width, width, resample), _axis(img.height, height, resample)
    need_h, need_v = width != img.width, height != img.height
    # Pillow runs the vertical pass first when the height shrinks by more than twice what the width does
    vfirst = (img.height - height) > 0 and (img.height - height) > (img.width - width) * 2
    if not need_v and (ay.first != 0 or ay.last != img.height):  # a pass alone that would not make the whole picture
        return None
    owner: list[object] = []
    src = _pixels(img, owner) if need_h else None
    if src is None:
        flat = np.asarray(img)  # a copy of three bytes per pixel
        owner.append(flat)
        src = (flat.ctypes.data, 3 * img.width, 3)
    out = np.empty((height, width, 3), dtype=np.uint8)
    if not (need_h and need_v):
        tmp = np.empty(1, dtype=np.uint8)
    elif vfirst:
        tmp = np.empty(height * img.width * src[2], dtype=np.uint8)
    else:
        tmp = np.empty((ay.last - ay.first) * width * 3, dtype=np.uint8)
    hp, hbias, hg = (ax.planes[0].ctypes.data, ax.planes[1].ctypes.data, ax.planes[2]) if ax.planes else (None, None, 0)
    vp, vbias, vg = (ay.planes[0].ctypes.data, ay.planes[1].ctypes.data, ay.planes[2]) if ay.planes else (None, None, 0)
    code = _lib.fastresize_rgb(
        src[0], src[1], src[2], img.width, out.ctypes.data, width, height, tmp.ctypes.data, ay.first, ay.last,
        need_h, ax.kk.ctypes.data, ax.bounds.ctypes.data, ax.ksize,
        need_v, ay.kk.ctypes.data, (ay.bounds if vfirst or not need_h else ay.shifted).ctypes.data, ay.ksize, vfirst,
        hp, hbias, hg, vp, vbias, vg,
    )  # fmt: skip
    return out if code == 0 else None


def resize(img: Image.Image, width: int, height: int, resample: Image.Resampling) -> np.ndarray:
    """What np.asarray(img.resize((width, height), resample)) gives (img in RGB), as an array of rows x width x 3."""
    key = (img.width, img.height, width, height, resample)
    if _checked.get(key) is not False:
        result = _fast(img, width, height, resample)
        if result is not None and _checked.get(key):
            return result
        if result is not None:
            expected = np.asarray(img.resize((width, height), resample=resample))
            if np.array_equal(expected, result):
                _checked[key] = True
                return result
            log.warning(f"fastresize differs from Pillow for {img.size} to {(width, height)} {resample.name}: Pillow resizes it")
            _checked[key] = False
            return expected
        _checked[key] = False  # not used for this one: no check, no second try
        if len(_checked) > 4096:
            _checked.clear()
    return np.asarray(img.resize((width, height), resample=resample))
