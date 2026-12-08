"""Convert the four Immich CNN models to TFLite.
Usage:  python convert_cnn.py WORK_DIR STAGE [model ...]       (run with the venv-onnx python)
  WORK_DIR contains dl_onnx/ (downloaded ONNX), data/ (prep_data.py output); creates conv/ and models/.
  STAGE = fp    : fix shapes (fix_onnx_shapes.py), onnx2tf tf_converter -> {m}_fp32/fp16.tflite,
                  onnx2tf flatbuffer_direct -> {m}_fp32_alt.tflite (builtin PRELU, fewer TRANSPOSE; its fp16 file is not
                  loadable by stock TFLite kernels and is discarded)
  STAGE = int8  : full-integer quantisation of the tf_converter SavedModel with calibration tensors from data/:
                  int8pc (per-channel, int8 I/O), int8dense (dense layers per-tensor, int8 I/O),
                  int8pt (everything per-tensor, uint8 I/O).
Calibration = data/{m}/calib/*.npy (NCHW float32, transposed to NHWC here); the test split is never read here."""
import glob, os, shutil, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ["face_det", "face_rec", "ocr_det", "ocr_rec"]


def sh(cmd):
    print(">", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode: print(r.stdout[-1500:], r.stderr[-1500:])
    return r.returncode


def stage_fp(work, names):
    py = sys.executable
    fixed = os.path.join(work, "conv", "fixed2")
    sh([py, "-I", "-X", "utf8", os.path.join(HERE, "fix_onnx_shapes.py"), os.path.join(work, "dl_onnx"), fixed])
    onnx2tf = shutil.which("onnx2tf") or os.path.join(os.path.dirname(py), "onnx2tf")
    os.makedirs(os.path.join(work, "models"), exist_ok=True)
    for n in names:
        for tb, pre in (("tf_converter", ""), ("flatbuffer_direct", "fd_")):
            out = os.path.join(work, "conv", pre + n)
            shutil.rmtree(out, ignore_errors=True)
            rc = sh([onnx2tf, "-tb", tb, "-i", os.path.join(fixed, n + ".onnx"), "-o", out, "-n"])
            if rc: print("FAILED", n, tb); continue
            if tb == "tf_converter":
                shutil.copy(os.path.join(out, n + "_float32.tflite"), os.path.join(work, "models", n + "_fp32.tflite"))
                shutil.copy(os.path.join(out, n + "_float16.tflite"), os.path.join(work, "models", n + "_fp16.tflite"))
            else:
                shutil.copy(os.path.join(out, n + "_float32.tflite"), os.path.join(work, "models", n + "_fp32_alt.tflite"))


def stage_int8(work, names):
    import tensorflow as tf
    for n in names:
        files = sorted(glob.glob(os.path.join(work, "data", n, "calib", "*.npy")))
        assert files, n
        def rep(files=files):
            for f in files:
                yield [np.ascontiguousarray(np.transpose(np.load(f), (0, 2, 3, 1)))]
        for variant in ("int8pc", "int8dense", "int8pt"):
            dst = os.path.join(work, "models", f"{n}_{variant}.tflite")
            try:
                c = tf.lite.TFLiteConverter.from_saved_model(os.path.join(work, "conv", n))
                c.optimizations = [tf.lite.Optimize.DEFAULT]
                c.representative_dataset = rep
                c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                io = tf.uint8 if variant == "int8pt" else tf.int8
                c.inference_input_type = io; c.inference_output_type = io
                if variant == "int8dense": c._experimental_disable_per_channel_quantization_for_dense_layers = True
                if variant == "int8pt": c._experimental_disable_per_channel = True
                open(dst, "wb").write(c.convert())
                print("OK", dst, os.path.getsize(dst), flush=True)
            except Exception as e:
                print("FAIL", n, variant, type(e).__name__, str(e)[:400], flush=True)


if __name__ == "__main__":
    work, stage = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or MODELS
    {"fp": stage_fp, "int8": stage_int8}[stage](work, names)
