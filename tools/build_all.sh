#!/usr/bin/env bash
# PC side, from the repo root, venv active: downloads, converts all models, collects everything the phone needs in $NPU_WORK/phone.
set -euo pipefail
export NPU_WORK="${NPU_WORK:-$PWD/work}" TF_CPP_MIN_LOG_LEVEL=2 PYTHONUTF8=1
T="$PWD/tools"; W="$NPU_WORK"; OUT="$W/phone/server"
mkdir -p "$W/ocr" "$W/conv" "$W/models" "$OUT/models" "$OUT/canary" "$OUT/inc" "$OUT/lib" "$OUT/cache" "$OUT/log"
python "$T/download.py"
for k in faces text; do [ -d "$W/dl_images/$k" ] || python "$T/fetch_images.py" "$W/dl_images/$k" $k; done
python "$T/prep_data.py" "$W/dl_onnx" "$W/dl_images" "$W/data"
python "$T/make_refs.py"
# search: SigLIP2 image and text, rebuilt block by block from the ONNX weights
python "$T/siglip_extract_weights.py"; python "$T/siglip_text_extract.py"
python "$T/siglip_real.py" build "$W/siglip_work/m" fp32;  python "$T/siglip_real.py" chain "$W/siglip_work/m" fp32
python "$T/siglip_text.py" build "$W/siglip_work/tm" fp32; python "$T/siglip_text.py" chain "$W/siglip_work/tm" fp32
cp "$W"/siglip_work/m/piece_[ABCD]_fp32.tflite "$W"/siglip_work/tm/piece_T[ABC]_fp32.tflite "$W/siglip_hf/textual/text.token_embedding.weight" "$OUT/models/"
# faces
python "$T/convert_cnn.py" "$W" fp face_det face_rec
cp "$W/models/face_det_fp32.tflite" "$W/models/face_rec_fp32.tflite" "$OUT/models/"
# OCR
conv() { # det|rec H W name
  python "$T/fixshape.py" "$1" "$2" "$3" "$W/ocr/$4.onnx"
  onnx2tf -tb flatbuffer_direct -i "$W/ocr/$4.onnx" -o "$W/ocr/fd_$4" -n
}
for hw in 736x736 992x736 1120x736 1472x736 736x992 736x1120 736x1472; do
  n=ocr_det_$hw; conv det ${hw%x*} ${hw#*x} $n
  python "$T/ocr_det_rewrite.py" "$W/ocr/fd_$n/${n}_float32.tflite" "$OUT/models/$n.tflite"
done
for w in 224 320 448 640 960 1280; do
  n=ocr_rec_$w; conv rec 48 $w $n
  python "$T/ocr_rec_rewrite.py" "$W/ocr/fd_$n/${n}_float32.tflite" "$W/ocr/$n.tflite" --steps relu01,drop_transposes,neck_bmmT
  if [ $w = 640 ]; then python "$T/ocr_rec_slicecls.py" "$W/ocr/$n.tflite" "$OUT/models/$n.tflite" 40 concat  # whole does not compile
  else cp "$W/ocr/$n.tflite" "$OUT/models/"; fi
done
# known-input checks, TFLite library and headers, server source
python phone/npu_server/make_canaries.py --out "$W/server_work"
cp "$W"/server_work/canary/* "$OUT/canary/"
cp -r "$W"/tflite_aar/x/headers/* "$OUT/inc/"; cp "$W/tflite_aar/x/jni/arm64-v8a/libtensorflowlite_jni.so" "$OUT/lib/"
cp phone/npu_server/{npu_server.cc,sockcat.cc,build.sh,start.sh,models.json} "$OUT/"
cp -r phone/immich_ml_npu "$W/phone/"; cp phone/deploy.sh "$W/phone/"
(cd "$OUT/models" && sha256sum -c "$OLDPWD/models.sha256") || echo "NOTE: some hashes differ from the reference build; the server's start check decides."
echo "BUILT: copy the contents of $W/phone to ~/npu on the phone, then run: bash ~/npu/deploy.sh"
