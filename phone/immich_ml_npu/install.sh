#!/data/data/com.termux/files/usr/bin/bash
# Immich ML 3.4.2 with the NPU session, in a Debian trixie arm64 rootfs run by proot (no proot-distro: it would
# force an upgrade of the installed Termux package `ncurses`).
#   install.sh base      Termux side: proot (new packages only, refuses if the simulation shows an upgrade or removal),
#                        Debian rootfs under ~/npu/debian with a checked SHA-256.
#   install.sh debian    inside the rootfs (run through ./run.sh shell): apt packages, Python 3.13 venv, pinned wheels.
#   install.sh app       Immich ML v3.4.2 from the official repository (commit checked), the NPU patch and files,
#                        the small config/tokenizer files of the SigLIP2 model (no weights), /opt/immich-ml/env.
# Heavy steps: take the phone lock ~/npu/.lock around this script and hold it under 10 minutes.
set -eu
NPU=/data/data/com.termux/files/home/npu
ROOT=$NPU/debian
# Debian trixie arm64 rootfs, official images.linuxcontainers.org build of 2026-12-08 05:24 UTC
ROOTFS_URL=${ROOTFS_URL:-"https://images.linuxcontainers.org/images/debian/trixie/arm64/default/20261208_05%3A24/rootfs.tar.xz"}   # these builds expire: set ROOTFS_URL and ROOTFS_SHA256 for a newer one
ROOTFS_SHA256=${ROOTFS_SHA256:-b32ef91811f65adae77b9341ccef9ccc3d43e7665e321c6e221c8b48800ca18c}   # from SHA256SUMS in the same directory

case "${1:-}" in
base)
  
  command -v proot >/dev/null || apt-get update -q   # the package index was stale (404 on proot); an index refresh upgrades nothing
  sim=$(apt-get -s install --no-upgrade proot 2>&1 | grep -E '^[0-9]+ upgraded' || true)
  if ! command -v proot >/dev/null; then
    case "$sim" in "0 upgraded, "*" 0 to remove"*) ;; *) echo "STOP: simulation shows '$sim'"; exit 1;; esac
    apt-get install -y --no-upgrade proot
  fi
  mkdir -p "$NPU/run" "$ROOT"; chmod 700 "$NPU/run"
  if [ ! -e "$ROOT/.extracted_ok" ]; then
    chmod -R u+rwX "$ROOT" 2>/dev/null || true; rm -rf "$ROOT"; mkdir -p "$ROOT"
    cd "$NPU"
    curl -fL --retry 3 -o debian-rootfs.tar.xz "$ROOTFS_URL"
    echo "$ROOTFS_SHA256  debian-rootfs.tar.xz" | sha256sum -c -
    # device nodes cannot be made without root; /dev is bound at run time
    # hard links are refused on this filesystem: proot --link2symlink turns them into symlinks while unpacking
    proot --link2symlink tar -xpf debian-rootfs.tar.xz -C "$ROOT" --exclude='./dev/*' --exclude='dev/*' --no-same-owner
    touch "$ROOT/.extracted_ok"; rm -f debian-rootfs.tar.xz
  fi
  rm -f "$ROOT/etc/resolv.conf"
  printf 'nameserver 1.1.1.1\nnameserver 8.8.8.8\n' > "$ROOT/etc/resolv.conf"
  echo BASE_OK ;;
debian)
  HERE=$(cd "$(dirname "$0")" && pwd)
  mkdir -p "$ROOT/opt/immich-ml"; cp "$HERE/requirements-phone.txt" "$ROOT/opt/immich-ml/requirements.txt"
  bash "$HERE/run.sh" exec /bin/bash -c '
    set -eu; export DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
    if [ ! -x /opt/venv/bin/python ]; then
      apt-get -o APT::Sandbox::User=root update -q
      apt-get -o APT::Sandbox::User=root install -y -q --no-install-recommends python3 python3-venv python3-pip ca-certificates
      python3 -m venv /opt/venv
    fi
    /opt/venv/bin/pip install --no-cache-dir -r /opt/immich-ml/requirements.txt
    /opt/venv/bin/python --version; echo DEBIAN_OK' ;;
app)
  HERE=$(cd "$(dirname "$0")" && pwd)
  DIST=$ROOT/opt/immich-ml/dist; mkdir -p "$DIST"
  cp "$HERE/immich-ml-3.4.2.patch" "$HERE/npu_session.py" "$HERE/npu_charset.txt" "$HERE/status.py" "$HERE/timing.py" "$HERE/fastresize.py" "$HERE/decoded.py" "$HERE/immich-ml.env" "$DIST/"
  # the resize library: Termux clang, no libc needed, so glibc's Python loads it; without it Pillow resizes (fastresize.py)
  rm -f "$DIST/libfastresize.so"
  clang -O3 -shared -fPIC -nostdlib -ffreestanding -fno-stack-protector "$HERE/fastresize.c" -o "$DIST/libfastresize.so" \
    || { rm -f "$DIST/libfastresize.so"; echo "WARNING: no fastresize library built, Pillow resizes"; }
  bash "$HERE/run.sh" exec /bin/bash -c '
    set -eu; export DEBIAN_FRONTEND=noninteractive
    cd /opt/immich-ml
    if ! command -v git >/dev/null; then
      apt-get -o APT::Sandbox::User=root update -q
      apt-get -o APT::Sandbox::User=root install -y -q --no-install-recommends git
    fi
    # the official repository at the tag v3.4.2; the commit is what is checked (a tag could be moved)
    COMMIT=b6b4b80df113656bfa4872cab31c7319e89438a9
    if [ ! -d src/.git ]; then
      git clone -q --depth 1 --branch v3.4.2 --filter=blob:none --sparse https://github.com/immich-app/immich src
    fi
    git -C src sparse-checkout set machine-learning
    [ "$(git -C src rev-parse HEAD)" = "$COMMIT" ] || { echo "STOP: src is at $(git -C src rev-parse HEAD), not $COMMIT"; exit 1; }
    git -C src diff --quiet || { echo "STOP: src has local changes"; exit 1; }
    rm -rf app; mkdir app; cp -r src/machine-learning/immich_ml app/immich_ml
    cd app
    git -c core.autocrlf=false apply -p1 ../dist/immich-ml-3.4.2.patch
    cp ../dist/npu_session.py immich_ml/sessions/npu.py
    cp ../dist/npu_charset.txt immich_ml/sessions/npu_charset.txt
    cp ../dist/status.py immich_ml/status.py
    cp ../dist/timing.py immich_ml/timing.py
    cp ../dist/fastresize.py immich_ml/fastresize.py
    cp ../dist/decoded.py immich_ml/decoded.py
    [ ! -f ../dist/libfastresize.so ] || cp ../dist/libfastresize.so immich_ml/libfastresize.so
    mkdir -p /opt/immich-ml/cache; cp ../dist/immich-ml.env /opt/immich-ml/env
    export MACHINE_LEARNING_CACHE_FOLDER=/opt/immich-ml/cache HF_HOME=/opt/immich-ml/cache/hf-cache
    # the small files the SigLIP2 model reads (config, preprocessing, tokenizer) -- never weights
    /opt/venv/bin/python - <<PY
from huggingface_hub import snapshot_download
from immich_ml.sessions import npu
from immich_ml.schemas import ModelType, ModelTask
name = npu.SUPPORTED[ModelTask.SEARCH]
files = sorted({f for kind in (ModelType.VISUAL, ModelType.TEXTUAL) for f in npu._FILES[(kind, ModelTask.SEARCH)]})
target = "/opt/immich-ml/cache/clip/" + name
snapshot_download("immich-app/" + name, revision="main", cache_dir=target, local_dir=target, allow_patterns=files)
import pathlib
assert all((pathlib.Path(target) / f).is_file() for f in files), files
chars = (pathlib.Path(npu.__file__).with_name("npu_charset.txt")).read_text(encoding="utf-8").splitlines()
assert len(chars) + 2 == npu.OCR_CLASSES, len(chars)
import immich_ml.main
print("fetched", files)
PY
    echo APP_OK' ;;
*) echo "usage: install.sh base|debian|app"; exit 2 ;;
esac
