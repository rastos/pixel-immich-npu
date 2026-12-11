#!/data/data/com.termux/files/usr/bin/bash
# On the phone, in Termux, after copying work/phone/* to ~/npu. Builds, installs and starts both services (runit, autostart).
# First start compiles the models for the NPU and can take several minutes; repeated starts are normal.
set -eu
N=$HOME/npu; S=$PREFIX/var/service; export SVDIR=$S
[ -d "$S" ] || { echo "Install termux-services first (pkg install termux-services), restart Termux"; exit 1; }
mkdir -p "$N/run" "$N/tmp"; chmod 700 "$N/run"
bash "$N/server/build.sh" | grep BUILD_OK
for stage in base debian app; do bash "$N/immich_ml_npu/install.sh" $stage; done
mk() {
  [ -e "$S/$1" ] && { echo "$1 already installed"; return; }
  t="$N/tmp/$1"; rm -rf "$t"; mkdir -p "$t/log"; cat > "$t/run"
  ln -s "$PREFIX/share/termux-services/svlogger" "$t/log/run"
  printf '#!%s/bin/sh\nsleep 10\n' "$PREFIX" > "$t/finish"; chmod 700 "$t/run" "$t/finish"; mv "$t" "$S/$1"
}
mk immich-npu <<'R'
#!/data/data/com.termux/files/usr/bin/sh
export HOME=/data/data/com.termux/files/home
exec bash $HOME/npu/server/start.sh 2>&1
R
mk immich-ml <<'R'
#!/data/data/com.termux/files/usr/bin/sh
pkill -9 -f 'python -m immich_ml' 2>/dev/null
exec bash /data/data/com.termux/files/home/npu/immich_ml_npu/run.sh serve 2>&1
R
mkdir -p ~/.termux/boot
[ -e ~/.termux/boot/00-services.sh ] || printf '#!%s/bin/sh\ntermux-wake-lock\n. %s/etc/profile.d/start-services.sh\n' "$PREFIX" "$PREFIX" > ~/.termux/boot/00-services.sh
chmod 700 ~/.termux/boot/00-services.sh; termux-wake-lock || true
echo "Waiting for the NPU (up to 20 min on the first start)"
for i in $(seq 1 240); do sleep 5; [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:3003/ping || true)" = 200 ] && { echo READY; exit 0; }; done
echo "NOT READY: see $PREFIX/var/log/sv/immich-npu/current"; exit 1
