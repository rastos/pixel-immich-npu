#!/data/data/com.termux/files/usr/bin/bash
# Enter the Debian rootfs with proot. Binds only: /dev /proc /sys and the socket directory (same path inside).
#   run.sh shell                 interactive shell
#   run.sh exec CMD...           one command as root inside
#   run.sh serve [VAR=value...]  start Immich ML (port 3003, one worker, models never unloaded); no CPU fallback;
#                                pinned to the fast cores 6-7 with root (PIN_MASK=c0; PIN_MASK=0 for no pinning)
# Environment for serve comes from /opt/immich-ml/env inside the rootfs; VAR=value arguments override it.
NPU=/data/data/com.termux/files/home/npu
ROOT=$NPU/debian
unset LD_PRELOAD   # termux-exec would rewrite /usr/bin/* to the Termux prefix inside the guest
export PROOT_TMP_DIR=${PROOT_TMP_DIR:-$NPU/tmp}; mkdir -p "$PROOT_TMP_DIR" "$NPU/run"
PR=(proot --link2symlink -0 -r "$ROOT" -b /dev -b /proc -b /sys -b "$NPU/run:$NPU/run" -w /root)
ENVV=(/usr/bin/env -i HOME=/root LANG=C.UTF-8 PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin TMPDIR=/tmp)
case "${1:-shell}" in
  shell) exec "${PR[@]}" "${ENVV[@]}" /bin/bash -l ;;
  exec)  shift; exec "${PR[@]}" "${ENVV[@]}" "$@" ;;
  serve)
    shift
    MASK=${PIN_MASK:-c0}
    if [ "$MASK" != 0 ]; then   # root is used for this and nothing else: the host-side work (decoding, crops) runs on the X1 cores
      su -c "echo $$ > /dev/cpuset/top-app/cgroup.procs; taskset -p $MASK $$" >/dev/null 2>&1 || echo "run.sh: could not pin to $MASK, running unpinned" >&2
    fi
    exec "${PR[@]}" "${ENVV[@]}" /bin/bash -c 'set -a; . /opt/immich-ml/env; set +a; for kv in "$@"; do export "$kv"; done
      cd /opt/immich-ml/app && exec /opt/venv/bin/python -m immich_ml' bash "$@" ;;
  *) echo "usage: run.sh shell|exec CMD...|serve"; exit 2 ;;
esac
