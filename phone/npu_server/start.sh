#!/data/data/com.termux/files/usr/bin/bash
# Start npu_server on the cores 4-7 (two medium, two fast).  Android keeps Termux programs on 0-5, four of them slow, and every request
# passes through here: measured 28% less time per picture in an import and 41% less for single pictures.  Root is used for this and
# nothing else; without it the program runs unpinned.  PIN_MASK=0: no pinning.
cd "$HOME/npu/server" || exit 1
MASK=${PIN_MASK:-f0}
if [ "$MASK" != 0 ]; then
  timeout 20 su -c "echo $$ > /dev/cpuset/top-app/cgroup.procs && taskset -p $MASK $$" >/dev/null 2>&1 </dev/null || echo "start.sh: could not pin to $MASK, running unpinned"
fi
exec ./npu_server
