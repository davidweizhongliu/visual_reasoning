#!/usr/bin/env bash
# Network isolation for DeepSeek agents (2026-12-06, user: "Yes please ... Just do this for DeepSeek"; Argon untouched).
# Every DeepSeek agent/planner sandbox runs in the systemd user slice vtagentds.slice (run_eval.py, VT_NET_ISOLATE=1).
# iptables/ip6tables (sudo), matched on that cgroup only: loopback allowed (vt servers, the egress proxy), everything
# else REJECTed. The model API is reached only through runs/_agent_egress_proxy.py (allowlist: api.deepseek.com).
# A placeholder process keeps the slice's cgroup alive: an xt_cgroup rule is bound to the cgroup that existed when it
# was inserted, so a removed and re-created cgroup would silently stop matching.
#   bash _agent_netblock.sh up     # holder + rules (idempotent)
#   bash _agent_netblock.sh check  # prints rules and the holder
#   bash _agent_netblock.sh down   # removes the rules (holder stays)
set -euo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
SLICE=vtagentds.slice
holder() { pgrep -f -x "sleep infinity vtagentds-holder" >/dev/null 2>&1 || pgrep -f "vtagentds-holder" >/dev/null 2>&1; }
cgpath() { systemctl --user show $SLICE -p ControlGroup --value | sed 's#^/##'; }
rules() {  # $1 = -A/-D/-C
  for ipt in iptables ip6tables; do
    sudo -n $ipt $1 OUTPUT -m cgroup --path "$(cgpath)" -o lo -j ACCEPT -m comment --comment vtagentds
    sudo -n $ipt $1 OUTPUT -m cgroup --path "$(cgpath)" -j REJECT -m comment --comment vtagentds
  done
}
case "${1:-check}" in
  up)
    if ! pgrep -f "vtagentds-holder" >/dev/null; then
      tmux new-session -d -s dsnetholder "systemd-run --user --scope --quiet --slice=$SLICE -- bash -c 'exec -a vtagentds-holder sleep infinity'"
      sleep 2
    fi
    pgrep -f "vtagentds-holder" >/dev/null || { echo "holder not running: stop"; exit 1; }
    p=$(cgpath); [ -n "$p" ] && [ -d "/sys/fs/cgroup/$p" ] || { echo "slice cgroup missing ($p): stop"; exit 1; }
    for ipt in iptables ip6tables; do
      while sudo -n $ipt -D OUTPUT -m cgroup --path "$p" -j REJECT -m comment --comment vtagentds 2>/dev/null; do :; done
      while sudo -n $ipt -D OUTPUT -m cgroup --path "$p" -o lo -j ACCEPT -m comment --comment vtagentds 2>/dev/null; do :; done
      sudo -n $ipt -I OUTPUT 1 -m cgroup --path "$p" -j REJECT -m comment --comment vtagentds
      sudo -n $ipt -I OUTPUT 1 -m cgroup --path "$p" -o lo -j ACCEPT -m comment --comment vtagentds
    done
    echo "up: cgroup $p";;
  down)
    p=$(cgpath)
    for ipt in iptables ip6tables; do
      while sudo -n $ipt -D OUTPUT -m cgroup --path "$p" -j REJECT -m comment --comment vtagentds 2>/dev/null; do :; done
      while sudo -n $ipt -D OUTPUT -m cgroup --path "$p" -o lo -j ACCEPT -m comment --comment vtagentds 2>/dev/null; do :; done
    done; echo down;;
  check)
    echo "cgroup: $(cgpath)"; pgrep -af "vtagentds-holder" | head -2
    sudo -n iptables -S OUTPUT | grep vtagentds; sudo -n ip6tables -S OUTPUT | grep vtagentds;;
esac
