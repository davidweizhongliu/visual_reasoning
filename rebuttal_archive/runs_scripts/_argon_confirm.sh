#!/usr/bin/env bash
# Pre-registered Argon confirmation runs (see /mnt/video/paper/preregistration_argon_20261116.locked.md)
R=/mnt/video/visual_reasoning/runs
S=$R/_vt_servers.json
run(){ AGENT=gemini MODEL=gemini-4-argon NAME=$1 V5=$2 WORKERS=$3 SERVERS=$S $R/_native.sh "${@:4}"; }
run vstat_ytnum_heldout393_native_argon_bare 0 24 --bench vstat --sample vstat_youtube_numeric_heldout393 &
run vstat_ytnum_heldout393_native_argon_v5   1 24 --bench vstat --sample vstat_youtube_numeric_heldout393 &
run vi144_native_argon_bare_r2 0 16 --bench videoindex --all &
run vi144_native_argon_v5_r2   1 16 --bench videoindex --all &
wait
echo "argon confirmation runs done $(date -u)"
