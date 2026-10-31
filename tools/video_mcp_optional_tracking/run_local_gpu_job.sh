#!/bin/bash
# Run a Slurm job script directly on the submitting host's GPU, bounded so the
# shared host stays usable: at most SLOTS such jobs at once per user, each for at
# most LIMIT seconds including the wait for a slot. ENTRY/local.exit records the
# outcome: the script's exit code, 124 for a timeout, 75 when no slot (or, once a
# slot is held, not VR_LOCAL_MIN_FREE_GPU_MIB of free GPU memory) came free in time.
# Usage: run_local_gpu_job.sh ENTRY SLOTS LIMIT SCRIPT [SCRIPT_ARGS...]
set -uo pipefail
entry="$1"; slots="$2"; limit="$3"; script="$4"; shift 4
slot_dir="${VR_LOCAL_GPU_SLOT_DIR:-${TMPDIR:-/tmp}/vr-gpu-slots-$(id -u)}"
mkdir -p "$slot_dir"; chmod 700 "$slot_dir"
started=$SECONDS
echo "Local GPU run requested at $(date -Is) on $(hostname); limit ${limit}s, ${slots} slot(s)"

acquired=""
while [[ -z "$acquired" ]]; do
  for ((i = 0; i < slots; i++)); do
    exec {slot_fd}>"$slot_dir/slot$i"
    if flock -n "$slot_fd"; then acquired="$i"; break; fi
    exec {slot_fd}>&-
  done
  if [[ -z "$acquired" ]]; then
    if (( SECONDS - started >= limit )); then
      echo "No local GPU slot within ${limit}s; leaving the job to Slurm"
      echo 75 > "$entry/local.exit"; exit 75
    fi
    sleep 2
  fi
done

# Slots bound the job count, not memory: other processes may hold most of the GPU.
min_free="${VR_LOCAL_MIN_FREE_GPU_MIB:-20000}"
device="${CUDA_VISIBLE_DEVICES:-0}"; device="${device%%,*}"
while :; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$device" 2>/dev/null | head -1 | tr -d ' ')
  [[ "$free" =~ ^[0-9]+$ ]] || break  # Unknown: let the job itself report any shortage.
  (( free >= min_free )) && break
  if (( SECONDS - started >= limit )); then
    echo "Only ${free} MiB GPU memory free (need ${min_free}) within ${limit}s; leaving the job to Slurm"
    echo 75 > "$entry/local.exit"; exit 75
  fi
  sleep 5
done
echo "Running in local GPU slot $acquired after $((SECONDS - started))s${free:+ with ${free} MiB free}"

remaining=$(( limit - (SECONDS - started) ))
(( remaining > 0 )) || remaining=1
code=0
SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-8}" timeout "$remaining" bash "$script" "$@" || code=$?
echo "$code" > "$entry/local.exit"
echo "Local GPU run exited with code $code at $(date -Is)"
exit "$code"
