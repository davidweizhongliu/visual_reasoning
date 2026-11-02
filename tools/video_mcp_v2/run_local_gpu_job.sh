#!/bin/bash
# Run a Slurm job script directly on the submitting host's GPU, bounded so the
# shared host stays usable: at most SLOTS such jobs at once per user, each running for
# at most LIMIT seconds. Waiting for a slot and for VR_LOCAL_MIN_FREE_GPU_MIB of free GPU
# memory has its own budget, VR_LOCAL_GPU_WAIT_SECONDS (default 21600): the Slurm queues
# are far slower than waiting for the host GPU, so Slurm is only a last resort. ENTRY/local.exit records the
# outcome: the script's exit code, 124 for a timeout, 75 when no slot or memory came
# free within the wait budget.
# Usage: run_local_gpu_job.sh ENTRY SLOTS LIMIT SCRIPT [SCRIPT_ARGS...]
set -uo pipefail
entry="$1"; slots="$2"; limit="$3"; script="$4"; shift 4
# A fixed host path (not TMPDIR, which differs between processes) so every GPU user on this host,
# including model builds (build_model_locally.sh), shares the same slot locks.
slot_dir="${VR_LOCAL_GPU_SLOT_DIR:-/tmp/vr-gpu-slots-$(id -u)}"
mkdir -p "$slot_dir"; chmod 700 "$slot_dir"
started=$SECONDS
wait_limit="${VR_LOCAL_GPU_WAIT_SECONDS:-21600}"
echo "Local GPU run requested at $(date -Is) on $(hostname); run limit ${limit}s, wait limit ${wait_limit}s, ${slots} slot(s)"

acquired=""
while [[ -z "$acquired" ]]; do
  for ((i = 0; i < slots; i++)); do
    exec {slot_fd}>"$slot_dir/slot$i"
    if flock -n "$slot_fd"; then acquired="$i"; break; fi
    exec {slot_fd}>&-
  done
  if [[ -z "$acquired" ]]; then
    if (( SECONDS - started >= wait_limit )); then
      echo "No local GPU slot within ${wait_limit}s; leaving the job to Slurm"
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
  if (( SECONDS - started >= wait_limit )); then
    echo "Only ${free} MiB GPU memory free (need ${min_free}) within ${wait_limit}s; leaving the job to Slurm"
    echo 75 > "$entry/local.exit"; exit 75
  fi
  sleep 5
done
echo "Running in local GPU slot $acquired after $((SECONDS - started))s${free:+ with ${free} MiB free}"

code=0
SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-8}" timeout "$limit" bash "$script" "$@" || code=$?
echo "$code" > "$entry/local.exit"
echo "Local GPU run exited with code $code at $(date -Is)"
exit "$code"
