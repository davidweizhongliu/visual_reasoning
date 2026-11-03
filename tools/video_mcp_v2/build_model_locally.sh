#!/bin/bash
# Online setup on the submitting host. Della compute nodes have no outbound
# network, so repository downloads and dependency installs run here; the Slurm
# job (run_model_builder.sbatch) only mounts the finished build for inference.
# With --smoke-output, that same offline script first runs here on a few frames.
# With --local-output, a passing smoke test is followed by the full interval here,
# bounded by --local-max-seconds; a timeout or failure leaves the job to Slurm.
set -euo pipefail
: "${VR_BUILDER_TOOL_DIR:?}"
: "${VR_BUILDER_RUNNER_PYTHON:?}"
: "${VR_BUILDER_BASE_PYTHON:?}"
: "${VR_BUILDER_UV:?}"

plan=""
build=""
smoke=""          # Optional pre-submission smoke test of the offline job script.
smoke_frames=0
offline_script=""
video=""
local_output=""   # Optional full local run for short jobs.
local_max_seconds=0
while (($#)); do
  case "$1" in
    --plan) plan="$2"; shift 2 ;;
    --output) build="$2"; shift 2 ;;
    --smoke-output) smoke="$2"; shift 2 ;;
    --smoke-frames) smoke_frames="$2"; shift 2 ;;
    --offline-script) offline_script="$2"; shift 2 ;;
    --video) video="$2"; shift 2 ;;
    --local-output) local_output="$2"; shift 2 ;;
    --local-max-seconds) local_max_seconds="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -f "$plan" && -n "$build" ]] || { echo 'Missing build inputs' >&2; exit 2; }
[[ -z "$smoke" || ( -f "$offline_script" && -f "$video" ) ]] || { echo 'Missing smoke-test inputs' >&2; exit 2; }
mkdir -p "$build"
echo "Local build started on $(hostname) at $(date -Is)"

# Setup/bubblewrap failures must be visible to the status tool, too.
record_failure() {
  failure_code=$?
  trap - EXIT
  if (( failure_code != 0 )); then
    "$VR_BUILDER_RUNNER_PYTHON" -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()) if p.is_file() else {}; d.get("status") in ("failed","complete") or p.write_text(json.dumps({"status":"failed","stage":"build","error":"Local build wrapper failed; inspect model_inference_logs"},indent=2))' "$build/build_manifest.json"
  fi
  echo "Local build exited with code $failure_code at $(date -Is)"
  exit "$failure_code"
}
trap record_failure EXIT

base_root="$(cd -- "$(dirname -- "$VR_BUILDER_BASE_PYTHON")/.." && pwd)"
runner_root="$(cd -- "$(dirname -- "$VR_BUILDER_RUNNER_PYTHON")/.." && pwd)"
# Same relocated runtime as the Slurm wrapper: the venv created here records
# /base and /build paths, which the offline stage must see at identical locations.
runner_base_root="$("$VR_BUILDER_RUNNER_PYTHON" -c 'import pathlib,sys; print(pathlib.Path(sys.base_prefix).resolve())')"
runner_binary="$("$VR_BUILDER_RUNNER_PYTHON" -c 'import pathlib,sys; print(pathlib.Path(sys._base_executable).resolve().relative_to(pathlib.Path(sys.base_prefix).resolve()))')"
runner_site="$("$VR_BUILDER_RUNNER_PYTHON" -c 'import pathlib,sys,sysconfig; print(pathlib.Path(sysconfig.get_path("purelib")).relative_to(pathlib.Path(sys.prefix)))')"
[[ -d "$runner_base_root" ]] || { echo 'Missing runner base Python installation' >&2; exit 1; }
runner_command=("/runner_python/$runner_binary" -I -S -c
  'import runpy,site,sys; site.addsitedir(sys.argv[1]); del sys.argv[:2]; runpy.run_path(sys.argv[0], run_name="__main__")'
  "/runner_venv/$runner_site" /runner/model_builder_worker.py)

# Conda is a read-only installer, separate from the model environment it creates.
# Invoke its relocated Python module rather than a script with an absolute shebang.
conda_mounts=()
if [[ -n "${VR_BUILDER_CONDA_PYTHON:-}" ]]; then
  conda_root="$("$VR_BUILDER_CONDA_PYTHON" -I -c 'import pathlib,sys,conda; print(pathlib.Path(sys.prefix).resolve())')"
  conda_mounts=(--ro-bind "$conda_root" /conda)
fi

# Name resolution and proxies, so the online stage resolves hosts as the host does: /etc/resolv.conf is a plain file
# on Della but a link into /run on systemd-resolved hosts (e.g. Ubuntu), so its target directory is mounted too;
# proxy settings, when the host has them, are passed through env -i. Neither changes anything on Della.
net_mounts=()
resolv="$(readlink -f /etc/resolv.conf 2>/dev/null || true)"
if [[ -n "$resolv" && "$resolv" != /etc/* && -e "$resolv" ]]; then
  net_mounts=(--ro-bind "$(dirname "$resolv")" "$(dirname "$resolv")")
fi
proxy_env=()
for name in http_proxy https_proxy no_proxy all_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY ALL_PROXY; do
  [[ -n "${!name:-}" ]] && proxy_env+=("$name=${!name}")
done
lib64_mount=()
[[ -e /lib64 ]] && lib64_mount=(--ro-bind /lib64 /lib64)
# HTTPS certificates: the runner and conda Pythons are mounted at /runner_python and /conda, but their OpenSSL
# reads certificates from <original prefix>/ssl. On Della that prefix lies under /usr (mounted); elsewhere (e.g.
# Miniforge under another path) every download would fail with CERTIFICATE_VERIFY_FAILED. Mount each ssl folder
# at its original path; --ro-bind-try skips a prefix that has none.
cert_mounts=(--ro-bind-try "$runner_base_root/ssl" "$runner_base_root/ssl")
[[ -n "${conda_root:-}" ]] && cert_mounts+=(--ro-bind-try "$conda_root/ssl" "$conda_root/ssl")

# Online stage: only the immutable plan and an empty build directory are visible.
# The evaluation video, dataset tree, DSH sessions, and credentials are not mounted.
env -i PATH=/usr/bin:/bin "${proxy_env[@]}" \
  bwrap --die-with-parent --unshare-pid --unshare-ipc --unshare-uts \
  --ro-bind /usr /usr --ro-bind /bin /bin --ro-bind /lib /lib "${lib64_mount[@]}" \
  --ro-bind /etc /etc "${net_mounts[@]}" --proc /proc --dev /dev --tmpfs /tmp \
  --ro-bind "$runner_base_root" /runner_python "${conda_mounts[@]}" "${cert_mounts[@]}" \
  --dir /uv --dir /request \
  --ro-bind "$base_root" /base --ro-bind "$runner_root" /runner_venv \
  --ro-bind "$VR_BUILDER_TOOL_DIR" /runner --ro-bind "$VR_BUILDER_UV" /uv/uv \
  --ro-bind "$plan" /request/plan.json --bind "$build" /build \
  --setenv HOME /tmp --setenv PYTHONNOUSERSITE 1 --chdir /build \
  "${runner_command[@]}" build \
  --plan /request/plan.json --output /build

# Smoke test: run the Slurm job's own offline script here on the first frames, so
# dependency/adapter errors surface in seconds rather than after a queue wait.
# The caller sets CUDA_VISIBLE_DEVICES (empty = CPU) and skips with 0 frames.
[[ -n "$smoke" ]] || exit 0
mkdir -p "$smoke"
# The smoke test, timing run and full local run hold one of VR_LOCAL_GPU_SLOTS slot locks, shared with SAM3/D4RT
# local runs (run_local_gpu_job.sh). Unset means 1: one GPU job at a time (Della's login node).
if (( smoke_frames > 0 )) && [[ "${CUDA_VISIBLE_DEVICES-unset}" != "" ]] && command -v nvidia-smi > /dev/null; then
  gpu_slot_dir="${VR_LOCAL_GPU_SLOT_DIR:-/tmp/vr-gpu-slots-$(id -u)}"
  mkdir -p "$gpu_slot_dir"; chmod 700 "$gpu_slot_dir"
  gpu_slots="${VR_LOCAL_GPU_SLOTS:-1}"; gpu_slot=""
  echo "Waiting for a host GPU slot (of $gpu_slots) at $(date -Is)"
  while [[ -z "$gpu_slot" ]]; do
    for ((i = 0; i < gpu_slots; i++)); do
      exec {gpu_slot_fd}>"$gpu_slot_dir/slot$i"
      if flock -n "$gpu_slot_fd"; then gpu_slot="$i"; break; fi
      exec {gpu_slot_fd}>&-
    done
    [[ -n "$gpu_slot" ]] || sleep 2
  done
  echo "Host GPU slot $gpu_slot acquired at $(date -Is)"
fi
if (( smoke_frames > 0 )); then
  echo "Smoke test on $smoke_frames frame(s) started at $(date -Is)"
  smoke_code=0
  smoke_started=$(date +%s.%N)
  SLURM_CPUS_PER_TASK=4 bash "$offline_script" --plan "$plan" --build "$build" --video "$video" \
    --output "$smoke/results" --smoke-frames "$smoke_frames" || smoke_code=$?
  smoke_seconds=$(awk -v a="$smoke_started" -v b="$(date +%s.%N)" 'BEGIN{printf "%.2f", b-a}')
  echo "Smoke test exited with code $smoke_code at $(date -Is) after ${smoke_seconds}s"
  # The offline script records its own failures; cover an early exit before its trap.
  "$VR_BUILDER_RUNNER_PYTHON" -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True); p.is_file() or p.write_text(json.dumps({"status":"failed","stage":"smoke","error":"Smoke test exited without a manifest; inspect model_inference_logs"},indent=2))' "$smoke/results/manifest.json"
  if [[ -n "$local_output" ]] && (( smoke_code == 0 && local_max_seconds > 0 )); then
    mkdir -p "$local_output"
    # A second, 2-frame timing run separates fixed start-up (environment, model load)
    # from per-frame cost; scaling the whole smoke time hugely overestimated long clips.
    timing_frames=2; timing_seconds=""
    if (( smoke_frames > timing_frames )); then
      timing_started=$(date +%s.%N)
      if SLURM_CPUS_PER_TASK=4 bash "$offline_script" --plan "$plan" --build "$build" --video "$video" \
           --output "$local_output/timing" --smoke-frames "$timing_frames" > /dev/null 2>&1; then
        timing_seconds=$(awk -v a="$timing_started" -v b="$(date +%s.%N)" 'BEGIN{printf "%.2f", b-a}')
      fi
    fi
    # The host GPU is shared: when little memory is free, wait for it (up to
    # VR_LOCAL_GPU_WAIT_SECONDS, default 21600) before leaving the run to Slurm, whose
    # queues are far slower. The interim decision.json shows the wait in status.
    free_gpu_mib=""
    # An explicitly empty CUDA_VISIBLE_DEVICES means a CPU run; unset means device 0.
    if [[ "${CUDA_VISIBLE_DEVICES-unset}" != "" ]] && command -v nvidia-smi > /dev/null; then
      device="${CUDA_VISIBLE_DEVICES:-0}"; min_free_mib="${VR_LOCAL_MIN_FREE_GPU_MIB:-20000}"
      wait_limit="${VR_LOCAL_GPU_WAIT_SECONDS:-21600}"; wait_started=$SECONDS
      while :; do
        free_gpu_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${device%%,*}" 2>/dev/null | head -1 | tr -d ' ')
        [[ "$free_gpu_mib" =~ ^[0-9]+$ ]] || { free_gpu_mib=""; break; }
        (( free_gpu_mib >= min_free_mib )) && break
        (( SECONDS - wait_started >= wait_limit )) && break
        printf '{"mode": "waiting_for_gpu", "free_gpu_mib": %s, "needed_mib": %s, "waited_seconds": %s, "wait_limit_seconds": %s}\n' \
          "$free_gpu_mib" "$min_free_mib" "$((SECONDS - wait_started))" "$wait_limit" > "$local_output/decision.json"
        sleep 15
      done
      (( SECONDS - wait_started > 0 )) && echo "Waited $((SECONDS - wait_started))s for host GPU memory (${free_gpu_mib:-?} MiB free now)"
    fi
    "$VR_BUILDER_RUNNER_PYTHON" -c 'import json,pathlib,sys
plan=json.loads(pathlib.Path(sys.argv[1]).read_text()); smoke=int(sys.argv[2]); seconds=max(float(sys.argv[3]),0.01)
limit=int(sys.argv[4]); small=float(sys.argv[6]) if sys.argv[6] else None; free=int(sys.argv[7]) if sys.argv[7] else None
min_free=int(sys.argv[8])
frames=(plan["end_frame"]-plan["start_frame"])//plan["frame_step"]+1; tested=min(smoke,frames)
if small is not None and tested > 2:
    per_frame=max((seconds-small)/(tested-2), 0.0); startup=max(small-2*per_frame, 0.0)
    estimate=round(startup+per_frame*frames); method="two_point"
else:
    per_frame=startup=None; estimate=round(seconds*frames/tested); method="proportional"
# The timeout enforces the real limit and a timeout falls back to Slurm, so try locally even when
# the estimate is long: it assumes every frame costs the same, which overestimates adapters that
# sample frames internally by orders of magnitude (a 2-minute run estimated at 87 minutes).
mode="local"; reason=None
if estimate>1.5*limit:
    reason="estimate exceeds the local limit; trying locally under the timeout before Slurm"
if free is not None and free<min_free:
    mode, reason = "slurm", f"host GPU has {free} MiB free (< {min_free})"
pathlib.Path(sys.argv[5]).write_text(json.dumps(dict(mode=mode, reason=reason, estimate_method=method,
  estimated_seconds=estimate, startup_seconds=startup and round(startup,2), per_frame_seconds=per_frame and round(per_frame,4),
  frames=frames, smoke_frames=tested, smoke_seconds=seconds, timing_2frame_seconds=small, free_gpu_mib=free,
  limit_seconds=limit), indent=2))' \
      "$plan" "$smoke_frames" "$smoke_seconds" "$local_max_seconds" "$local_output/decision.json" \
      "$timing_seconds" "$free_gpu_mib" "${VR_LOCAL_MIN_FREE_GPU_MIB:-20000}"
    if grep -q '"mode": "local"' "$local_output/decision.json"; then
      echo "Full local run started at $(date -Is): $(tr -d '\n ' < "$local_output/decision.json")"
      local_code=0
      # Hard bound protects the shared host; a timeout or failure falls back to Slurm.
      SLURM_CPUS_PER_TASK=4 timeout "$local_max_seconds" bash "$offline_script" --plan "$plan" \
        --build "$build" --video "$video" --output "$local_output/results" || local_code=$?
      echo "Full local run exited with code $local_code at $(date -Is)"
      # 124 = timeout; the status poll sends only timeouts/resource failures to Slurm.
      "$VR_BUILDER_RUNNER_PYTHON" -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()); d["exit_code"]=int(sys.argv[2]); p.write_text(json.dumps(d,indent=2))' \
        "$local_output/decision.json" "$local_code"
    else
      echo "Full run left to Slurm: $(tr -d '\n ' < "$local_output/decision.json")"
    fi
  fi
else
  "$VR_BUILDER_RUNNER_PYTHON" -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps({"status":"skipped","reason":"CUDA required and no GPU on the submitting host"},indent=2))' "$smoke/results/manifest.json"
fi
