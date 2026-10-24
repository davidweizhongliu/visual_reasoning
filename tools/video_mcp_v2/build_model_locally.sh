#!/bin/bash
# Online setup on the submitting host. Della compute nodes have no outbound
# network, so repository downloads and dependency installs run here; the Slurm
# job (run_model_builder.sbatch) only mounts the finished build for inference.
# With --smoke-output, that same offline script first runs here on a few frames.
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
while (($#)); do
  case "$1" in
    --plan) plan="$2"; shift 2 ;;
    --output) build="$2"; shift 2 ;;
    --smoke-output) smoke="$2"; shift 2 ;;
    --smoke-frames) smoke_frames="$2"; shift 2 ;;
    --offline-script) offline_script="$2"; shift 2 ;;
    --video) video="$2"; shift 2 ;;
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

# Online stage: only the immutable plan and an empty build directory are visible.
# The evaluation video, dataset tree, DSH sessions, and credentials are not mounted.
env -i PATH=/usr/bin:/bin \
  bwrap --die-with-parent --unshare-pid --unshare-ipc --unshare-uts \
  --ro-bind /usr /usr --ro-bind /bin /bin --ro-bind /lib /lib --ro-bind /lib64 /lib64 \
  --ro-bind /etc /etc --proc /proc --dev /dev --tmpfs /tmp \
  --ro-bind "$runner_base_root" /runner_python "${conda_mounts[@]}" \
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
if (( smoke_frames > 0 )); then
  echo "Smoke test on $smoke_frames frame(s) started at $(date -Is)"
  smoke_code=0
  SLURM_CPUS_PER_TASK=4 bash "$offline_script" --plan "$plan" --build "$build" --video "$video" \
    --output "$smoke/results" --smoke-frames "$smoke_frames" || smoke_code=$?
  echo "Smoke test exited with code $smoke_code at $(date -Is)"
  # The offline script records its own failures; cover an early exit before its trap.
  "$VR_BUILDER_RUNNER_PYTHON" -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True); p.is_file() or p.write_text(json.dumps({"status":"failed","stage":"smoke","error":"Smoke test exited without a manifest; inspect model_inference_logs"},indent=2))' "$smoke/results/manifest.json"
else
  "$VR_BUILDER_RUNNER_PYTHON" -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps({"status":"skipped","reason":"CUDA required and no GPU on the submitting host"},indent=2))' "$smoke/results/manifest.json"
fi
