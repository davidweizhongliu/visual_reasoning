#!/bin/bash
#SBATCH --job-name=vr_model_builder
#SBATCH --account=pli_x
#SBATCH --partition=pli
#SBATCH --qos=pli-low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=02:00:00

set -euo pipefail
: "${VR_BUILDER_TOOL_DIR:?}"
: "${VR_BUILDER_RUNNER_PYTHON:?}"
: "${VR_BUILDER_BASE_PYTHON:?}"
: "${VR_BUILDER_UV:?}"

plan=""
video=""
results=""
while (($#)); do
  case "$1" in
    --plan) plan="$2"; shift 2 ;;
    --video) video="$2"; shift 2 ;;
    --output) results="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -f "$plan" && -f "$video" && -n "$results" ]] || { echo 'Missing builder inputs' >&2; exit 2; }
candidate="$(dirname -- "$results")"
build="$candidate/build"
mkdir -p "$build" "$results"

# Failures in setup/bubblewrap must be visible to the status tool, too.
record_failure() {
  failure_code=$?
  trap - EXIT
  if (( failure_code != 0 )) && [[ ! -f "$results/manifest.json" ]]; then
    "$VR_BUILDER_RUNNER_PYTHON" -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); b=pathlib.Path(sys.argv[2]); d=json.loads(b.read_text()) if b.is_file() else {}; p.write_text(json.dumps({"status":"failed","stage":d.get("stage","sandbox/build"),"error":d.get("error","Slurm wrapper failed; inspect model_inference_logs")},indent=2))' "$results/manifest.json" "$build/build_manifest.json"
  fi
  exit "$failure_code"
}
trap record_failure EXIT

# Only selected files are mounted, never the whole shared model store. The
# online setup stage cannot see checkpoint contents; inference gets them read-only.
"$VR_BUILDER_RUNNER_PYTHON" "$VR_BUILDER_TOOL_DIR/model_builder_worker.py" mounts \
  --plan "$plan" --output "$candidate/cache_mounts"
mapfile -d '' -t cache_mounts < "$candidate/cache_mounts"

base_root="$(cd -- "$(dirname -- "$VR_BUILDER_BASE_PYTHON")/.." && pwd)"
runner_root="$(cd -- "$(dirname -- "$VR_BUILDER_RUNNER_PYTHON")/.." && pwd)"
# Relocate the runner runtime to a sandbox-owned path. Compute nodes can have
# /usr/licensed symlinked to an automount outside /usr: reproducing that absolute
# path inside the sandbox fails even when the host interpreter works.
runner_base_root="$("$VR_BUILDER_RUNNER_PYTHON" -c 'import pathlib,sys; print(pathlib.Path(sys.base_prefix).resolve())')"
runner_binary="$("$VR_BUILDER_RUNNER_PYTHON" -c 'import pathlib,sys; print(pathlib.Path(sys._base_executable).resolve().relative_to(pathlib.Path(sys.base_prefix).resolve()))')"
runner_site="$("$VR_BUILDER_RUNNER_PYTHON" -c 'import pathlib,sys,sysconfig; print(pathlib.Path(sysconfig.get_path("purelib")).relative_to(pathlib.Path(sys.prefix)))')"
[[ -d "$runner_base_root" ]] || { echo 'Missing runner base Python installation' >&2; exit 1; }
# Use the real executable, bypassing the venv's absolute Python symlink. Load
# only its installed packages; -I -S excludes ambient Python paths/site hooks.
# No PYTHONHOME/PYTHONPATH override leaks into the separate model environment.
runner_command=("/runner_python/$runner_binary" -I -S -c
  'import runpy,site,sys; site.addsitedir(sys.argv[1]); del sys.argv[:2]; runpy.run_path(sys.argv[0], run_name="__main__")'
  "/runner_venv/$runner_site" /runner/model_builder_worker.py)

# Online stage: only the immutable plan and an empty build directory are visible.
# The evaluation video, dataset tree, DSH sessions, and credentials are not mounted.
env -i PATH=/usr/bin:/bin \
  bwrap --die-with-parent --unshare-pid --unshare-ipc --unshare-uts \
  --ro-bind /usr /usr --ro-bind /bin /bin --ro-bind /lib /lib --ro-bind /lib64 /lib64 \
  --ro-bind /etc /etc --proc /proc --dev /dev --tmpfs /tmp \
  --ro-bind "$runner_base_root" /runner_python \
  --dir /uv --dir /request \
  --ro-bind "$base_root" /base --ro-bind "$runner_root" /runner_venv \
  --ro-bind "$VR_BUILDER_TOOL_DIR" /runner --ro-bind "$VR_BUILDER_UV" /uv/uv \
  --ro-bind "$plan" /request/plan.json --bind "$build" /build \
  --setenv HOME /tmp --setenv PYTHONNOUSERSITE 1 --chdir /build \
  "${runner_command[@]}" build \
  --plan /request/plan.json --output /build

# Offline stage: the built model and copied video are visible, but the network,
# home directory, project tree, DSH state, and credentials are absent.
env -i SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-8}" \
  bwrap --die-with-parent --unshare-pid --unshare-ipc --unshare-uts --unshare-net \
  --ro-bind /usr /usr --ro-bind /bin /bin --ro-bind /lib /lib --ro-bind /lib64 /lib64 \
  --ro-bind /etc /etc --proc /proc --dev-bind /dev /dev --ro-bind /sys /sys --tmpfs /tmp \
  --ro-bind "$runner_base_root" /runner_python \
  --dir /request --dir /input --dir /output --dir /cached "${cache_mounts[@]}" \
  --ro-bind "$base_root" /base --ro-bind "$runner_root" /runner_venv \
  --ro-bind "$VR_BUILDER_TOOL_DIR" /runner --ro-bind "$build" /build \
  --ro-bind "$plan" /request/plan.json --ro-bind "$video" /input/video.mp4 \
  --bind "$results" /output --setenv HOME /tmp --setenv PYTHONNOUSERSITE 1 --chdir /build \
  "${runner_command[@]}" infer \
  --plan /request/plan.json --build /build --video /input/video.mp4 --output /output
