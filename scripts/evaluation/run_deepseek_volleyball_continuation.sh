#!/usr/bin/env bash
# Launch manually in tmux: wait for existing inference, then answer and grade index 74.
set -euo pipefail
if (( $# )); then
    echo 'Usage: bash scripts/evaluation/run_deepseek_volleyball_continuation.sh' >&2
    exit 2
fi
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
cd -- "$repo_root"
: "${DEEPSEEK_API_KEY:?Export DEEPSEEK_API_KEY in this tmux shell first}"
# A copied DRY_RUN export must not accidentally bypass inference verification.
unset DRY_RUN
probe='scripts/evaluation/results/requirements_probe/needs_probe_staged_volleyball74_01'
downloads='scripts/evaluation/results/model_downloads/volleyball74_downloads_01'
inference='scripts/evaluation/results/model_inference/volleyball74_inference_01'
tag='volleyball74_expanded_01'
output="scripts/evaluation/results/expanded_pipeline/$tag"
for required in "$probe/reports.json" "$downloads/downloads.json" "$inference/run.json" "$inference/run.lock"; do
    if [[ ! -f "$required" ]]; then
        echo "Missing prerequisite: $required" >&2
        exit 1
    fi
done
mkdir -p -- "$output"
exec 8>"$output/continuation.lock"
flock -n 8 || { echo 'This continuation is already waiting/running.' >&2; exit 1; }
exec > >(tee -a "$output/continuation.log") 2>&1
date -Is
echo "Waiting for $inference to release its run lock."
# The inference runner holds this lock through report validation and publication.
# Opening read-only avoids modifying any active inference files.
exec 9<"$inference/run.lock"
flock 9
flock -u 9
exec 9<&-
echo 'Inference agent stopped. Verify completed results or resume the SAME run (90,000-second allowance).'
# Successful reports are reused after hash verification. Interrupted/timed-out runs
# recover existing request state and Slurm jobs rather than starting a fresh tag.
# Any remaining failure stops this script before answering or grading.
bash "$script_dir/run_deepseek_model_inference.sh" \
    --downloads "$downloads" --index 74 --workers 3 --timeout 90000 \
    --tag volleyball74_inference_01
echo 'Inference complete. Starting final answering, strict grading, and MRA grading.'
bash "$script_dir/run_deepseek_expanded_pipeline.sh" \
    --probe "$probe" --downloads "$downloads" --inference "$inference" \
    --index 74 --workers 3 --tag "$tag"
echo 'Volleyball continuation complete.'
