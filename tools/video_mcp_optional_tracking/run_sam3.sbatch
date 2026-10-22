#!/bin/bash
#SBATCH --job-name=sam3_track
#SBATCH --account=pli_x
#SBATCH --partition=pli
#SBATCH --qos=pli-low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=sam3_%j.out
#SBATCH --error=sam3_%j.err

set -euo pipefail

# Submit from the visual_reasoning repository root. Slurm spools this script,
# so locating the Python runner relative to $0 would be incorrect.
SAM3_TOOL_DIR="${SAM3_TOOL_DIR:-$SLURM_SUBMIT_DIR/tools/video_mcp_optional_tracking}"
SAM3_PYTHON="${SAM3_PYTHON:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/sam3/bin/python}"
export HF_HOME="${HF_HOME:-/scratch/gpfs/KARTHIKN/dl3533/hf_cache}"
export HF_HUB_OFFLINE=1
export SAM3_CHECKPOINT="${SAM3_CHECKPOINT:-$HF_HOME/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

if [ ! -f "$SAM3_TOOL_DIR/sam3_inference.py" ]; then
    echo "Submit from the repository root or export SAM3_TOOL_DIR." >&2
    exit 1
fi
command -v ffmpeg >/dev/null
command -v ffprobe >/dev/null
exec "$SAM3_PYTHON" "$SAM3_TOOL_DIR/sam3_inference.py" "$@"
