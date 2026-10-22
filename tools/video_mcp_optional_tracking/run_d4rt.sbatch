#!/bin/bash
#SBATCH --job-name=d4rt_track
#SBATCH --account=pli_x
#SBATCH --partition=pli
#SBATCH --qos=pli-low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=01:00:00
#SBATCH --output=d4rt_%j.out
#SBATCH --error=d4rt_%j.err

set -euo pipefail
D4RT_TOOL_DIR="${D4RT_TOOL_DIR:-$SLURM_SUBMIT_DIR/tools/video_mcp_optional_tracking}"
D4RT_PYTHON="${D4RT_PYTHON:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/d4rt/bin/python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HUB_OFFLINE=1
command -v ffmpeg >/dev/null
command -v ffprobe >/dev/null
exec "$D4RT_PYTHON" "$D4RT_TOOL_DIR/d4rt_inference.py" "$@"
