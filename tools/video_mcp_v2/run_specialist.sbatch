#!/bin/bash
#SBATCH --job-name=vr_specialist
#SBATCH --account=pli_x
#SBATCH --partition=pli
#SBATCH --qos=pli-low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=00:30:00
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
exec "$VR_SPECIALIST_PYTHON" "$VR_SPECIALIST_TOOL_DIR/specialist_inference.py" "$@"
