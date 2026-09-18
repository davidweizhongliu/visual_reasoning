#!/bin/bash
#SBATCH --job-name=vstat_eval_map
#SBATCH --account=pli_x
#SBATCH --partition=pli
#SBATCH --qos=pli-low
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_map_%A_%a.out
#SBATCH --error=logs/eval_map_%A_%a.err

# Do NOT add --partition: Della rejects it and routes jobs automatically.

set -euo pipefail

# Weights live on scratch; home has a 50GB quota.
export HF_HOME=/scratch/gpfs/KARTHIKN/dl3533/hf_cache

# Each array task takes one quarter of the questions and writes its own
# _shard<N>.jsonl, so the four jobs never touch the same file.
export NUM_SHARDS=4
export SHARD=$SLURM_ARRAY_TASK_ID

module purge
module load anaconda3/2026.7
conda activate llava-ov2

echo "node:  $(hostname)"
echo "job:   $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID (shard $SHARD of $NUM_SHARDS)"
echo "start: $(date)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
echo

# The script resumes from its own shard file, so resubmitting after a timeout
# picks up where the previous job stopped.
python "$SLURM_SUBMIT_DIR/inference/full_llava_ov_2_8b_evaluation_map.py"

echo
echo "end: $(date)"
