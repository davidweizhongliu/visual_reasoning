#!/bin/bash
#SBATCH --job-name=gputest
#SBATCH --account=karthikn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=logs/gputest_%j.out
#SBATCH --error=logs/gputest_%j.err

echo "hello from $(hostname) at $(date)"
echo "job id: $SLURM_JOB_ID"
echo

nvidia-smi

echo
echo "done"
