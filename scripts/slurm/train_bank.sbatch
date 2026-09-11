#!/bin/bash
#SBATCH --account=bfir-dtai-gh
#SBATCH --job-name=astro-bank
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p results/logs results/exp1/adapters
.venv/bin/astro-risk train-adapter \
  --config configs/exp1_bank.yaml \
  --manifest results/exp1/manifest.csv \
  --index "${SLURM_ARRAY_TASK_ID}" \
  --output-root results/exp1/adapters

