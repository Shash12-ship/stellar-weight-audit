#!/bin/bash
#SBATCH --account=bfir-dtai-gh
#SBATCH --job-name=astro-base
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p results/logs results/base
.venv/bin/astro-risk train-base --config configs/exp1_bank.yaml --output results/base/specclip_feh.pt

