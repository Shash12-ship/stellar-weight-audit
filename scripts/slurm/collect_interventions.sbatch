#!/bin/bash
#SBATCH --account=bfir-dtai-gh
#SBATCH --job-name=astro-collect
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p results/logs results/exp3
.venv/bin/astro-risk collect-interventions --root results/exp3/interventions --output results/exp3/all_interventions.csv

