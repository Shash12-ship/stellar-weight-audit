#!/bin/bash
#SBATCH --account=bfir-dtai-gh
#SBATCH --job-name=astro-analyze
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p results/logs results/exp1 results/exp2
.venv/bin/astro-risk collect --adapter-root results/exp1/adapters --output results/exp1/results.csv
.venv/bin/astro-risk atlas --results results/exp1/results.csv --output-dir results/exp1/atlas
.venv/bin/astro-risk features --results results/exp1/results.csv --output results/exp2/structural_kernels.npz
.venv/bin/astro-risk forecast --config configs/exp2_forecast.yaml --output-dir results/exp2/forecast
.venv/bin/astro-risk importance --config configs/exp2_forecast.yaml --output results/exp2/component_importance.csv
.venv/bin/astro-risk select-next --config configs/exp2_forecast.yaml --output results/exp2/next_adapters.csv --count 12

