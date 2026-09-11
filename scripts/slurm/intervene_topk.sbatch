#!/bin/bash
#SBATCH --account=bfir-dtai-gh
#SBATCH --job-name=astro-topk
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x-%A_%a.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

CONFIG="${EXP3_CONFIG:?EXP3_CONFIG must be set}"
OUTPUT_ROOT="${EXP3_OUTPUT_ROOT:?EXP3_OUTPUT_ROOT must be set}"

mkdir -p results/logs "${OUTPUT_ROOT}"

.venv/bin/astro-risk intervene \
  --config "${CONFIG}" \
  --run-index "${SLURM_ARRAY_TASK_ID}" \
  --output-dir "${OUTPUT_ROOT}"
