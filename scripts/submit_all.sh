#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -z "${DELTA_ACCOUNT:-}" ]]; then
  printf 'Set DELTA_ACCOUNT to your allocation, for example: export DELTA_ACCOUNT=abc123\n' >&2
  exit 2
fi

mkdir -p results/exp1 results/logs
astro-risk make-manifest --config configs/exp1_bank.yaml --output results/exp1/manifest.csv
MAX_INDEX="$(python -c 'import pandas as pd; print(int(pd.read_csv("results/exp1/manifest.csv").array_index.max()))')"

BASE_JOB="$(sbatch --parsable --account="${DELTA_ACCOUNT}" scripts/slurm/train_base.sbatch)"
BANK_JOB="$(sbatch --parsable --account="${DELTA_ACCOUNT}" --dependency="afterok:${BASE_JOB}" --array="0-${MAX_INDEX}%20" scripts/slurm/train_bank.sbatch)"
ANALYZE_JOB="$(sbatch --parsable --account="${DELTA_ACCOUNT}" --dependency="afterok:${BANK_JOB}" scripts/slurm/analyze.sbatch)"
REPAIR_JOB="$(sbatch --parsable --account="${DELTA_ACCOUNT}" --dependency="afterok:${ANALYZE_JOB}" --array="0-${MAX_INDEX}%20" scripts/slurm/intervene.sbatch)"
FINAL_JOB="$(sbatch --parsable --account="${DELTA_ACCOUNT}" --dependency="afterok:${REPAIR_JOB}" scripts/slurm/collect_interventions.sbatch)"

printf 'Submitted base=%s bank=%s analyze=%s repair=%s collect=%s\n' "${BASE_JOB}" "${BANK_JOB}" "${ANALYZE_JOB}" "${REPAIR_JOB}" "${FINAL_JOB}"

