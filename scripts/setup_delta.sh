#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTORCH_MODULE="${DELTA_PYTORCH_MODULE:-python/miniforge3_pytorch}"
ENV_DIR="${ASTRO_ENV_DIR:-${PROJECT_DIR}/.venv}"

module reset
module load "${PYTORCH_MODULE}"
conda activate base

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  python -m venv --system-site-packages "${ENV_DIR}"
fi
source "${ENV_DIR}/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e "${PROJECT_DIR}[data,dev]"

python -c 'import torch; print("torch", torch.__version__, "CUDA", torch.cuda.is_available())'
astro-risk --help >/dev/null

printf 'Environment ready. In future shells run:\n'
printf '  module load %s\n' "${PYTORCH_MODULE}"
printf '  conda activate base\n'
printf '  source %s/bin/activate\n' "${ENV_DIR}"

