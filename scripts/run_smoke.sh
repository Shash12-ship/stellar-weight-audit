#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

astro-risk make-synthetic --output data/synthetic.h5 --samples 240 --length 64 --seed 7
astro-risk train-base --config configs/smoke.yaml --output results/smoke/base.pt
astro-risk make-manifest --config configs/smoke.yaml --output results/smoke/manifest.csv

MAX_INDEX="$(python -c 'import pandas as pd; print(int(pd.read_csv("results/smoke/manifest.csv").array_index.max()))')"
for INDEX in $(seq 0 "${MAX_INDEX}"); do
  astro-risk train-adapter --config configs/smoke.yaml --manifest results/smoke/manifest.csv --index "${INDEX}" --output-root results/smoke/adapters
done

astro-risk collect --adapter-root results/smoke/adapters --output results/smoke/results.csv
astro-risk atlas --results results/smoke/results.csv --output-dir results/smoke/atlas
astro-risk features --results results/smoke/results.csv --output results/smoke/kernels.npz
astro-risk forecast --config configs/smoke_forecast.yaml --output-dir results/smoke/forecast
astro-risk importance --config configs/smoke_forecast.yaml --output results/smoke/component_importance.csv
astro-risk intervene --config configs/smoke_intervene.yaml --run-index 0 --output-dir results/smoke/interventions

printf 'Smoke test complete: results/smoke\n'

