from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from astro_lora_risk.features import (
    combine_kernels,
    load_kernel_bundle,
)
from astro_lora_risk.forecasting import (
    kernel_gp_predict,
    select_hyperparameters,
)


def module_metadata(name: str) -> dict:
    parts = name.split(".")

    try:
        block = int(parts[2])
    except Exception:
        block = -1

    if ".attention." in name:
        family = "attention"
        component = parts[-1]
    elif ".mlp." in name:
        family = "mlp"
        component = "mlp." + parts[-1]
    else:
        family = "other"
        component = parts[-1]

    if block in (0, 1):
        depth_group = "early"
    elif block in (2, 3):
        depth_group = "middle"
    elif block in (4, 5):
        depth_group = "late"
    else:
        depth_group = "unknown"

    return {
        "block": block,
        "family": family,
        "component": component,
        "depth_group": depth_group,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/exp2_forecast.yaml",
    )

    parser.add_argument(
        "--output",
        default=(
            "results/exp3/localization/"
            "component_crossfit_by_target_run.csv"
        ),
    )

    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    results = pd.read_csv(config["results_csv"])

    kernels, metadata = load_kernel_bundle(
        config["kernel_bundle"]
    )

    if results.run_id.tolist() != metadata["run_ids"]:
        raise ValueError(
            "Kernel/results ordering differs."
        )

    targets = [
        t for t in config["targets"]
        if t in results.columns
    ]

    y = results[targets].to_numpy(dtype=float)
    mechanisms = results.mechanism.astype(str).to_numpy()

    modules = list(metadata["modules"])
    all_modules = set(range(len(modules)))

    rows = []

    for held_out in np.unique(mechanisms):

        print(f"===== {held_out} =====")

        test = np.flatnonzero(
            mechanisms == held_out
        )

        train = np.flatnonzero(
            mechanisms != held_out
        )

        #
        # Still nested:
        # held-out mechanism is not used for HP selection.
        #
        beta, ridge = select_hyperparameters(
            kernels,
            mechanisms,
            y,
            train,
        )

        full_kernel = combine_kernels(
            kernels,
            beta,
        )

        full_prediction, _ = kernel_gp_predict(
            full_kernel,
            train,
            test,
            y,
            ridge,
        )

        #
        # Cache reduced predictions for each module.
        #
        reduced_predictions = {}

        for module_index in range(len(modules)):

            reduced_kernel = combine_kernels(
                kernels,
                beta,
                all_modules - {module_index},
            )

            prediction, _ = kernel_gp_predict(
                reduced_kernel,
                train,
                test,
                y,
                ridge,
            )

            reduced_predictions[module_index] = prediction

        #
        # For each target adapter j, calculate localization
        # from the OTHER held-out-mechanism adapters only.
        #
        for excluded_local, excluded_global in enumerate(test):

            reference_local = np.array(
                [
                    q
                    for q in range(len(test))
                    if q != excluded_local
                ],
                dtype=int,
            )

            if len(reference_local) == 0:
                continue

            full_error = np.abs(
                full_prediction[reference_local]
                - y[test[reference_local]]
            )

            full_mae = full_error.mean(axis=0)

            target_run_id = str(
                results.run_id.iloc[excluded_global]
            )

            for module_index, module_name in enumerate(modules):

                reduced_prediction = reduced_predictions[
                    module_index
                ]

                reduced_error = np.abs(
                    reduced_prediction[reference_local]
                    - y[test[reference_local]]
                )

                reduced_mae = reduced_error.mean(axis=0)

                info = module_metadata(module_name)

                for target_index, target in enumerate(targets):

                    rows.append(
                        {
                            "target_run_id": target_run_id,
                            "held_out_mechanism": held_out,
                            "target": target,
                            "module_index": module_index,
                            "module": module_name,
                            **info,
                            "reference_count": len(reference_local),
                            "beta_direction": float(beta[0]),
                            "beta_subspace": float(beta[1]),
                            "beta_scale": float(beta[2]),
                            "ridge": float(ridge),
                            "full_reference_mae": float(
                                full_mae[target_index]
                            ),
                            "without_module_reference_mae": float(
                                reduced_mae[target_index]
                            ),
                            "importance": float(
                                reduced_mae[target_index]
                                - full_mae[target_index]
                            ),
                        }
                    )

    frame = pd.DataFrame(rows)

    output = Path(args.output)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(output, index=False)

    print("\n===== COMPLETE =====")
    print("rows:", len(frame))
    print(
        "target runs:",
        frame.target_run_id.nunique(),
    )
    print(
        "mechanisms:",
        frame.held_out_mechanism.nunique(),
    )
    print(
        "targets:",
        frame.target.nunique(),
    )
    print(
        "modules:",
        frame.module.nunique(),
    )
    print("output:", output)


if __name__ == "__main__":
    main()
