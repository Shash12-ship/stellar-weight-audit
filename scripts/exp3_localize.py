from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from astro_lora_risk.features import combine_kernels, load_kernel_bundle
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
        "--output-dir",
        default="results/exp3/localization",
    )
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    results = pd.read_csv(config["results_csv"])
    kernels, metadata = load_kernel_bundle(config["kernel_bundle"])

    if results.run_id.tolist() != metadata["run_ids"]:
        raise ValueError(
            "Kernel bundle and results table run order differ."
        )

    targets = [
        t for t in config["targets"]
        if t in results.columns
    ]

    if not targets:
        raise ValueError("No configured targets found.")

    y = results[targets].to_numpy(dtype=float)
    mechanisms = results["mechanism"].astype(str).to_numpy()

    modules = list(metadata["modules"])
    all_modules = set(range(len(modules)))

    rows = []

    for held_out in np.unique(mechanisms):
        print(f"\n===== HELD OUT: {held_out} =====")

        test = np.flatnonzero(mechanisms == held_out)
        train = np.flatnonzero(mechanisms != held_out)

        #
        # IMPORTANT:
        # hyperparameters are chosen using TRAINING mechanisms only.
        #
        beta, ridge = select_hyperparameters(
            kernels,
            mechanisms,
            y,
            train,
        )

        print(
            "beta =",
            beta,
            "ridge =",
            ridge,
            "n_train =",
            len(train),
            "n_test =",
            len(test),
        )

        full_kernel = combine_kernels(kernels, beta)

        full_prediction, _ = kernel_gp_predict(
            full_kernel,
            train,
            test,
            y,
            ridge,
        )

        full_target_mae = np.mean(
            np.abs(full_prediction - y[test]),
            axis=0,
        )

        for module_index, module_name in enumerate(modules):
            reduced_kernel = combine_kernels(
                kernels,
                beta,
                all_modules - {module_index},
            )

            reduced_prediction, _ = kernel_gp_predict(
                reduced_kernel,
                train,
                test,
                y,
                ridge,
            )

            reduced_target_mae = np.mean(
                np.abs(reduced_prediction - y[test]),
                axis=0,
            )

            info = module_metadata(module_name)

            for j, target in enumerate(targets):
                rows.append(
                    {
                        "held_out_mechanism": held_out,
                        "target": target,
                        "module_index": module_index,
                        "module": module_name,
                        **info,
                        "n_train": len(train),
                        "n_test": len(test),
                        "beta_direction": float(beta[0]),
                        "beta_subspace": float(beta[1]),
                        "beta_scale": float(beta[2]),
                        "ridge": float(ridge),
                        "full_mae": float(full_target_mae[j]),
                        "without_module_mae": float(
                            reduced_target_mae[j]
                        ),
                        "importance": float(
                            reduced_target_mae[j]
                            - full_target_mae[j]
                        ),
                    }
                )

    frame = pd.DataFrame(rows)

    long_path = out / "component_by_mechanism_target.csv"
    frame.to_csv(long_path, index=False)

    #
    # Aggregations for the paper.
    #
    module_summary = (
        frame.groupby(
            [
                "module_index",
                "module",
                "block",
                "family",
                "component",
                "depth_group",
            ],
            as_index=False,
        )
        .agg(
            mean_importance=("importance", "mean"),
            median_importance=("importance", "median"),
            mean_abs_importance=(
                "importance",
                lambda x: np.mean(np.abs(x)),
            ),
            positive_fraction=(
                "importance",
                lambda x: np.mean(np.asarray(x) > 0),
            ),
        )
        .sort_values(
            "mean_importance",
            ascending=False,
        )
    )

    module_summary.to_csv(
        out / "by_module.csv",
        index=False,
    )

    depth_summary = (
        frame.groupby(
            ["block"],
            as_index=False,
        )
        .agg(
            mean_importance=("importance", "mean"),
            mean_abs_importance=(
                "importance",
                lambda x: np.mean(np.abs(x)),
            ),
        )
        .sort_values("block")
    )

    depth_summary.to_csv(
        out / "by_depth.csv",
        index=False,
    )

    family_summary = (
        frame.groupby(
            ["family"],
            as_index=False,
        )
        .agg(
            mean_importance=("importance", "mean"),
            mean_abs_importance=(
                "importance",
                lambda x: np.mean(np.abs(x)),
            ),
        )
    )

    family_summary.to_csv(
        out / "by_family.csv",
        index=False,
    )

    component_summary = (
        frame.groupby(
            ["component"],
            as_index=False,
        )
        .agg(
            mean_importance=("importance", "mean"),
            mean_abs_importance=(
                "importance",
                lambda x: np.mean(np.abs(x)),
            ),
        )
        .sort_values(
            "mean_importance",
            ascending=False,
        )
    )

    component_summary.to_csv(
        out / "by_component.csv",
        index=False,
    )

    depth_group_summary = (
        frame.groupby(
            ["depth_group"],
            as_index=False,
        )
        .agg(
            mean_importance=("importance", "mean"),
            mean_abs_importance=(
                "importance",
                lambda x: np.mean(np.abs(x)),
            ),
        )
    )

    depth_group_summary.to_csv(
        out / "by_depth_group.csv",
        index=False,
    )

    #
    # Mechanism x module matrix.
    #
    mechanism_module = (
        frame.groupby(
            [
                "held_out_mechanism",
                "module_index",
                "module",
            ],
            as_index=False,
        )["importance"]
        .mean()
    )

    mechanism_module.to_csv(
        out / "mechanism_by_module.csv",
        index=False,
    )

    print("\n=================================")
    print("3A LOCALIZATION COMPLETE")
    print("=================================")
    print("rows:", len(frame))
    print("mechanisms:", frame.held_out_mechanism.nunique())
    print("targets:", frame.target.nunique())
    print("modules:", frame.module.nunique())

    print("\nTOP MODULES:")
    print(
        module_summary.head(15).to_string(index=False)
    )

    print("\nBY FAMILY:")
    print(
        family_summary.to_string(index=False)
    )

    print("\nBY COMPONENT:")
    print(
        component_summary.to_string(index=False)
    )

    print("\nBY DEPTH GROUP:")
    print(
        depth_group_summary.to_string(index=False)
    )


if __name__ == "__main__":
    main()
