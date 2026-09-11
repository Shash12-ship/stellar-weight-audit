from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def reliability_atlas(results_csv: str | Path, output_dir: str | Path) -> pd.DataFrame:
    results = pd.read_csv(results_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    measures = [
        column
        for column in [
            "delta_all_rmse",
            "delta_mp_rmse",
            "delta_vmp_recall",
            "delta_all_mdf_wasserstein",
        ]
        if column in results
    ]
    summary = results.groupby(["mechanism", "strength"])[measures].agg(["mean", "std", "count"])
    summary.to_csv(output_dir / "mechanism_summary.csv")
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    groups = results.groupby("mechanism")
    for mechanism, frame in groups:
        axes[0].scatter(frame.delta_all_rmse, frame.delta_mp_rmse, label=mechanism, alpha=0.75)
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set(
        xlabel="change in global RMSE (lower is better)",
        ylabel="change in metal-poor RMSE",
        title="Silent-failure quadrant",
    )
    axes[0].legend(fontsize=7)
    if "delta_mp_rmse" in results:
        order = results.groupby("mechanism").delta_mp_rmse.mean().sort_values().index
        values = [
            results.loc[results.mechanism == mechanism, "delta_mp_rmse"] for mechanism in order
        ]
        axes[1].boxplot(values, tick_labels=order, vert=True)
        axes[1].tick_params(axis="x", rotation=45, labelsize=8)
        axes[1].axhline(0, color="black", linewidth=0.8)
        axes[1].set(ylabel="change in metal-poor RMSE", title="Reliability by failure mechanism")
    figure.tight_layout()
    figure.savefig(output_dir / "reliability_atlas.png", dpi=180)
    plt.close(figure)
    return summary.reset_index()
