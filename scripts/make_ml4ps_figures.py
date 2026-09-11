from __future__ import annotations

from pathlib import Path
import re
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


# ============================================================
# Paths
# ============================================================

OUT = Path("figures/ml4ps_v2")
OUT.mkdir(parents=True, exist_ok=True)

EXP1 = Path("results/exp1/results.csv")
FORECAST = Path("results/exp2/forecast/forecast_scores.csv")
RISK_MAP = Path("results/exp2/forecast/risk_map.csv")
LOCALIZATION = Path(
    "results/exp3/localization/component_crossfit_by_target_run.csv"
)
MATCHED = Path(
    "results/exp3/final_analysis/component_matched_summary.csv"
)
RANDOM = Path(
    "results/exp3/final_analysis/random_null_summary.csv"
)


# ============================================================
# Publication style
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,

    # No bold subplot titles.
    "axes.titleweight": "normal",

    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3,
    "ytick.major.size": 3,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


MECH_ORDER = [
    "clean",
    "continuum_tilt",
    "metal_poor_label_offset",
    "population_imbalance",
    "resolution_shift",
    "snr_selection",
    "wavelength_mask",
]

MECH_LABELS = {
    "clean": "Clean",
    "continuum_tilt": "Continuum tilt",
    "metal_poor_label_offset": "MP label offset",
    "population_imbalance": "Population imbalance",
    "resolution_shift": "Resolution shift",
    "snr_selection": "S/N selection",
    "wavelength_mask": "Wavelength mask",
}

TARGET_ORDER = [
    "delta_all_rmse",
    "delta_mp_rmse",
    "delta_mp_mae",
    "delta_all_mdf_wasserstein",
    "delta_mp_bias",
]

TARGET_LABELS = {
    "delta_all_rmse": "All RMSE",
    "delta_mp_rmse": "MP RMSE",
    "delta_mp_mae": "MP MAE",
    "delta_all_mdf_wasserstein": r"MDF $W_1$",
    "delta_mp_bias": "MP bias",
}

MODEL_LABELS = {
    "structural_kernel": "Structural kernel",
    "weight_statistics": "Weight statistics",
    "training_metadata": "Training metadata",
}


# Restrained consistent palette.
BLUE = "#3B78A3"
ORANGE = "#D9863D"
GRAY = "#8B8B8B"
DARK = "#292929"
LIGHT_GRAY = "#E8E8E8"

MECH_COLORS = {
    "clean": "#777777",
    "continuum_tilt": "#D95F02",
    "metal_poor_label_offset": "#1B9E77",
    "population_imbalance": "#7570B3",
    "resolution_shift": "#E7298A",
    "snr_selection": "#66A61E",
    "wavelength_mask": "#A6761D",
}


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax, label, x=-0.10, y=1.04):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=DARK,
        clip_on=False,
    )


def save(fig, name):
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight",
        pad_inches=0.04,
    )
    fig.savefig(
        OUT / f"{name}.png",
        bbox_inches="tight",
        pad_inches=0.04,
        dpi=300,
    )
    plt.close(fig)


# ============================================================
# FIGURE 1
# Setup + failure profiles
# ============================================================

def figure1():

    df = pd.read_csv(EXP1)

    means = (
        df.groupby("mechanism")[TARGET_ORDER]
        .mean()
        .reindex(MECH_ORDER)
    )

    denom = means.abs().max(axis=0).replace(0, 1.0)
    scaled = means / denom

    fig = plt.figure(figsize=(7.1, 2.75))

    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[0.78, 2.05],
        left=0.04,
        right=0.97,
        bottom=0.22,
        top=0.94,
        wspace=0.30,
    )

    # --------------------------------------------------------
    # a: compact pipeline
    # --------------------------------------------------------

    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")

# panel_label(ax, "a", x=-0.04, y=1.00)

    labels = [
        "Stellar-spectrum\nfoundation model",
        "LoRA adaptation",
        "7 controlled\nconditions",
        "Scientific metrics\n+ weight audit",
    ]

    ys = [0.83, 0.61, 0.39, 0.17]

    for i, (y, text) in enumerate(zip(ys, labels)):

        rect = FancyBboxPatch(
            (0.12, y - 0.065),
            0.72, 0.13,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            linewidth=0.85,
            edgecolor="#555555",
            facecolor="#FAFAFA",
            transform=ax.transAxes,
        )

        ax.add_patch(rect)

        ax.text(
            0.48, y,
            text,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8.7,
            color=DARK,
        )

        if i < len(ys) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (0.48, y - 0.075),
                    (0.48, ys[i + 1] + 0.075),
                    transform=ax.transAxes,
                    arrowstyle="-|>",
                    mutation_scale=9,
                    linewidth=0.8,
                    color="#666666",
                )
            )


    # --------------------------------------------------------
    # b: failure atlas
    # --------------------------------------------------------

    ax = fig.add_subplot(gs[0, 1])

    panel_label(ax, "b", x=-0.07, y=1.00)

    im = ax.imshow(
        scaled.values,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        aspect="auto",
        interpolation="nearest",
    )

    ax.set_yticks(np.arange(len(MECH_ORDER)))
    ax.set_yticklabels(
        [MECH_LABELS[m] for m in MECH_ORDER]
    )

    ax.set_xticks(np.arange(len(TARGET_ORDER)))
    ax.set_xticklabels(
        [TARGET_LABELS[t] for t in TARGET_ORDER],
        rotation=0,
        ha="center",
    )

    ax.tick_params(length=0)

    # White cell borders.
    for y in np.arange(0.5, len(MECH_ORDER), 1):
        ax.axhline(y, color="white", lw=1.0)

    for x in np.arange(0.5, len(TARGET_ORDER), 1):
        ax.axvline(x, color="white", lw=1.0)

    # compact horizontal colorbar beneath heatmap
    box = ax.get_position()

    cax = fig.add_axes([
        box.x0 + 0.13 * box.width,
        0.075,
        0.74 * box.width,
        0.025,
    ])

    cb = fig.colorbar(
        im,
        cax=cax,
        orientation="horizontal",
    )

    cb.set_ticks([-1, 0, 1])

    cb.set_label(
        "Signed mean residual, normalized within each metric",
        fontsize=8.0,
        labelpad=2,
    )

    cb.ax.tick_params(
        labelsize=7.5,
        length=2,
    )

    save(fig, "figure1_scientific_failure_atlas")


# ============================================================
# FIGURE 2
# Weight structure + forecasting boundary
# ============================================================

def risk_coordinates(frame):

    candidates = [
        ("pc1", "pc2"),
        ("pc_1", "pc_2"),
        ("kpca1", "kpca2"),
        ("kpca_1", "kpca_2"),
        ("component_1", "component_2"),
        ("x", "y"),
    ]

    lower = {
        c.lower(): c
        for c in frame.columns
    }

    for a, b in candidates:
        if a in lower and b in lower:
            return lower[a], lower[b]

    numeric = list(
        frame.select_dtypes(include=[np.number]).columns
    )

    ignore = set(TARGET_ORDER)

    numeric = [
        c for c in numeric
        if c not in ignore
    ]

    return numeric[0], numeric[1]


def figure2():

    scores = pd.read_csv(FORECAST)
    risk = pd.read_csv(RISK_MAP)
    exp1 = pd.read_csv(EXP1)

    if "mechanism" not in risk.columns:
        risk = risk.merge(
            exp1[["run_id", "mechanism"]],
            on="run_id",
            how="left",
        )

    xcol, ycol = risk_coordinates(risk)

    fig = plt.figure(figsize=(7.1, 2.85))

    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.02, 1.25],
        left=0.10,
        right=0.98,
        bottom=0.22,
        top=0.94,
        wspace=0.45,
    )

    # --------------------------------------------------------
    # a: kernel map
    # --------------------------------------------------------

    ax = fig.add_subplot(gs[0, 0])

    panel_label(ax, "a")

    for mech in MECH_ORDER:

        q = risk[
            risk.mechanism.astype(str) == mech
        ]

        ax.scatter(
            q[xcol],
            q[ycol],
            s=25,
            alpha=0.82,
            color=MECH_COLORS[mech],
            edgecolor="white",
            linewidth=0.35,
            label=MECH_LABELS[mech],
        )

    ax.set_xlabel("Kernel-PC 1")
    ax.set_ylabel("Kernel-PC 2")

    clean_axis(ax)

    # Compact 2-column legend below plot.
    ax.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.22),
        columnspacing=0.9,
        handletextpad=0.3,
        borderaxespad=0,
        fontsize=7.2,
    )

    # --------------------------------------------------------
    # b: forecasting
    # --------------------------------------------------------

    ax = fig.add_subplot(gs[0, 1])

    panel_label(ax, "b")

    q = scores[
        scores.target.isin(TARGET_ORDER)
        & scores.model.isin(MODEL_LABELS)
    ]

    y = np.arange(len(TARGET_ORDER))

    models = [
        "structural_kernel",
        "weight_statistics",
        "training_metadata",
    ]

    colors = [
        BLUE,
        GRAY,
        ORANGE,
    ]

    offsets = [-0.21, 0.0, 0.21]

    for model, color, off in zip(
        models,
        colors,
        offsets,
    ):

        vals = (
            q[q.model == model]
            .set_index("target")
            .reindex(TARGET_ORDER)["r2"]
            .to_numpy(float)
        )

        ax.barh(
            y + off,
            vals,
            height=0.18,
            color=color,
            label=MODEL_LABELS[model],
        )

    ax.axvline(
        0,
        color=DARK,
        linewidth=0.85,
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        [TARGET_LABELS[t] for t in TARGET_ORDER]
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        r"Leave-one-mechanism-out $R^2$"
    )

    clean_axis(ax)

    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.025),
        ncol=3,
        fontsize=6.7,
        columnspacing=0.8,
        handletextpad=0.35,
        borderaxespad=0.0,
    )

    save(fig, "figure2_weight_space_boundary")


# ============================================================
# FIGURE 3
# Localization + causal intervention
# ============================================================

def figure3():

    loc = pd.read_csv(LOCALIZATION)
    matched = pd.read_csv(MATCHED)
    random = pd.read_csv(RANDOM)

    # --------------------------------------------------------
    # localization heatmap
    # --------------------------------------------------------

    x = loc[
        loc.target.astype(str) == "delta_mp_rmse"
    ].copy()

    x["abs_importance"] = x.importance.abs()

    block = (
        x.groupby(
            ["held_out_mechanism", "block"]
        )["abs_importance"]
        .mean()
        .unstack("block")
        .reindex(MECH_ORDER)
    )

    block = block.reindex(
        columns=sorted(block.columns)
    )

    denom = block.max(axis=1).replace(0, 1.0)
    block_scaled = block.div(denom, axis=0)

    fig = plt.figure(figsize=(7.1, 5.00))

    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.08, 0.92],
        width_ratios=[1.05, 0.95],
        left=0.12,
        right=0.97,
        bottom=0.14,
        top=0.96,
        hspace=0.58,
        wspace=0.43,
    )

    # --------------------------------------------------------
    # a
    # --------------------------------------------------------

    ax = fig.add_subplot(gs[0, :])

    panel_label(ax, "a", x=-0.055)

    im = ax.imshow(
        block_scaled.values,
        cmap="viridis",
        vmin=0,
        vmax=1,
        aspect="auto",
        interpolation="nearest",
    )

    ax.set_yticks(np.arange(len(MECH_ORDER)))
    ax.set_yticklabels(
        [MECH_LABELS[m] for m in MECH_ORDER]
    )

    ax.set_xticks(np.arange(len(block.columns)))
    ax.set_xticklabels(
        [f"B{int(b)}" for b in block.columns]
    )

    ax.set_xlabel("Transformer block")

    ax.tick_params(length=0)

    for y in np.arange(0.5, len(MECH_ORDER), 1):
        ax.axhline(y, color="white", lw=1.0)

    for xx in np.arange(0.5, len(block.columns), 1):
        ax.axvline(xx, color="white", lw=1.0)

    box = ax.get_position()

    cax = fig.add_axes([
        box.x1 + 0.012,
        box.y0,
        0.012,
        box.height,
    ])

    cb = fig.colorbar(
        im,
        cax=cax,
    )

    cb.set_label(
        "Relative localization",
        fontsize=8.0,
    )

    cb.ax.tick_params(
        labelsize=7.5,
    )

    # --------------------------------------------------------
    # b: pooled causal result
    #
    # Plot improvement = - delta RMSE,
    # so upward / positive is intuitive.
    # --------------------------------------------------------

    ax = fig.add_subplot(gs[1, 0])

    panel_label(ax, "b")

    mq = (
        matched[
            matched.scope == "corrupted72"
        ]
        .set_index("alpha")
    )

    rq = (
        random[
            random.scope == "corrupted72"
        ]
        .set_index("alpha")
    )

    alphas = [0.25, 0.5]

    xpos = np.arange(2)

    localized = np.array([
        -mq.loc[a, "mean_localized_mp_rmse"]
        for a in alphas
    ])

    component = np.array([
        -mq.loc[a, "mean_control_mp_rmse"]
        for a in alphas
    ])

    random_mean = np.array([
        -rq.loc[a, "random_null_mean"]
        for a in alphas
    ])

    width = 0.21

    ax.bar(
        xpos - width,
        localized,
        width,
        color=BLUE,
        label="Localized",
    )

    ax.bar(
        xpos,
        component,
        width,
        color=ORANGE,
        label="Component match",
    )

    ax.bar(
        xpos + width,
        random_mean,
        width,
        color=GRAY,
        label="Random null",
    )

    ax.axhline(
        0,
        color=DARK,
        lw=0.8,
    )

    ax.set_xticks(xpos)
    ax.set_xticklabels(["25%", "50%"])

    ax.set_xlabel("Target removal")
    ax.set_ylabel("Improvement in MP RMSE")

    clean_axis(ax)

    ymax = max(localized.max(), component.max(), random_mean.max())

    for i, a in enumerate(alphas):

        p = rq.loc[
            a,
            "empirical_random_control_p",
        ]

        ax.text(
            xpos[i],
            ymax * 1.08,
            rf"random-null $p={p:.3f}$",
            ha="center",
            va="bottom",
            fontsize=6.8,
        )

    ax.set_ylim(
        0,
        ymax * 1.28,
    )

    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.035),
        ncol=3,
        fontsize=6.8,
        columnspacing=0.8,
        handletextpad=0.35,
        handlelength=1.25,
        borderaxespad=0.0,
    )

    # --------------------------------------------------------
    # c: mechanism dependence
    # --------------------------------------------------------

    ax = fig.add_subplot(gs[1, 1])

    panel_label(ax, "c")

    mech = random[
        (~random.scope.isin(["all84", "corrupted72"]))
        & np.isclose(random.alpha, 0.5)
    ].copy()

    mech["order"] = mech.scope.map(
        {m: i for i, m in enumerate(MECH_ORDER)}
    )

    mech = mech.sort_values(
        "order",
        ascending=False,
    )

    y = np.arange(len(mech))

    vals = mech[
        "localized_advantage_vs_random"
    ].to_numpy(float)

    colors = [
        BLUE if v > 0 else "#B7B7B7"
        for v in vals
    ]

    ax.barh(
        y,
        vals,
        height=0.62,
        color=colors,
    )

    ax.axvline(
        0,
        color=DARK,
        lw=0.8,
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        [MECH_LABELS[m] for m in mech.scope],
        fontsize=7.6,
    )

    ax.set_xlabel(
        "Advantage over random\n"
        r"($\Delta$ MP RMSE)"
    )

    clean_axis(ax)

    span = max(abs(vals).max(), 1e-4)

    for yy, (_, row) in enumerate(mech.iterrows()):

        p = float(
            row.empirical_random_control_p
        )

        if p < 0.05:

            v = float(
                row.localized_advantage_vs_random
            )

            ax.text(
                v + 0.035 * span,
                yy,
                rf"$p={p:.3f}$",
                ha="left",
                va="center",
                fontsize=7.3,
            )


    save(
        fig,
        "figure3_localization_and_intervention",
    )


# ============================================================
# Execute
# ============================================================

if __name__ == "__main__":

    for p in [
        EXP1,
        FORECAST,
        RISK_MAP,
        LOCALIZATION,
        MATCHED,
        RANDOM,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    figure1()
    figure2()
    figure3()

    print("\nCreated:")
    for p in sorted(OUT.iterdir()):
        print(p)
