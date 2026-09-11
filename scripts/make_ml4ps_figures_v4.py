from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm


OUT = Path("figures/ml4ps_v4")
OUT.mkdir(parents=True, exist_ok=True)

EXP1 = Path("results/exp1/results.csv")
HELD = Path("results/exp2/forecast/held_out_predictions.csv")
RISK = Path("results/exp2/forecast/risk_map.csv")
LOC = Path("results/exp3/localization/component_crossfit_by_target_run.csv")
FINAL = Path("results/exp3/final_all_interventions.csv")

MECHS = [
    "clean",
    "continuum_tilt",
    "metal_poor_label_offset",
    "population_imbalance",
    "resolution_shift",
    "snr_selection",
    "wavelength_mask",
]
CORRUPT = [m for m in MECHS if m != "clean"]

LABEL = {
    "clean": "Clean",
    "continuum_tilt": "Continuum tilt",
    "metal_poor_label_offset": "MP label offset",
    "population_imbalance": "Population imbalance",
    "resolution_shift": "Resolution shift",
    "snr_selection": "S/N selection",
    "wavelength_mask": "Wavelength mask",
}

TARGETS = [
    "delta_all_rmse",
    "delta_mp_rmse",
    "delta_mp_mae",
    "delta_all_mdf_wasserstein",
    "delta_mp_bias",
]
TARGET_LABEL = {
    "delta_all_rmse": "All RMSE",
    "delta_mp_rmse": "MP RMSE",
    "delta_mp_mae": "MP MAE",
    "delta_all_mdf_wasserstein": r"MDF $W_1$",
    "delta_mp_bias": "MP bias",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


def panel(ax, s, x=-0.11, y=1.04):
    ax.text(
        x, y, s,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)


def bootstrap_ci(x, draws=10000, seed=91):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    vals = np.empty(draws)
    for i in range(draws):
        vals[i] = rng.choice(x, size=len(x), replace=True).mean()
    return np.quantile(vals, [0.025, 0.975])


# ============================================================
# Figure 1: corruption minus matched-clean adapter
# ============================================================

def figure1():
    df = pd.read_csv(EXP1)

    key = ["rank", "target", "seed"]

    clean_df = (
        df[df.mechanism == "clean"][key + TARGETS]
        .rename(columns={t: f"{t}__clean" for t in TARGETS})
    )

    q = df[df.mechanism != "clean"].merge(
        clean_df,
        on=key,
        how="left",
        validate="many_to_one",
    )

    if q[[f"{t}__clean" for t in TARGETS]].isna().any().any():
        raise RuntimeError("At least one corrupted adapter has no matched clean adapter.")

    for t in TARGETS:
        q[f"paired__{t}"] = q[t] - q[f"{t}__clean"]

    rows = []
    for mech in CORRUPT:
        g = q[q.mechanism == mech]
        row = {"mechanism": mech, "n": len(g)}
        for t in TARGETS:
            vals = g[f"paired__{t}"].to_numpy(float)
            row[f"mean__{t}"] = vals.mean()
            row[f"sem__{t}"] = vals.std(ddof=1) / np.sqrt(len(vals))
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "figure1_paired_failure_summary.csv", index=False)

    M = summary[[f"mean__{t}" for t in TARGETS]].to_numpy(float)
    S = summary[[f"sem__{t}" for t in TARGETS]].to_numpy(float)

    vmax = np.nanmax(np.abs(M))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(7.1, 2.9))
    fig.subplots_adjust(left=0.20, right=0.985, bottom=0.30, top=0.91)

    # panel(ax, "a", x=-0.13)

    im = ax.imshow(M, cmap="RdBu_r", norm=norm, aspect="auto")

    ax.set_yticks(np.arange(len(CORRUPT)))
    ax.set_yticklabels([LABEL[m] for m in CORRUPT])
    ax.set_xticks(np.arange(len(TARGETS)))
    ax.set_xticklabels([TARGET_LABEL[t] for t in TARGETS])
    ax.tick_params(length=0)

    for y in np.arange(0.5, len(CORRUPT), 1):
        ax.axhline(y, color="white", lw=1.0)
    for x in np.arange(0.5, len(TARGETS), 1):
        ax.axvline(x, color="white", lw=1.0)

    # Mean ± SEM directly in each cell.
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            val = M[i, j]
            sem = S[i, j]
            txt_color = "white" if abs(val) > 0.55 * vmax else "black"
            ax.text(
                j, i,
                f"{val:+.3f}\n±{sem:.3f}",
                ha="center",
                va="center",
                fontsize=6.8,
                color=txt_color,
            )

    ax.text(
        0.0, 1.025,
        "Corruption − matched clean adapter; mean ± SEM, n=12",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.5,
    )

    box = ax.get_position()
    cax = fig.add_axes([box.x0 + 0.12 * box.width, 0.115, 0.76 * box.width, 0.035])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Paired change in scientific metric", fontsize=8.0, labelpad=2)
    cb.ax.tick_params(labelsize=7.3, length=2)

    save(fig, "figure1_scientific_failure_atlas")


# ============================================================
# Figure 2: dominant geometry vs transfer boundary
# ============================================================

def r2_score_np(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    den = np.sum((y - y.mean()) ** 2)
    return np.nan if den <= 0 else 1.0 - np.sum((y - p) ** 2) / den


def fold_r2_table(exp1, held):
    rows = []

    for model in sorted(held.model.unique()):
        for mech in MECHS:
            g = held[(held.model == model) & (held.held_out_mechanism == mech)]
            for t in TARGETS:
                y = g[f"true__{t}"].to_numpy(float)
                p = g[f"pred__{t}"].to_numpy(float)
                rows.append({
                    "model": model,
                    "held_out_mechanism": mech,
                    "target": t,
                    "r2": r2_score_np(y, p),
                })

    # No-weight baseline: training-fold mean.
    for mech in MECHS:
        train = exp1[exp1.mechanism != mech]
        test = exp1[exp1.mechanism == mech]
        for t in TARGETS:
            pred = np.full(len(test), train[t].mean(), dtype=float)
            rows.append({
                "model": "training_fold_mean",
                "held_out_mechanism": mech,
                "target": t,
                "r2": r2_score_np(test[t].to_numpy(float), pred),
            })

    return pd.DataFrame(rows)


def figure2():
    exp1 = pd.read_csv(EXP1)
    risk = pd.read_csv(RISK)
    held = pd.read_csv(HELD)

    risk = risk.merge(
        exp1[["run_id", "rank", "target", "seed"]],
        on="run_id",
        how="left",
        validate="one_to_one",
    )

    fold = fold_r2_table(exp1, held)
    fold.to_csv(OUT / "figure2_fold_r2.csv", index=False)

    fig = plt.figure(figsize=(7.1, 3.25))
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.0, 1.28],
        left=0.09,
        right=0.985,
        bottom=0.24,
        top=0.89,
        wspace=0.42,
    )

    # ----- panel a
    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "a")

    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    mech_color = {m: cycle[i % len(cycle)] for i, m in enumerate(MECHS)}
    marker = {"attention": "o", "mlp": "s"}
    size = {4: 24, 8: 55}

    for _, row in risk.iterrows():
        ax.scatter(
            row.kpca_1,
            row.kpca_2,
            s=size[int(row["rank"])],
            marker=marker[str(row["target"])],
            facecolor=mech_color[str(row["mechanism"])],
            edgecolor="white",
            linewidth=0.45,
            alpha=0.80,
        )

    ax.set_xlabel("Kernel-PC 1")
    ax.set_ylabel("Kernel-PC 2")
    clean(ax)

    # Mechanism legend under panel.
    mh = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="",
            markersize=5,
            markerfacecolor=mech_color[m],
            markeredgecolor="none",
            label=LABEL[m],
        )
        for m in MECHS
    ]
    leg1 = ax.legend(
        handles=mh,
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.20),
        fontsize=6.7,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    ax.add_artist(leg1)

    # Design legend inside relatively empty middle of the embedding.
    design_handles = [
        Line2D([0], [0], marker="o", linestyle="", color="0.35", markersize=5, label="Attention"),
        Line2D([0], [0], marker="s", linestyle="", color="0.35", markersize=5, label="MLP"),
        Line2D([0], [0], marker="o", linestyle="", color="0.35", markersize=4, label="r=4"),
        Line2D([0], [0], marker="o", linestyle="", color="0.35", markersize=7, label="r=8"),
    ]
    ax.legend(
        handles=design_handles,
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.56, 0.55),
        fontsize=6.5,
        labelspacing=0.25,
    )

    # ----- panel b
    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "b")

    methods = [
        "structural_kernel",
        "weight_statistics",
        "training_metadata",
        "training_fold_mean",
    ]
    method_label = {
        "structural_kernel": "Structural kernel",
        "weight_statistics": "Weight statistics",
        "training_metadata": "Training metadata",
        "training_fold_mean": "Training-fold mean",
    }
    method_marker = {
        "structural_kernel": "o",
        "weight_statistics": "s",
        "training_metadata": "^",
        "training_fold_mean": "x",
    }
    method_color = {m: cycle[i % len(cycle)] for i, m in enumerate(methods)}

    ypos = np.arange(len(TARGETS))
    offsets = np.linspace(-0.24, 0.24, len(methods))

    for off, method in zip(offsets, methods):
        for i, t in enumerate(TARGETS):
            vals = fold[(fold.model == method) & (fold.target == t)]["r2"].to_numpy(float)

            # Seven held-out-mechanism values.
            ax.scatter(
                vals,
                np.full_like(vals, ypos[i] + off, dtype=float),
                s=13,
                marker=method_marker[method],
                color=method_color[method],
                alpha=0.32,
                linewidth=0.6,
                zorder=2,
            )

            # Mean across seven held-out mechanisms.
            ax.scatter(
                [np.nanmean(vals)],
                [ypos[i] + off],
                s=34,
                marker=method_marker[method],
                color=method_color[method],
                edgecolor="black" if method != "training_fold_mean" else method_color[method],
                linewidth=0.45,
                zorder=4,
            )

    ax.axvline(0.0, color="black", lw=0.85, zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels([TARGET_LABEL[t] for t in TARGETS])
    ax.invert_yaxis()
    ax.set_xlabel(r"Held-out-mechanism $R^2$")
    clean(ax)

    handles = [
        Line2D(
            [0], [0],
            marker=method_marker[m],
            linestyle="",
            color=method_color[m],
            markersize=5,
            label=method_label[m],
        )
        for m in methods
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        ncol=2,
        loc="lower left",
        fontsize=6.5,
        columnspacing=0.8,
        handletextpad=0.35,
    )

    ax.text(
        0.99, 1.02,
        "small points: 7 held-out mechanisms; large marker: mean",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
    )

    print(
        "Figure 2 fold R2 range:",
        float(np.nanmin(fold.r2)),
        "to",
        float(np.nanmax(fold.r2)),
    )

    save(fig, "figure2_weight_space_boundary")


# ============================================================
# Figure 3: common-scale localization + adapter-level intervention
# ============================================================

def extract_final_interventions():
    df = pd.read_csv(FINAL)
    rows = []

    for alpha in [0.25, 0.5]:
        a = f"{alpha:g}"

        loc = df[df.variant == f"shrink_localized_a{a}"][
            ["run_id", "mechanism", "vs_original_delta_mp_rmse"]
        ].rename(columns={"vs_original_delta_mp_rmse": "localized_delta"})

        mat = df[df.variant == f"shrink_component_matched_a{a}"][
            ["run_id", "vs_original_delta_mp_rmse"]
        ].rename(columns={"vs_original_delta_mp_rmse": "matched_delta"})

        rnd = (
            df[df.variant.str.match(rf"^shrink_random_exact_r\d+_a{re.escape(a)}$")]
            .groupby("run_id", as_index=False)["vs_original_delta_mp_rmse"]
            .mean()
            .rename(columns={"vs_original_delta_mp_rmse": "random_delta"})
        )

        x = loc.merge(mat, on="run_id").merge(rnd, on="run_id")
        x["alpha"] = alpha
        x["localized_improvement"] = -x.localized_delta
        x["matched_improvement"] = -x.matched_delta
        x["random_improvement"] = -x.random_delta
        x["localized_advantage_vs_random"] = (
            x.localized_improvement - x.random_improvement
        )
        rows.append(x)

    return pd.concat(rows, ignore_index=True)


def figure3():
    loc = pd.read_csv(LOC)
    interventions = extract_final_interventions()
    interventions.to_csv(OUT / "figure3_adapter_level_values.csv", index=False)

    # MP-RMSE localization only; common absolute scale across mechanisms.
    q = loc[loc.target.astype(str) == "delta_mp_rmse"].copy()
    q["abs_importance"] = q.importance.abs()

    heat = (
        q.groupby(["held_out_mechanism", "block"])["abs_importance"]
        .mean()
        .unstack("block")
        .reindex(MECHS)
    )
    heat = heat.reindex(columns=sorted(heat.columns))
    heat_display = 1e3 * heat

    fig = plt.figure(figsize=(7.1, 5.05))
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.05, 0.95],
        width_ratios=[1.03, 0.97],
        left=0.12,
        right=0.98,
        bottom=0.13,
        top=0.96,
        hspace=0.50,
        wspace=0.43,
    )

    # ----- a
    ax = fig.add_subplot(gs[0, :])
    panel(ax, "a", x=-0.055)

    im = ax.imshow(
        heat_display.to_numpy(float),
        cmap="viridis",
        vmin=0.0,
        vmax=np.nanmax(heat_display.to_numpy(float)),
        aspect="auto",
    )

    ax.set_yticks(np.arange(len(MECHS)))
    ax.set_yticklabels([LABEL[m] for m in MECHS])
    ax.set_xticks(np.arange(len(heat.columns)))
    ax.set_xticklabels([f"B{int(b)}" for b in heat.columns])
    ax.set_xlabel("Transformer block")
    ax.tick_params(length=0)

    for y in np.arange(0.5, len(MECHS), 1):
        ax.axhline(y, color="white", lw=1.0)
    for x in np.arange(0.5, len(heat.columns), 1):
        ax.axvline(x, color="white", lw=1.0)

    ax.text(
        0.0, 1.025,
        r"MP-RMSE localization only; common scale across mechanisms",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
    )

    box = ax.get_position()
    cax = fig.add_axes([box.x1 + 0.009, box.y0, 0.012, box.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"Mean $|I_k| \times 10^3$", fontsize=7.8)
    cb.ax.tick_params(labelsize=7.2)

    # ----- b
    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "b")

    corrupted = interventions[interventions.mechanism != "clean"].copy()
    rng = np.random.default_rng(91)

    methods = [
        ("localized_improvement", "Localized"),
        ("matched_improvement", r"Module-family + $\|\Delta W\|_F$ match"),
        ("random_improvement", "Random exact-norm mean"),
    ]

    xpos = np.arange(2)
    width = 0.22
    offsets = [-width, 0.0, width]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for k, (col, name) in enumerate(methods):
        means, los, his = [], [], []
        for alpha in [0.25, 0.5]:
            vals = corrupted[np.isclose(corrupted.alpha, alpha)][col].to_numpy(float)
            means.append(vals.mean())
            lo, hi = bootstrap_ci(vals, seed=91 + k + int(alpha * 100))
            los.append(vals.mean() - lo)
            his.append(hi - vals.mean())

        means = np.asarray(means)
        ax.bar(
            xpos + offsets[k],
            means,
            width=width * 0.90,
            label=name,
            color=colors[k],
            alpha=0.85,
            zorder=2,
        )
        ax.errorbar(
            xpos + offsets[k],
            means,
            yerr=np.vstack([los, his]),
            fmt="none",
            ecolor="black",
            elinewidth=0.8,
            capsize=2,
            zorder=4,
        )

        # Individual adapter points.
        for i, alpha in enumerate([0.25, 0.5]):
            vals = corrupted[np.isclose(corrupted.alpha, alpha)][col].to_numpy(float)
            jitter = rng.normal(0.0, 0.018, size=len(vals))
            ax.scatter(
                np.full(len(vals), xpos[i] + offsets[k]) + jitter,
                vals,
                s=7,
                color=colors[k],
                alpha=0.16,
                linewidth=0,
                zorder=3,
            )

    ax.axhline(0, color="black", lw=0.75)
    ax.set_xticks(xpos)
    ax.set_xticklabels(["25%", "50%"])
    ax.set_xlabel("Target removal")
    ax.set_ylabel(
        r"MP-RMSE improvement" "\n"
        r"($\mathrm{RMSE}_{orig}-\mathrm{RMSE}_{int}$)"
    )
    clean(ax)
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=1,
        fontsize=6.5,
        borderaxespad=0.0,
        labelspacing=0.25,
    )
    ax.text(
        0.98, 0.03,
        "72 corrupted adapters; bars = mean ± 95% adapter bootstrap CI",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.3,
    )

    # ----- c
    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "c")

    c50 = interventions[np.isclose(interventions.alpha, 0.5)].copy()
    order = MECHS[::-1]
    y = np.arange(len(order))

    for i, mech in enumerate(order):
        vals = c50[c50.mechanism == mech]["localized_advantage_vs_random"].to_numpy(float)
        mean = vals.mean()
        lo, hi = bootstrap_ci(vals, seed=200 + i)

        jitter = rng.normal(0.0, 0.055, size=len(vals))
        ax.scatter(
            vals,
            np.full(len(vals), y[i]) + jitter,
            s=10,
            color="0.55",
            alpha=0.38,
            linewidth=0,
            zorder=2,
        )
        ax.errorbar(
            mean,
            y[i],
            xerr=[[mean - lo], [hi - mean]],
            fmt="o",
            markersize=4.5,
            color=colors[0] if mean > 0 else "0.35",
            ecolor=colors[0] if mean > 0 else "0.35",
            elinewidth=1.0,
            capsize=2,
            zorder=4,
        )

    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[m] for m in order])
    ax.set_xlabel(
        "Localized advantage over random\n"
        r"($\Delta$ MP-RMSE improvement)"
    )
    clean(ax)
    ax.text(
        0.98, 1.02,
        "50% removal; exploratory mechanism breakdown",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.7,
    )

    save(fig, "figure3_localization_and_intervention")


if __name__ == "__main__":
    for p in [EXP1, HELD, RISK, LOC, FINAL]:
        if not p.exists():
            raise FileNotFoundError(p)

    figure1()
    figure2()
    figure3()

    print("\nCreated:")
    for p in sorted(OUT.iterdir()):
        print(p)
