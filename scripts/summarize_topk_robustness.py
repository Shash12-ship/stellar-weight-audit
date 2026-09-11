from pathlib import Path
import re

import numpy as np
import pandas as pd


OUT = Path("results/reviewer_appendix")
OUT.mkdir(parents=True, exist_ok=True)

EXP1 = pd.read_csv("results/exp1/results.csv")

corrupted_ids = set(
    EXP1.loc[
        EXP1.mechanism.astype(str) != "clean",
        "run_id"
    ].astype(str)
)

RNG = np.random.default_rng(91)

B_BOOT = 20000
B_MC = 100000


# ============================================================
# Load k=1 and k=5 from new runs
# ============================================================

def load_new(k):

    files = sorted(
        Path(
            f"results/reviewer_appendix/topk/k{k}"
        ).glob("*/interventions.csv")
    )

    print(f"k={k}: {len(files)} files")

    if len(files) != 72:
        raise RuntimeError(
            f"k={k}: expected 72 files, got {len(files)}"
        )

    frames = []

    for p in files:
        x = pd.read_csv(p)
        x = x.copy()
        x["k"] = k
        frames.append(x)

    return pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )


frames = [
    load_new(1),
    load_new(5),
]


# ============================================================
# k=3 from frozen final experiment
# ============================================================

k3 = pd.read_csv(
    "results/exp3/final_all_interventions.csv"
)

k3 = k3[
    k3.run_id.astype(str).isin(corrupted_ids)
].copy()

k3["k"] = 3

frames.append(k3)

df = pd.concat(
    frames,
    ignore_index=True,
    sort=False,
)


# ============================================================
# Verify all three k values cover the same 72 corrupted runs
# ============================================================

for k in [1,3,5]:

    ids = set(
        df.loc[
            df.k == k,
            "run_id"
        ].astype(str)
    )

    missing = corrupted_ids - ids
    extra = ids - corrupted_ids

    print(
        f"k={k}: runs={len(ids)} "
        f"missing={len(missing)} extra={len(extra)}"
    )

    if missing or extra:
        raise RuntimeError(
            f"k={k} run-set mismatch"
        )


# ============================================================
# Main analysis
# ============================================================

rows = []
control_count_rows = []


for k in [1,3,5]:

    dk = df[df.k == k].copy()

    for alpha in [0.25,0.5]:

        a = f"{alpha:g}"

        # ----------------------------------------------------
        # Localized intervention
        # ----------------------------------------------------

        loc = dk[
            dk.variant
            ==
            f"shrink_localized_a{a}"
        ][[
            "run_id",
            "vs_original_delta_mp_rmse",
            "removed_delta_norm",
        ]].copy()

        loc = loc.rename(columns={
            "vs_original_delta_mp_rmse":
                "localized_effect",
            "removed_delta_norm":
                "localized_norm",
        })

        if len(loc) != 72:
            raise RuntimeError(
                f"k={k} alpha={alpha}: "
                f"localized n={len(loc)}"
            )

        if loc.run_id.nunique() != 72:
            raise RuntimeError(
                f"k={k} alpha={alpha}: "
                "localized run IDs not unique"
            )


        # ----------------------------------------------------
        # Random exact-norm controls
        # ----------------------------------------------------

        pattern = re.compile(
            rf"^shrink_random_exact_r\d+_a"
            rf"{re.escape(a)}$"
        )

        rnd = dk[
            dk.variant.astype(str).map(
                lambda x: bool(pattern.match(x))
            )
        ][[
            "run_id",
            "variant",
            "vs_original_delta_mp_rmse",
            "removed_delta_norm",
        ]].copy()


        # Number of available feasible controls can vary by
        # adapter. This is expected for sparse k=1 controls.
        counts = (
            rnd.groupby("run_id")
            .variant.nunique()
        )

        if len(counts) != 72:
            missing = (
                set(loc.run_id.astype(str))
                - set(counts.index.astype(str))
            )
            raise RuntimeError(
                f"k={k} alpha={alpha}: "
                f"{len(missing)} adapters have zero "
                f"random controls: {sorted(missing)}"
            )

        if int(counts.min()) < 1:
            raise RuntimeError(
                f"k={k} alpha={alpha}: "
                "adapter with zero feasible random controls"
            )

        for run_id, count in counts.items():
            control_count_rows.append({
                "k": k,
                "alpha": alpha,
                "run_id": run_id,
                "n_random_controls": int(count),
            })


        # ----------------------------------------------------
        # Exact-norm verification
        # ----------------------------------------------------

        norm_check = rnd.merge(
            loc[[
                "run_id",
                "localized_norm",
            ]],
            on="run_id",
            validate="many_to_one",
        )

        norm_check["abs_norm_error"] = np.abs(
            norm_check.removed_delta_norm.to_numpy(float)
            -
            norm_check.localized_norm.to_numpy(float)
        )

        max_norm_error = float(
            norm_check.abs_norm_error.max()
        )

        if max_norm_error > 1e-5:
            bad = norm_check.nlargest(
                10,
                "abs_norm_error",
            )

            raise RuntimeError(
                f"k={k} alpha={alpha}: "
                f"exact-norm error too large: "
                f"{max_norm_error}\n"
                f"{bad.to_string(index=False)}"
            )


        # ----------------------------------------------------
        # Per-adapter mean random effect
        #
        # IMPORTANT:
        # Each adapter contributes ONCE regardless of how many
        # feasible controls it has.
        # ----------------------------------------------------

        random_summary = (
            rnd.groupby("run_id")
            .agg(
                random_mean_effect=(
                    "vs_original_delta_mp_rmse",
                    "mean",
                ),
                n_random_controls=(
                    "variant",
                    "nunique",
                ),
            )
            .reset_index()
        )


        paired = loc.merge(
            random_summary,
            on="run_id",
            validate="one_to_one",
        )


        # Positive advantage = localized is better,
        # since lower delta MP RMSE is better.
        paired["advantage"] = (
            paired.random_mean_effect
            - paired.localized_effect
        )


        # ----------------------------------------------------
        # Adapter bootstrap CI
        # ----------------------------------------------------

        adv = paired.advantage.to_numpy(float)

        n = len(adv)

        boot = np.empty(
            B_BOOT,
            dtype=float,
        )

        for b in range(B_BOOT):

            idx = RNG.integers(
                0,
                n,
                n,
            )

            boot[b] = adv[idx].mean()

        ci_low, ci_high = np.quantile(
            boot,
            [0.025,0.975],
        )


        # ----------------------------------------------------
        # Conditional joint Monte Carlo randomization null
        #
        # Each adapter may have a DIFFERENT number of feasible
        # exact-norm controls.
        #
        # For each null draw:
        #   - sample one control uniformly from that adapter's
        #     own feasible control set;
        #   - average over adapters.
        #
        # This ensures every adapter receives equal weight.
        # ----------------------------------------------------

        run_ids = paired.run_id.astype(str).tolist()

        control_arrays = []

        for run_id in run_ids:

            values = (
                rnd[
                    rnd.run_id.astype(str)
                    == run_id
                ]
                .vs_original_delta_mp_rmse
                .to_numpy(float)
            )

            if len(values) == 0:
                raise RuntimeError(
                    f"No controls for {run_id}"
                )

            control_arrays.append(values)


        localized_mean = float(
            paired.localized_effect.mean()
        )

        null = np.empty(
            B_MC,
            dtype=float,
        )

        for b in range(B_MC):

            selected = [
                values[
                    RNG.integers(
                        0,
                        len(values),
                    )
                ]
                for values in control_arrays
            ]

            null[b] = np.mean(selected)


        # Lower delta MP RMSE is better.
        # One-sided test:
        # random-null mean <= observed localized mean.
        mc_p = (
            1
            + np.sum(
                null <= localized_mean
            )
        ) / (
            B_MC + 1
        )


        # ----------------------------------------------------
        # Summary row
        # ----------------------------------------------------

        rows.append({
            "k": k,
            "alpha": alpha,
            "n_adapters": len(paired),

            "min_random_controls":
                int(counts.min()),

            "median_random_controls":
                float(counts.median()),

            "max_random_controls":
                int(counts.max()),

            "mean_random_controls":
                float(counts.mean()),

            "mean_localized_delta_mp_rmse":
                float(
                    paired.localized_effect.mean()
                ),

            "median_localized_delta_mp_rmse":
                float(
                    paired.localized_effect.median()
                ),

            "mean_random_delta_mp_rmse":
                float(
                    paired.random_mean_effect.mean()
                ),

            "mean_advantage":
                float(
                    paired.advantage.mean()
                ),

            "median_advantage":
                float(
                    paired.advantage.median()
                ),

            "ci95_low":
                float(ci_low),

            "ci95_high":
                float(ci_high),

            "fraction_localized_better":
                float(
                    np.mean(
                        paired.advantage > 0
                    )
                ),

            "joint_mc_p":
                float(mc_p),

            "mean_removed_norm":
                float(
                    paired.localized_norm.mean()
                ),

            "max_exact_norm_error":
                max_norm_error,
        })


# ============================================================
# Write outputs
# ============================================================

out = pd.DataFrame(rows)

out.to_csv(
    OUT / "topk_robustness.csv",
    index=False,
)

control_counts = pd.DataFrame(
    control_count_rows
)

control_counts.to_csv(
    OUT / "topk_random_control_counts.csv",
    index=False,
)


# ============================================================
# Console summaries
# ============================================================

print("\n===== RANDOM CONTROL AVAILABILITY =====")

print(
    out[[
        "k",
        "alpha",
        "min_random_controls",
        "median_random_controls",
        "max_random_controls",
        "mean_random_controls",
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}",
    )
)


print("\n===== TOP-K ROBUSTNESS =====")

print(
    out.to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}",
    )
)


print("\n===== COMPACT PAPER TABLE =====")

print(
    out[[
        "k",
        "alpha",
        "mean_localized_delta_mp_rmse",
        "mean_random_delta_mp_rmse",
        "mean_advantage",
        "ci95_low",
        "ci95_high",
        "fraction_localized_better",
        "joint_mc_p",
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


print("\n===== CHANGE WITH INTERVENTION STRENGTH =====")

for k, g in out.groupby("k"):

    g = g.set_index("alpha")

    print(
        f"k={k}:",
        "localized",
        f"{g.loc[0.25,'mean_localized_delta_mp_rmse']:.6f}",
        "->",
        f"{g.loc[0.50,'mean_localized_delta_mp_rmse']:.6f}",
        "| advantage",
        f"{g.loc[0.25,'mean_advantage']:.6f}",
        "->",
        f"{g.loc[0.50,'mean_advantage']:.6f}",
    )


print("\nWROTE:")
print(
    OUT / "topk_robustness.csv"
)
print(
    OUT / "topk_random_control_counts.csv"
)
