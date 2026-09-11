from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SEED = 91
BOOT = 20000
NULL_DRAWS = 100000

INPUT = "results/exp3/final_all_interventions.csv"
OUT = Path("results/exp3/final_analysis")
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)

df = pd.read_csv(INPUT)

PRIMARY = "vs_original_delta_mp_rmse"


def comp(name: str) -> str:
    if ".attention." in name:
        return name.rsplit(".", 1)[-1]
    if ".mlp." in name:
        return "mlp." + name.rsplit(".", 1)[-1]
    return name.rsplit(".", 1)[-1]


def parse_modules(value):
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return []
    return []


def bootstrap_mean_ci(values, draws=BOOT):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return np.nan, np.nan

    boot = np.empty(draws)

    for i in range(draws):
        sample = rng.choice(
            values,
            size=len(values),
            replace=True,
        )
        boot[i] = sample.mean()

    return tuple(
        np.quantile(
            boot,
            [0.025, 0.975],
        )
    )


def safe_wilcoxon(values):
    values = np.asarray(values, dtype=float)

    try:
        return float(
            wilcoxon(
                values,
                alternative="greater",
            ).pvalue
        )
    except Exception:
        return np.nan


print("=" * 80)
print("FINAL EXPERIMENT 3 ANALYSIS")
print("=" * 80)

# ------------------------------------------------------------------
# 1. BASIC INTEGRITY
# ------------------------------------------------------------------

print("\n===== BASIC INTEGRITY =====")

print("rows:", len(df))
print("runs:", df.run_id.nunique())
print("mechanisms:", df.mechanism.nunique())

counts = df.groupby("run_id").size()

print(
    "rows/run:",
    sorted(counts.unique()),
)

if len(df) != 3948:
    raise AssertionError(
        f"Expected 3948 rows, found {len(df)}"
    )

if df.run_id.nunique() != 84:
    raise AssertionError(
        f"Expected 84 adapters, found {df.run_id.nunique()}"
    )

if not (counts == 47).all():
    print(
        counts[counts != 47]
        .to_string()
    )
    raise AssertionError(
        "Not every adapter has 47 rows."
    )

print("PASS: 84 adapters x 47 rows")


# ------------------------------------------------------------------
# 2. VARIANT COUNTS
# ------------------------------------------------------------------

variant_counts = (
    df.variant
    .value_counts()
    .sort_index()
)

variant_counts.to_csv(
    OUT / "variant_counts.csv",
    header=["count"],
)

print("\n===== VARIANT FAMILY COUNTS =====")

families = pd.Series(
    np.select(
        [
            df.variant.eq("original"),
            df.variant.str.startswith(
                "shrink_localized_"
            ),
            df.variant.str.startswith(
                "shrink_component_matched_"
            ),
            df.variant.str.startswith(
                "shrink_random_exact_"
            ),
            df.variant.str.startswith(
                "risk_projection_"
            ),
        ],
        [
            "original",
            "localized",
            "component_matched",
            "random",
            "risk_projection",
        ],
        default="other",
    )
).value_counts()

print(families.to_string())


# ------------------------------------------------------------------
# 3. COMPONENT + EXACT-NORM INTEGRITY
# ------------------------------------------------------------------

print("\n===== CAUSAL CONTROL INTEGRITY =====")

integrity_rows = []

for run_id, g in df.groupby("run_id"):

    mechanism = str(
        g.mechanism.iloc[0]
    )

    for alpha in [0.25, 0.5]:

        suffix = f"{alpha:g}"

        local = g[
            g.variant
            == f"shrink_localized_a{suffix}"
        ]

        matched = g[
            g.variant
            == f"shrink_component_matched_a{suffix}"
        ]

        random = g[
            g.variant.str.match(
                rf"^shrink_random_exact_r\d+_a{re.escape(suffix)}$"
            )
        ]

        if len(local) != 1:
            raise AssertionError(
                f"{run_id} alpha={alpha}: "
                f"localized rows={len(local)}"
            )

        if len(matched) != 1:
            raise AssertionError(
                f"{run_id} alpha={alpha}: "
                f"matched rows={len(matched)}"
            )

        if len(random) != 20:
            raise AssertionError(
                f"{run_id} alpha={alpha}: "
                f"random rows={len(random)}"
            )

        local = local.iloc[0]
        matched = matched.iloc[0]

        target_modules = parse_modules(
            local.modules
        )
        matched_modules = parse_modules(
            matched.modules
        )

        component_match = (
            sorted(map(comp, target_modules))
            ==
            sorted(map(comp, matched_modules))
        )

        ln = float(local.removed_delta_norm)
        mn = float(matched.removed_delta_norm)

        matched_rel_error = (
            abs(ln - mn)
            / max(abs(ln), 1e-12)
        )

        for _, rr in random.iterrows():

            rn = float(rr.removed_delta_norm)

            integrity_rows.append({
                "run_id": run_id,
                "mechanism": mechanism,
                "alpha": alpha,
                "component_match":
                    component_match,
                "localized_norm": ln,
                "matched_norm": mn,
                "matched_rel_error":
                    matched_rel_error,
                "random_variant":
                    rr.variant,
                "random_norm": rn,
                "random_rel_error":
                    abs(ln-rn)
                    / max(abs(ln), 1e-12),
            })


integrity = pd.DataFrame(
    integrity_rows
)

integrity.to_csv(
    OUT / "control_integrity.csv",
    index=False,
)

print(
    "component matching fraction:",
    integrity.component_match.mean(),
)

print(
    "max matched relative norm error:",
    integrity.matched_rel_error.max(),
)

print(
    "max random relative norm error:",
    integrity.random_rel_error.max(),
)

if not integrity.component_match.all():
    raise AssertionError(
        "Component matching failed."
    )

if integrity.matched_rel_error.max() > 1e-5:
    raise AssertionError(
        "Matched norm error too large."
    )

if integrity.random_rel_error.max() > 1e-5:
    raise AssertionError(
        "Random norm error too large."
    )

print("PASS: structural + norm matching")


# ------------------------------------------------------------------
# 4. COMPONENT-MATCHED CAUSAL EFFECT
#
# advantage = control - localized
# Positive means localized intervention is better
# because lower delta-RMSE is desirable.
# ------------------------------------------------------------------

def scope_masks(frame):
    yield "all84", np.ones(
        len(frame),
        dtype=bool,
    )

    yield "corrupted72", (
        frame.mechanism.astype(str)
        != "clean"
    ).to_numpy()

    for mechanism in sorted(
        frame.mechanism.unique()
    ):
        yield (
            str(mechanism),
            (
                frame.mechanism.astype(str)
                == str(mechanism)
            ).to_numpy(),
        )


matched_rows = []

for alpha in [0.25, 0.5]:

    suffix = f"{alpha:g}"

    local = df[
        df.variant
        == f"shrink_localized_a{suffix}"
    ][
        [
            "run_id",
            "mechanism",
            PRIMARY,
            "vs_original_delta_mp_mae",
            "vs_original_delta_all_rmse",
            "removed_delta_norm",
        ]
    ].rename(
        columns={
            PRIMARY:
                "localized_mp_rmse",
            "vs_original_delta_mp_mae":
                "localized_mp_mae",
            "vs_original_delta_all_rmse":
                "localized_all_rmse",
            "removed_delta_norm":
                "localized_norm",
        }
    )

    control = df[
        df.variant
        == f"shrink_component_matched_a{suffix}"
    ][
        [
            "run_id",
            PRIMARY,
            "vs_original_delta_mp_mae",
            "vs_original_delta_all_rmse",
            "removed_delta_norm",
        ]
    ].rename(
        columns={
            PRIMARY:
                "control_mp_rmse",
            "vs_original_delta_mp_mae":
                "control_mp_mae",
            "vs_original_delta_all_rmse":
                "control_all_rmse",
            "removed_delta_norm":
                "control_norm",
        }
    )

    x = local.merge(
        control,
        on="run_id",
        how="inner",
    )

    x["advantage"] = (
        x.control_mp_rmse
        - x.localized_mp_rmse
    )

    x["alpha"] = alpha

    for scope, mask in scope_masks(x):

        q = x.loc[mask].copy()

        advantage = (
            q.advantage.to_numpy(float)
        )

        lo, hi = bootstrap_mean_ci(
            advantage
        )

        matched_rows.append({
            "scope": scope,
            "alpha": alpha,
            "n": len(q),

            "mean_localized_mp_rmse":
                q.localized_mp_rmse.mean(),

            "mean_control_mp_rmse":
                q.control_mp_rmse.mean(),

            "mean_advantage":
                advantage.mean(),

            "median_advantage":
                np.median(advantage),

            "ci95_low":
                lo,

            "ci95_high":
                hi,

            "fraction_localized_better":
                np.mean(advantage > 0),

            "wilcoxon_one_sided_p":
                safe_wilcoxon(
                    advantage
                ),

            "mean_localized_all_rmse":
                q.localized_all_rmse.mean(),

            "mean_control_all_rmse":
                q.control_all_rmse.mean(),

            "mean_localized_norm":
                q.localized_norm.mean(),
        })


matched_summary = pd.DataFrame(
    matched_rows
)

matched_summary.to_csv(
    OUT / "component_matched_summary.csv",
    index=False,
)

print(
    "\n===== COMPONENT-MATCHED PRIMARY RESULTS ====="
)

primary_scopes = matched_summary[
    matched_summary.scope.isin(
        ["all84", "corrupted72"]
    )
]

print(
    primary_scopes.to_string(
        index=False
    )
)

print(
    "\n===== COMPONENT-MATCHED BY MECHANISM ====="
)

print(
    matched_summary[
        ~matched_summary.scope.isin(
            ["all84", "corrupted72"]
        )
    ].to_string(index=False)
)


# ------------------------------------------------------------------
# 5. RANDOM CONTROL NULL - PER ADAPTER
#
# Lower delta MP-RMSE = better.
#
# empirical_p = (1 + number(random <= localized)) / (R + 1)
#
# Small => localized is unusually good relative to random controls.
# ------------------------------------------------------------------

random_adapter_rows = []

for alpha in [0.25, 0.5]:

    suffix = f"{alpha:g}"

    local = df[
        df.variant
        == f"shrink_localized_a{suffix}"
    ]

    random = df[
        df.variant.str.match(
            rf"^shrink_random_exact_r\d+_a{re.escape(suffix)}$"
        )
    ]

    for _, row in local.iterrows():

        run_id = row.run_id
        localized_effect = float(
            row[PRIMARY]
        )

        null = random[
            random.run_id == run_id
        ][PRIMARY].to_numpy(float)

        if len(null) != 20:
            raise AssertionError(
                f"{run_id} alpha={alpha}: "
                f"random n={len(null)}"
            )

        random_adapter_rows.append({
            "run_id": run_id,
            "mechanism":
                row.mechanism,
            "alpha": alpha,

            "localized_effect":
                localized_effect,

            "random_mean":
                null.mean(),

            "random_median":
                np.median(null),

            "random_sd":
                null.std(ddof=1),

            "random_best":
                null.min(),

            "random_worst":
                null.max(),

            "localized_minus_random_mean":
                localized_effect
                - null.mean(),

            "fraction_random_worse":
                np.mean(
                    null
                    > localized_effect
                ),

            "empirical_p_localized_better":
                (
                    1
                    + np.sum(
                        null
                        <= localized_effect
                    )
                )
                / (len(null) + 1),
        })


random_adapter = pd.DataFrame(
    random_adapter_rows
)

random_adapter.to_csv(
    OUT / "random_null_per_adapter.csv",
    index=False,
)


# ------------------------------------------------------------------
# 6. POOLED RANDOMIZED-CONTROL NULL
#
# Repeatedly select one of the 20 exact-norm random controls
# for each adapter and recompute mean outcome.
# ------------------------------------------------------------------

random_summary_rows = []

for alpha in [0.25, 0.5]:

    suffix = f"{alpha:g}"

    local = df[
        df.variant
        == f"shrink_localized_a{suffix}"
    ][
        [
            "run_id",
            "mechanism",
            PRIMARY,
        ]
    ].copy()

    random = df[
        df.variant.str.match(
            rf"^shrink_random_exact_r\d+_a{re.escape(suffix)}$"
        )
    ][
        [
            "run_id",
            PRIMARY,
        ]
    ].copy()

    for scope, mask in scope_masks(local):

        q = local.loc[mask].copy()

        run_ids = q.run_id.tolist()

        observed = float(
            q[PRIMARY].mean()
        )

        null_matrix = []

        for run_id in run_ids:

            values = random[
                random.run_id == run_id
            ][PRIMARY].to_numpy(float)

            if len(values) != 20:
                raise AssertionError(
                    f"{run_id}: random n={len(values)}"
                )

            null_matrix.append(values)

        null_matrix = np.asarray(
            null_matrix,
            dtype=float,
        )

        null_means = np.empty(
            NULL_DRAWS
        )

        for i in range(NULL_DRAWS):

            choice = rng.integers(
                0,
                20,
                size=len(run_ids),
            )

            sampled = null_matrix[
                np.arange(len(run_ids)),
                choice,
            ]

            null_means[i] = (
                sampled.mean()
            )

        #
        # Lower RMSE delta is better.
        # Tail probability that random controls
        # are at least as good as observed localized.
        #
        empirical_p = (
            1
            + np.sum(
                null_means
                <= observed
            )
        ) / (
            NULL_DRAWS + 1
        )

        random_summary_rows.append({
            "scope": scope,
            "alpha": alpha,
            "n": len(q),

            "observed_localized_mean":
                observed,

            "random_null_mean":
                null_means.mean(),

            "random_null_sd":
                null_means.std(
                    ddof=1
                ),

            "random_null_ci95_low":
                np.quantile(
                    null_means,
                    0.025,
                ),

            "random_null_ci95_high":
                np.quantile(
                    null_means,
                    0.975,
                ),

            "localized_advantage_vs_random":
                null_means.mean()
                - observed,

            "empirical_random_control_p":
                empirical_p,
        })


random_summary = pd.DataFrame(
    random_summary_rows
)

random_summary.to_csv(
    OUT / "random_null_summary.csv",
    index=False,
)

print(
    "\n===== RANDOM-CONTROL PRIMARY RESULTS ====="
)

print(
    random_summary[
        random_summary.scope.isin(
            ["all84", "corrupted72"]
        )
    ].to_string(index=False)
)

print(
    "\n===== RANDOM CONTROL BY MECHANISM ====="
)

print(
    random_summary[
        ~random_summary.scope.isin(
            ["all84", "corrupted72"]
        )
    ].to_string(index=False)
)


# ------------------------------------------------------------------
# 7. DOSE RESPONSE
# ------------------------------------------------------------------

dose = (
    df[
        df.variant.isin(
            [
                "shrink_localized_a0.25",
                "shrink_localized_a0.5",
            ]
        )
    ][
        [
            "run_id",
            "mechanism",
            "variant",
            PRIMARY,
        ]
    ]
    .pivot(
        index=[
            "run_id",
            "mechanism",
        ],
        columns="variant",
        values=PRIMARY,
    )
    .reset_index()
)

dose[
    "stronger_is_better"
] = (
    dose["shrink_localized_a0.5"]
    <
    dose["shrink_localized_a0.25"]
)

dose[
    "dose_change"
] = (
    dose["shrink_localized_a0.5"]
    -
    dose["shrink_localized_a0.25"]
)

dose.to_csv(
    OUT / "dose_response.csv",
    index=False,
)

print(
    "\n===== LOCALIZED DOSE RESPONSE ====="
)

print(
    "all84 stronger intervention improves:",
    dose.stronger_is_better.mean(),
)

print(
    "corrupted72 stronger intervention improves:",
    dose[
        dose.mechanism != "clean"
    ].stronger_is_better.mean(),
)

print(
    dose.groupby("mechanism")
    .agg(
        n=("run_id", "count"),
        fraction_stronger_better=(
            "stronger_is_better",
            "mean",
        ),
        mean_dose_change=(
            "dose_change",
            "mean",
        ),
    )
    .to_string()
)


# ------------------------------------------------------------------
# 8. RISK DIRECTION: BOUNDARY / NEGATIVE EXPERIMENT
# ------------------------------------------------------------------

risk = df[
    df.variant.isin(
        [
            "risk_projection_0.5",
            "risk_projection_1",
        ]
    )
].copy()

risk_summary = (
    risk.groupby(
        [
            "mechanism",
            "variant",
        ],
        as_index=False,
    )
    .agg(
        n=("run_id", "nunique"),
        mean_removed_norm=(
            "removed_delta_norm",
            "mean",
        ),
        mean_d_mp_rmse=(
            PRIMARY,
            "mean",
        ),
        median_d_mp_rmse=(
            PRIMARY,
            "median",
        ),
        fraction_improved=(
            PRIMARY,
            lambda x:
                np.mean(
                    np.asarray(x)
                    < 0
                ),
        ),
    )
)

risk_summary.to_csv(
    OUT / "risk_projection_summary.csv",
    index=False,
)

print(
    "\n===== RISK-DIRECTION BOUNDARY RESULT ====="
)
print(
    risk_summary.to_string(
        index=False
    )
)


print(
    "\n===== FILES WRITTEN ====="
)

for p in sorted(OUT.glob("*.csv")):
    print(p)

print("\nDONE.")
