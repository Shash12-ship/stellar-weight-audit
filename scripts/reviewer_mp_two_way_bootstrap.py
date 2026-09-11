from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(
    "results/reviewer_appendix/"
    "intervention_predictions"
)
OUT = Path("results/reviewer_appendix")
OUT.mkdir(parents=True, exist_ok=True)

EXP1 = pd.read_csv("results/exp1/results.csv")

META = (
    EXP1[
        ["run_id", "mechanism", "rank", "target", "seed"]
    ]
    .drop_duplicates("run_id")
    .set_index("run_id")
)

VARIANTS = {
    "original": "original.csv",
    "a0.25": "shrink_localized_a0.25.csv",
    "a0.5": "shrink_localized_a0.5.csv",
}


def rmse(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return float(np.sqrt(np.mean((pred - y) ** 2)))


# ============================================================
# 1. Load and verify every corrupted adapter
# ============================================================

runs = []

for run_dir in sorted(ROOT.iterdir()):

    if not run_dir.is_dir():
        continue

    run_id = run_dir.name

    if run_id not in META.index:
        continue

    mechanism = str(META.loc[run_id, "mechanism"])

    # Main inferential population = 72 corrupted adapters.
    if mechanism == "clean":
        continue

    frames = {}

    for label, filename in VARIANTS.items():

        p = run_dir / "predictions" / filename

        if not p.exists():
            raise FileNotFoundError(p)

        f = pd.read_csv(p)

        f["object_id"] = f["object_id"].astype(str)

        frames[label] = f

    # Define MP stars from original truth.
    original = frames["original"]

    mp = original[
        original["target"] < -1.0
    ].copy()

    if len(mp) != 63:
        raise RuntimeError(
            f"{run_id}: expected 63 MP stars, got {len(mp)}"
        )

    mp = mp.sort_values("object_id")

    star_ids = mp.object_id.tolist()
    truth = mp.target.to_numpy(float)

    preds = {}

    for label, f in frames.items():

        aligned = (
            f.set_index("object_id")
             .loc[star_ids]
        )

        if not np.allclose(
            aligned.target.to_numpy(float),
            truth,
        ):
            raise RuntimeError(
                f"{run_id}: truth mismatch for {label}"
            )

        preds[label] = (
            aligned.prediction.to_numpy(float)
        )

    runs.append({
        "run_id": run_id,
        "mechanism": mechanism,
        "rank": META.loc[run_id, "rank"],
        "target_family": META.loc[run_id, "target"],
        "star_ids": star_ids,
        "truth": truth,
        "preds": preds,
    })


print("corrupted adapters:", len(runs))

if len(runs) != 72:
    raise RuntimeError(
        f"Expected 72 corrupted adapters, found {len(runs)}"
    )


# ============================================================
# 2. Verify common 63-star panel
# ============================================================

reference_ids = runs[0]["star_ids"]

for r in runs[1:]:
    if r["star_ids"] != reference_ids:
        raise RuntimeError(
            f"MP star IDs differ for {r['run_id']}"
        )

print("common MP stars:", len(reference_ids))


# ============================================================
# 3. Raw adapter-level absolute MP RMSE distributions
# ============================================================

adapter_rows = []

for r in runs:

    orig = rmse(
        r["truth"],
        r["preds"]["original"],
    )

    a25 = rmse(
        r["truth"],
        r["preds"]["a0.25"],
    )

    a50 = rmse(
        r["truth"],
        r["preds"]["a0.5"],
    )

    adapter_rows.append({
        "run_id": r["run_id"],
        "mechanism": r["mechanism"],
        "rank": r["rank"],
        "target_family": r["target_family"],

        "original_mp_rmse": orig,
        "a0.25_mp_rmse": a25,
        "a0.5_mp_rmse": a50,

        "change_a0.25": a25 - orig,
        "change_a0.5": a50 - orig,
    })


adapter = pd.DataFrame(adapter_rows)

adapter.to_csv(
    OUT / "absolute_mp_rmse_per_adapter.csv",
    index=False,
)


print("\n===== RAW ADAPTER DISTRIBUTIONS =====")

for col in [
    "original_mp_rmse",
    "a0.25_mp_rmse",
    "a0.5_mp_rmse",
]:

    x = adapter[col].to_numpy(float)

    print(
        f"{col:22s}",
        f"mean={x.mean():.6f}",
        f"median={np.median(x):.6f}",
        f"q25={np.quantile(x,0.25):.6f}",
        f"q75={np.quantile(x,0.75):.6f}",
    )


# ============================================================
# 4. Convert to matrices
#
# Shape:
# adapters x stars
# ============================================================

truth = np.stack(
    [r["truth"] for r in runs],
    axis=0,
)

pred_original = np.stack(
    [r["preds"]["original"] for r in runs],
    axis=0,
)

pred_a25 = np.stack(
    [r["preds"]["a0.25"] for r in runs],
    axis=0,
)

pred_a50 = np.stack(
    [r["preds"]["a0.5"] for r in runs],
    axis=0,
)

n_adapters, n_stars = truth.shape

print(
    "\nmatrix shape:",
    truth.shape,
)


# ============================================================
# Statistic:
# mean of per-adapter MP RMSE.
#
# This matches the adapter-level quantity used in the earlier
# analysis rather than pooling all adapter-star residuals.
# ============================================================

def mean_adapter_rmse(y, pred):

    per_adapter = np.sqrt(
        np.mean(
            (pred - y) ** 2,
            axis=1,
        )
    )

    return float(per_adapter.mean())


observed = {
    "original":
        mean_adapter_rmse(
            truth,
            pred_original,
        ),

    "a0.25":
        mean_adapter_rmse(
            truth,
            pred_a25,
        ),

    "a0.5":
        mean_adapter_rmse(
            truth,
            pred_a50,
        ),
}

observed["change_a0.25"] = (
    observed["a0.25"]
    - observed["original"]
)

observed["change_a0.5"] = (
    observed["a0.5"]
    - observed["original"]
)

print("\n===== OBSERVED =====")
for k,v in observed.items():
    print(f"{k:15s} {v:.8f}")


# ============================================================
# 5. Bootstrap helper
#
# Three uncertainty schemes:
#
# adapter_only:
#   resample adapters, fixed stars
#
# star_only:
#   fixed adapters, resample the COMMON stars
#
# two_way:
#   independently resample adapters and common stars
#
# Crucially, the SAME bootstrap indices are used for original
# and intervention in each replicate.
# ============================================================

rng = np.random.default_rng(91)
B = 20000

quantities = [
    "original",
    "a0.25",
    "a0.5",
    "change_a0.25",
    "change_a0.5",
]


def one_rep(adapter_idx, star_idx):

    y = truth[
        np.ix_(adapter_idx, star_idx)
    ]

    o = pred_original[
        np.ix_(adapter_idx, star_idx)
    ]

    p25 = pred_a25[
        np.ix_(adapter_idx, star_idx)
    ]

    p50 = pred_a50[
        np.ix_(adapter_idx, star_idx)
    ]

    ro = mean_adapter_rmse(y, o)
    r25 = mean_adapter_rmse(y, p25)
    r50 = mean_adapter_rmse(y, p50)

    return {
        "original": ro,
        "a0.25": r25,
        "a0.5": r50,
        "change_a0.25": r25 - ro,
        "change_a0.5": r50 - ro,
    }


schemes = {
    "adapter_only": {
        q: np.empty(B, dtype=float)
        for q in quantities
    },

    "star_only": {
        q: np.empty(B, dtype=float)
        for q in quantities
    },

    "two_way": {
        q: np.empty(B, dtype=float)
        for q in quantities
    },
}


all_adapters = np.arange(n_adapters)
all_stars = np.arange(n_stars)


for b in range(B):

    sampled_adapters = rng.choice(
        n_adapters,
        n_adapters,
        replace=True,
    )

    sampled_stars = rng.choice(
        n_stars,
        n_stars,
        replace=True,
    )

    # ---------------------------
    # adapter-only
    # ---------------------------

    r = one_rep(
        sampled_adapters,
        all_stars,
    )

    for q in quantities:
        schemes["adapter_only"][q][b] = r[q]

    # ---------------------------
    # star-only
    # ---------------------------

    r = one_rep(
        all_adapters,
        sampled_stars,
    )

    for q in quantities:
        schemes["star_only"][q][b] = r[q]

    # ---------------------------
    # crossed/two-way
    # ---------------------------

    r = one_rep(
        sampled_adapters,
        sampled_stars,
    )

    for q in quantities:
        schemes["two_way"][q][b] = r[q]


# ============================================================
# 6. Summaries
# ============================================================

summary_rows = []

for scheme, values in schemes.items():

    for quantity, x in values.items():

        summary_rows.append({
            "scheme": scheme,
            "quantity": quantity,

            "observed":
                observed[quantity],

            "bootstrap_mean":
                float(np.mean(x)),

            "ci95_low":
                float(np.quantile(x,0.025)),

            "ci95_high":
                float(np.quantile(x,0.975)),

            # For changes, negative means intervention improves.
            "fraction_lt_zero":
                float(np.mean(x < 0))
                if quantity.startswith("change")
                else np.nan,
        })


summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUT / "mp_rmse_crossed_bootstrap.csv",
    index=False,
)


print("\n===== BOOTSTRAP SUMMARY =====")

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}",
    )
)


print("\n===== TWO-WAY PRIMARY RESULTS =====")

print(
    summary[
        summary.scheme == "two_way"
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}",
    )
)


print("\nWROTE:")
print(
    OUT / "absolute_mp_rmse_per_adapter.csv"
)
print(
    OUT / "mp_rmse_crossed_bootstrap.csv"
)
