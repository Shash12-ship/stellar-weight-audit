from pathlib import Path
import re
import numpy as np
import pandas as pd

OUT = Path("results/reviewer_appendix")
OUT.mkdir(parents=True, exist_ok=True)

exp1 = pd.read_csv("results/exp1/results.csv")
df = pd.read_csv("results/exp3/final_all_interventions.csv")

# Attach design metadata if not already present.
meta = exp1[
    ["run_id","mechanism","rank","target","seed"]
].drop_duplicates("run_id")

drop = [c for c in ["mechanism","rank","target","seed"]
        if c in df.columns]
if drop:
    df = df.drop(columns=drop)

df = df.merge(meta, on="run_id", how="left", validate="many_to_one")

corrupted = df[df["mechanism"] != "clean"].copy()

def boot_ci(x, draws=20000, seed=91):
    x = np.asarray(pd.Series(x).dropna(), float)
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = np.empty(draws)
    for i in range(draws):
        vals[i] = rng.choice(x, len(x), replace=True).mean()
    return tuple(np.quantile(vals, [0.025,0.975]))

def variant(alpha):
    return f"shrink_localized_a{alpha:g}"

# ------------------------------------------------------------
# 1. Scientific trade-offs
# ------------------------------------------------------------

preferred = [
    "all_rmse",
    "mr_rmse",
    "mp_rmse",
    "mp_mae",
    "all_mdf_wasserstein",
    "mp_mdf_wasserstein",
]

trade_rows = []

for alpha in [0.25, 0.5]:
    g = corrupted[corrupted.variant == variant(alpha)].copy()

    row = {
        "alpha": alpha,
        "n": g.run_id.nunique(),
    }

    for metric in preferred:
        delta_col = f"vs_original_delta_{metric}"
        if delta_col in g.columns:
            x = g[delta_col].astype(float)
            lo, hi = boot_ci(x, seed=100 + int(100*alpha))
            row[f"mean_delta__{metric}"] = x.mean()
            row[f"ci95_low__{metric}"] = lo
            row[f"ci95_high__{metric}"] = hi
            row[f"fraction_improved__{metric}"] = np.mean(x < 0)

    trade_rows.append(row)

trade = pd.DataFrame(trade_rows)
trade.to_csv(OUT/"scientific_tradeoffs.csv", index=False)

print("\n===== SCIENTIFIC TRADE-OFFS =====")
print(trade.to_string(index=False))


# ------------------------------------------------------------
# 2. Signed bias vs absolute-bias tradeoff
# ------------------------------------------------------------

if "mp_bias" in df.columns:
    orig = (
        df[df.variant=="original"]
        [["run_id","mp_bias"]]
        .drop_duplicates("run_id")
        .rename(columns={"mp_bias":"original_mp_bias"})
    )

    bias_rows=[]

    for alpha in [0.25,0.5]:
        g = corrupted[corrupted.variant==variant(alpha)][
            ["run_id","mechanism","mp_bias"]
        ].merge(orig,on="run_id")

        g["delta_abs_mp_bias"] = (
            np.abs(g.mp_bias) - np.abs(g.original_mp_bias)
        )

        lo,hi=boot_ci(
            g.delta_abs_mp_bias,
            seed=200+int(100*alpha),
        )

        bias_rows.append({
            "alpha":alpha,
            "n":g.run_id.nunique(),
            "mean_original_abs_mp_bias":
                np.abs(g.original_mp_bias).mean(),
            "mean_after_abs_mp_bias":
                np.abs(g.mp_bias).mean(),
            "mean_delta_abs_mp_bias":
                g.delta_abs_mp_bias.mean(),
            "ci95_low":lo,
            "ci95_high":hi,
            "fraction_abs_bias_improved":
                np.mean(g.delta_abs_mp_bias<0),
        })

    bias=pd.DataFrame(bias_rows)
    bias.to_csv(OUT/"mp_absolute_bias_tradeoff.csv",index=False)

    print("\n===== ABSOLUTE MP-BIAS TRADEOFF =====")
    print(bias.to_string(index=False))


# ------------------------------------------------------------
# 3. Absolute MP RMSE before / after
#    NOTE: these are adapter-level distributions, not star bootstrap.
# ------------------------------------------------------------

if "mp_rmse" in df.columns:
    orig = (
        df[df.variant=="original"]
        [["run_id","mp_rmse"]]
        .drop_duplicates("run_id")
        .rename(columns={"mp_rmse":"original_mp_rmse"})
    )

    abs_rows=[]

    for alpha in [0.25,0.5]:
        g = corrupted[corrupted.variant==variant(alpha)][
            ["run_id","mechanism","rank","target","mp_rmse"]
        ].merge(orig,on="run_id")

        g["paired_change"] = g.mp_rmse - g.original_mp_rmse

        dlo,dhi = boot_ci(
            g.paired_change,
            seed=300+int(alpha*100),
        )

        blo,bhi = boot_ci(
            g.original_mp_rmse,
            seed=301+int(alpha*100),
        )

        alo,ahi = boot_ci(
            g.mp_rmse,
            seed=302+int(alpha*100),
        )

        abs_rows.append({
            "alpha":alpha,
            "n":g.run_id.nunique(),

            "original_mean_mp_rmse":
                g.original_mp_rmse.mean(),
            "original_median_mp_rmse":
                g.original_mp_rmse.median(),
            "original_mean_ci_low":blo,
            "original_mean_ci_high":bhi,

            "after_mean_mp_rmse":
                g.mp_rmse.mean(),
            "after_median_mp_rmse":
                g.mp_rmse.median(),
            "after_mean_ci_low":alo,
            "after_mean_ci_high":ahi,

            "mean_paired_change":
                g.paired_change.mean(),
            "paired_change_ci_low":dlo,
            "paired_change_ci_high":dhi,
        })

    absolute=pd.DataFrame(abs_rows)
    absolute.to_csv(
        OUT/"absolute_mp_rmse_adapter_distribution.csv",
        index=False,
    )

    print("\n===== ABSOLUTE MP RMSE =====")
    print(
        "IMPORTANT: CI below resamples adapters, NOT the 63 test stars."
    )
    print(absolute.to_string(index=False))


# ------------------------------------------------------------
# 4. Rank / target-family consistency versus random null
# ------------------------------------------------------------

strata_rows=[]

for alpha in [0.25,0.5]:
    a=f"{alpha:g}"

    loc = corrupted[
        corrupted.variant==f"shrink_localized_a{a}"
    ][
        ["run_id","mechanism","rank","target",
         "vs_original_delta_mp_rmse"]
    ].rename(
        columns={
            "vs_original_delta_mp_rmse":
            "localized_delta_mp_rmse"
        }
    )

    rnd = corrupted[
        corrupted.variant.str.match(
            rf"^shrink_random_exact_r\d+_a{re.escape(a)}$"
        )
    ]

    if len(rnd)==0:
        print("WARNING: no random exact variants found for alpha",alpha)
        continue

    rnd = (
        rnd.groupby("run_id",as_index=False)
        ["vs_original_delta_mp_rmse"]
        .mean()
        .rename(
            columns={
                "vs_original_delta_mp_rmse":
                "random_mean_delta_mp_rmse"
            }
        )
    )

    g=loc.merge(rnd,on="run_id")
    g["advantage"] = (
        g.random_mean_delta_mp_rmse
        - g.localized_delta_mp_rmse
    )

    for grouping in [["rank"],["target"],["rank","target"]]:
        for key,sub in g.groupby(grouping):
            if not isinstance(key,tuple):
                key=(key,)

            lo,hi=boot_ci(
                sub.advantage,
                seed=400+len(strata_rows),
            )

            row={
                "alpha":alpha,
                "stratification":"+".join(grouping),
                "n":sub.run_id.nunique(),
                "mean_advantage":
                    sub.advantage.mean(),
                "median_advantage":
                    sub.advantage.median(),
                "ci95_low":lo,
                "ci95_high":hi,
                "fraction_localized_better":
                    np.mean(sub.advantage>0),
            }

            for name,val in zip(grouping,key):
                row[name]=val

            strata_rows.append(row)

strata=pd.DataFrame(strata_rows)
strata.to_csv(
    OUT/"rank_target_family_robustness.csv",
    index=False,
)

print("\n===== RANK / TARGET-FAMILY ROBUSTNESS =====")
print(strata.to_string(index=False))

print("\nWROTE:")
for p in sorted(OUT.glob("*.csv")):
    print(p)
