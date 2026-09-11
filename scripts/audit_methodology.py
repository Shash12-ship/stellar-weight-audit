from __future__ import annotations

from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd


ROOT = Path(".")
RESULTS = ROOT / "results/exp1/results.csv"
DATA = ROOT / "data/desi_apogee_specclip.h5"
OUT = ROOT / "results/methodology_audit.txt"


def emit(lines, text=""):
    print(text)
    lines.append(str(text))


lines = []

emit(lines, "=" * 100)
emit(lines, "ASTRO-LORA-RISK METHODOLOGY AUDIT")
emit(lines, "=" * 100)


# ============================================================
# 1. EXPERIMENT DESIGN / SPLIT COUNTS VISIBLE IN RESULTS
# ============================================================

df = pd.read_csv(RESULTS)

emit(lines, "\n\n===== 1. EXPERIMENT DESIGN =====")

emit(lines, f"rows: {len(df)}")
emit(lines, f"run_ids: {df.run_id.nunique()}")
emit(lines, f"mechanisms: {sorted(df.mechanism.unique())}")
emit(lines, f"ranks: {sorted(df['rank'].unique())}")
emit(lines, f"targets: {sorted(df.target.unique())}")
emit(lines, f"seeds: {sorted(df.seed.unique())}")

emit(lines, "\nRuns per mechanism:")
emit(
    lines,
    df.groupby("mechanism")
      .run_id.nunique()
      .to_string()
)

emit(lines, "\nFactorial cells per mechanism:")
fact = (
    df.groupby(
        ["mechanism", "rank", "target", "seed"]
    )
    .size()
    .rename("n")
)
emit(lines, fact.to_string())


# ============================================================
# 2. TRAINING / TEST COUNTS RECORDED IN EXP1
# ============================================================

emit(lines, "\n\n===== 2. COUNTS RECORDED IN EXP1 =====")

count_cols = [
    "training_examples",
    "all_n",
    "mr_n",
    "mp_n",
    "vmp_n",
]

for c in count_cols:
    if c in df.columns:
        vals = sorted(
            pd.Series(df[c])
            .dropna()
            .unique()
            .tolist()
        )
        emit(lines, f"{c}: {vals}")

emit(lines, "\nCounts by mechanism:")
cols = [
    c for c in count_cols
    if c in df.columns
]

emit(
    lines,
    df.groupby("mechanism")[cols]
      .agg(lambda x: sorted(pd.Series(x).dropna().unique().tolist()))
      .to_string()
)


# ============================================================
# 3. CORRUPTION STRENGTHS
# ============================================================

emit(lines, "\n\n===== 3. CORRUPTION STRENGTH VALUES =====")

for mech, g in df.groupby("mechanism"):
    emit(
        lines,
        (
            f"{mech:28s} "
            f"strength={sorted(g.strength.dropna().unique().tolist())} "
            f"alpha={sorted(g.alpha.dropna().unique().tolist())}"
        )
    )


# ============================================================
# 4. RECONSTRUCT FROZEN-REFERENCE BASELINE
#
# Results contain:
# delta_metric = adapter_metric - reference_metric
#
# Therefore:
# reference_metric = adapter_metric - delta_metric
#
# If this is correct, reconstructed values should be
# essentially identical for all 84 rows.
# ============================================================

emit(lines, "\n\n===== 4. RECONSTRUCTED FROZEN-REFERENCE BASELINE =====")

pairs = [
    ("all_rmse", "delta_all_rmse"),
    ("all_mae", "delta_all_mae"),
    ("all_bias", "delta_all_bias"),
    ("all_r2", "delta_all_r2"),
    ("all_mdf_wasserstein", "delta_all_mdf_wasserstein"),

    ("mp_rmse", "delta_mp_rmse"),
    ("mp_mae", "delta_mp_mae"),
    ("mp_bias", "delta_mp_bias"),
    ("mp_r2", "delta_mp_r2"),
    ("mp_mdf_wasserstein", "delta_mp_mdf_wasserstein"),

    ("mr_rmse", "delta_mr_rmse"),
    ("mr_mae", "delta_mr_mae"),
    ("mr_bias", "delta_mr_bias"),

    ("vmp_rmse", "delta_vmp_rmse"),
    ("vmp_mae", "delta_vmp_mae"),
    ("vmp_bias", "delta_vmp_bias"),
]

baseline_rows = []

for metric, delta in pairs:

    if metric not in df.columns or delta not in df.columns:
        continue

    reconstructed = (
        df[metric].astype(float)
        - df[delta].astype(float)
    )

    reconstructed = reconstructed.dropna()

    if len(reconstructed) == 0:
        continue

    baseline_rows.append(
        {
            "metric": metric,
            "mean": reconstructed.mean(),
            "std_across_84": reconstructed.std(ddof=1),
            "min": reconstructed.min(),
            "max": reconstructed.max(),
            "range": reconstructed.max() - reconstructed.min(),
        }
    )

base = pd.DataFrame(baseline_rows)

emit(lines, base.to_string(index=False))

if len(base):
    base.to_csv(
        "results/reconstructed_reference_metrics.csv",
        index=False,
    )


# ============================================================
# 5. HDF5 STRUCTURE
# ============================================================

emit(lines, "\n\n===== 5. HDF5 DATASET STRUCTURE =====")

if not DATA.exists():
    emit(lines, f"MISSING DATA FILE: {DATA}")

else:
    with h5py.File(DATA, "r") as h5:

        emit(lines, f"HDF5 root attrs: {dict(h5.attrs)}")

        datasets = []

        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                datasets.append(
                    (
                        name,
                        obj.shape,
                        str(obj.dtype),
                        dict(obj.attrs),
                    )
                )

        h5.visititems(visitor)

        for name, shape, dtype, attrs in datasets:
            emit(
                lines,
                f"{name:60s} shape={shape!s:20s} dtype={dtype}"
            )

            if attrs:
                emit(
                    lines,
                    f"    attrs={attrs}"
                )


# ============================================================
# 6. SPLIT DATASETS / SPLIT COUNTS
# ============================================================

emit(lines, "\n\n===== 6. SPLIT CANDIDATES IN HDF5 =====")

if DATA.exists():

    with h5py.File(DATA, "r") as h5:

        candidates = []

        def split_visitor(name, obj):

            if not isinstance(obj, h5py.Dataset):
                return

            lname = name.lower()

            if any(
                token in lname
                for token in [
                    "split",
                    "train",
                    "valid",
                    "val",
                    "test",
                    "fold",
                ]
            ):
                candidates.append(name)

        h5.visititems(split_visitor)

        if not candidates:
            emit(lines, "No obvious split-named HDF5 datasets found.")

        for name in candidates:

            ds = h5[name]

            emit(
                lines,
                f"\n{name} shape={ds.shape} dtype={ds.dtype}"
            )

            try:
                x = np.asarray(ds)

                if x.size <= 100000:
                    flat = x.ravel()

                    if flat.dtype.kind in "SUO":
                        flat = np.array([
                            (
                                v.decode()
                                if isinstance(v, bytes)
                                else str(v)
                            )
                            for v in flat
                        ])

                    vals, counts = np.unique(
                        flat,
                        return_counts=True,
                    )

                    if len(vals) <= 30:
                        emit(
                            lines,
                            "unique/counts: "
                            + str(
                                list(
                                    zip(
                                        vals.tolist(),
                                        counts.tolist(),
                                    )
                                )
                            )
                        )

            except Exception as exc:
                emit(lines, f"could not inspect values: {exc}")


# ============================================================
# 7. ID / DUPLICATE AUDIT
# ============================================================

emit(lines, "\n\n===== 7. ID / DUPLICATE CANDIDATES IN HDF5 =====")

if DATA.exists():

    with h5py.File(DATA, "r") as h5:

        id_names = []

        def id_visitor(name, obj):

            if not isinstance(obj, h5py.Dataset):
                return

            lname = name.lower()

            if any(
                token in lname
                for token in [
                    "id",
                    "source",
                    "targetid",
                    "object",
                    "star",
                    "apogee",
                    "desi",
                ]
            ):
                # Avoid printing giant spectral arrays merely
                # because parent groups contain DESI/APOGEE.
                if len(obj.shape) <= 1:
                    id_names.append(name)

        h5.visititems(id_visitor)

        if not id_names:
            emit(lines, "No obvious 1-D ID datasets found.")

        for name in id_names:

            ds = h5[name]

            try:
                x = np.asarray(ds).ravel()

                if x.dtype.kind in "SUO":
                    x = np.array([
                        (
                            v.decode()
                            if isinstance(v, bytes)
                            else str(v)
                        )
                        for v in x
                    ])

                valid = pd.Series(x).dropna()

                n = len(valid)
                nu = valid.nunique()

                emit(
                    lines,
                    (
                        f"{name:60s} "
                        f"n={n} unique={nu} duplicates={n-nu}"
                    )
                )

                if n - nu > 0:
                    dup = (
                        valid[
                            valid.duplicated(keep=False)
                        ]
                        .value_counts()
                        .head(20)
                    )

                    emit(
                        lines,
                        "  duplicate examples:"
                    )

                    emit(
                        lines,
                        dup.to_string()
                    )

            except Exception as exc:
                emit(
                    lines,
                    f"{name}: inspection failed: {exc}"
                )


# ============================================================
# 8. SEARCH REPO FOR CROSSMATCH / DUPLICATE LOGIC
# ============================================================

def text_files():

    allowed_suffix = {
        ".py",
        ".yaml",
        ".yml",
        ".md",
        ".txt",
        ".toml",
        ".json",
        ".sh",
    }

    for base in [
        ROOT / "src",
        ROOT / "scripts",
        ROOT / "configs",
        ROOT,
    ]:

        if not base.exists():
            continue

        for p in base.rglob("*"):

            if not p.is_file():
                continue

            if p.suffix.lower() not in allowed_suffix:
                continue

            if ".venv" in p.parts:
                continue

            if "results" in p.parts:
                continue

            yield p


all_text_files = list(dict.fromkeys(text_files()))


def grep_context(title, regexes, max_hits=100):

    emit(lines, "\n\n===== " + title + " =====")

    pats = [
        re.compile(r, re.I)
        for r in regexes
    ]

    hits = 0

    for p in all_text_files:

        try:
            content = p.read_text(
                errors="ignore"
            ).splitlines()
        except Exception:
            continue

        for i, line in enumerate(content):

            if not any(
                pat.search(line)
                for pat in pats
            ):
                continue

            start = max(0, i - 2)
            end = min(
                len(content),
                i + 3,
            )

            emit(
                lines,
                f"\n--- {p}:{i+1} ---"
            )

            for j in range(start, end):
                prefix = ">" if j == i else " "
                emit(
                    lines,
                    f"{prefix}{j+1:5d}: {content[j]}"
                )

            hits += 1

            if hits >= max_hits:
                emit(
                    lines,
                    f"\n[stopped after {max_hits} hits]"
                )
                return

    if hits == 0:
        emit(lines, "No matches.")


grep_context(
    "8. CROSSMATCH / DUPLICATE HANDLING SOURCE EVIDENCE",
    [
        r"cross.?match",
        r"duplicate",
        r"dedup",
        r"unique.*star",
        r"source[_ ]?id",
        r"targetid",
        r"apogee",
        r"desi",
    ],
    max_hits=120,
)


# ============================================================
# 9. CORRUPTION IMPLEMENTATION
# ============================================================

grep_context(
    "9. CORRUPTION IMPLEMENTATION / MAGNITUDES",
    [
        r"continuum[_ -]?tilt",
        r"metal[_ -]?poor[_ -]?label",
        r"population[_ -]?imbalance",
        r"resolution[_ -]?shift",
        r"snr[_ -]?selection",
        r"wavelength[_ -]?mask",
        r"strength",
    ],
    max_hits=180,
)


# ============================================================
# 10. EVALUATION / TEST-SPLIT TRACE
# ============================================================

grep_context(
    "10. EVALUATION AND TEST-SPLIT TRACE",
    [
        r"test_split",
        r"split.*test",
        r"\btest\b",
        r"delta_mp_rmse",
        r"delta_all_rmse",
        r"evaluate",
        r"evaluation",
        r"results_csv",
    ],
    max_hits=180,
)


# ============================================================
# 11. LOCALIZATION TRACE
# ============================================================

grep_context(
    "11. LOCALIZATION TARGET / DATA SOURCE TRACE",
    [
        r"component_crossfit",
        r"localization",
        r"delta_mp_rmse",
        r"results/exp1/results.csv",
        r"results_csv",
    ],
    max_hits=140,
)


OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

OUT.write_text(
    "\n".join(lines)
)

print("\n\nWROTE:", OUT)
