from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import pandas as pd


def build_manifest(config: dict) -> pd.DataFrame:
    bank = config["bank"]
    rows: list[dict] = []
    mechanisms = bank["mechanisms"]
    for mechanism_entry in mechanisms:
        mechanism = mechanism_entry["name"]
        strengths = mechanism_entry.get("strengths", [0.0])
        grid = itertools.product(
            strengths,
            bank.get("ranks", [4]),
            bank.get("targets", ["attention"]),
            bank.get("learning_rates", [1e-4]),
            bank.get("seeds", [0]),
        )
        for strength, rank, target, learning_rate, seed in grid:
            alpha = float(rank) * float(bank.get("alpha_over_rank", 2.0))
            row = {
                "mechanism": mechanism,
                "strength": float(strength),
                "rank": int(rank),
                "alpha": alpha,
                "target": target,
                "learning_rate": float(learning_rate),
                "seed": int(seed),
                "epochs": int(bank.get("epochs", config.get("training", {}).get("epochs", 20))),
                "dropout": float(bank.get("dropout", 0.0)),
            }
            fingerprint = hashlib.sha1(json.dumps(row, sort_keys=True).encode()).hexdigest()[:10]
            row["run_id"] = f"{mechanism}-{fingerprint}"
            rows.append(row)
    frame = pd.DataFrame(rows).sort_values(
        ["mechanism", "strength", "rank", "target", "learning_rate", "seed"]
    )
    frame.insert(0, "array_index", range(len(frame)))
    return frame


def save_manifest(config: dict, output: str | Path) -> pd.DataFrame:
    frame = build_manifest(config)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


def collect_results(adapter_root: str | Path, output: str | Path) -> pd.DataFrame:
    records = []
    for path in sorted(Path(adapter_root).glob("*/result.json")):
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        record.pop("history", None)
        record.pop("matched_modules", None)
        records.append(record)
    if not records:
        raise FileNotFoundError(f"No result.json files found below {adapter_root}")
    frame = pd.DataFrame(records)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame
