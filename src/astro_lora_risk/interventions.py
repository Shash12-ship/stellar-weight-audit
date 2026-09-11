from __future__ import annotations

import itertools
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import read_h5
from .lora import (
    LoRAConfig,
    freeze_module,
    inject_lora,
    iter_lora,
    load_adapter,
    refactor_delta,
    save_adapter,
)
from .metrics import metric_deltas
from .training import TARGET_PATTERNS, evaluate_model, load_base
from .utils import device_from_arg, set_seed


def _snapshot(model) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    return {
        name: (module.lora_A.detach().clone(), module.lora_B.detach().clone(), module.adapter_scale)
        for name, module in iter_lora(model)
    }


def _restore(model, state) -> None:
    with torch.no_grad():
        for name, module in iter_lora(model):
            a, b, scale = state[name]
            module.lora_A.copy_(a)
            module.lora_B.copy_(b)
            module.adapter_scale = scale


def _module_norms(model) -> dict[str, float]:
    return {
        name: float(torch.linalg.vector_norm(module.effective_delta().detach()))
        for name, module in iter_lora(model)
    }



def _effective_deltas(model) -> dict[str, torch.Tensor]:
    """Snapshot the functional LoRA updates, not the raw A/B factors."""
    return {
        name: module.effective_delta().detach().clone()
        for name, module in iter_lora(model)
    }


def _removed_delta_norm(
    model,
    original_deltas: dict[str, torch.Tensor],
) -> float:
    """Frobenius norm of the total functional LoRA change."""
    modules = dict(iter_lora(model))
    squared = 0.0

    for name, original in original_deltas.items():
        if name not in modules:
            continue

        current = modules[name].effective_delta().detach()
        difference = current - original.to(current.device)

        squared += float(
            torch.sum(difference.float() ** 2)
            .detach()
            .cpu()
        )

    return float(np.sqrt(squared))



def _group_norm(
    names: list[str],
    norms: dict[str, float],
) -> float:
    return float(
        np.sqrt(
            sum(
                float(norms[name]) ** 2
                for name in names
            )
        )
    )


def _matched_control(names: list[str], excluded: set[str], norms: dict[str, float]) -> list[str]:
    candidates = [name for name in norms if name not in excluded]
    target_norms = sorted(norms[name] for name in names)
    chosen = []
    for target in target_norms:
        available = [name for name in candidates if name not in chosen]
        if not available:
            break
        chosen.append(
            min(
                available,
                key=lambda name: abs(np.log(norms[name] + 1e-12) - np.log(target + 1e-12)),
            )
        )
    return chosen



def _group_norm(
    names: list[str],
    norms: dict[str, float],
) -> float:
    """Joint Frobenius norm across disjoint LoRA modules."""
    return float(
        np.sqrt(
            sum(
                float(norms[name]) ** 2
                for name in names
            )
        )
    )


def _matched_control_exact(
    target_names: list[str],
    excluded: set[str],
    norms: dict[str, float],
) -> list[str]:
    """
    Same-size control group with total norm >= target-group norm,
    choosing the closest available norm.
    """
    target_norm = _group_norm(
        target_names,
        norms,
    )

    candidates = [
        name
        for name in norms
        if name not in excluded
    ]

    size = len(target_names)

    valid = []

    for combo in itertools.combinations(
        candidates,
        size,
    ):
        value = _group_norm(
            list(combo),
            norms,
        )

        if value + 1e-12 >= target_norm:
            valid.append(
                (
                    abs(value - target_norm),
                    value,
                    combo,
                )
            )

    if not valid:
        raise ValueError(
            "No same-size control group has enough "
            "functional-update norm for exact matching."
        )

    valid.sort(
        key=lambda item: (
            item[0],
            item[1],
            item[2],
        )
    )

    return list(valid[0][2])


def _random_control_exact(
    target_names: list[str],
    excluded: set[str],
    norms: dict[str, float],
    rng: np.random.Generator,
) -> list[str]:
    """
    Random same-size control drawn only from groups capable
    of matching the target intervention norm.
    """
    target_norm = _group_norm(
        target_names,
        norms,
    )

    candidates = [
        name
        for name in norms
        if name not in excluded
    ]

    size = len(target_names)

    valid = []

    for combo in itertools.combinations(
        candidates,
        size,
    ):
        if (
            _group_norm(
                list(combo),
                norms,
            )
            + 1e-12
            >= target_norm
        ):
            valid.append(combo)

    if not valid:
        raise ValueError(
            "No random same-size control group can "
            "support exact norm matching."
        )

    choice = int(
        rng.integers(
            0,
            len(valid),
        )
    )

    return list(valid[choice])


def _exact_control_removal_fraction(
    target_names: list[str],
    control_names: list[str],
    target_alpha: float,
    norms: dict[str, float],
) -> float:
    """
    Control alpha such that total removed functional-update
    norm exactly matches target_alpha on target_names.
    """
    target_removed = (
        float(target_alpha)
        * _group_norm(
            target_names,
            norms,
        )
    )

    control_norm = _group_norm(
        control_names,
        norms,
    )

    if control_norm <= 1e-12:
        raise ValueError(
            "Control group has zero functional-update norm."
        )

    alpha = target_removed / control_norm

    if alpha > 1.0 + 1e-8:
        raise ValueError(
            f"Exact control requires alpha={alpha:.6f} > 1."
        )

    return float(
        np.clip(
            alpha,
            0.0,
            1.0,
        )
    )



def _component_key(name: str) -> str:
    """LoRA component type independent of transformer depth."""
    if ".attention." in name:
        return name.rsplit(".", 1)[-1]

    if ".mlp." in name:
        return "mlp." + name.rsplit(".", 1)[-1]

    return name.rsplit(".", 1)[-1]


def _component_matched_control_exact(
    target_names: list[str],
    excluded: set[str],
    norms: dict[str, float],
    required_target_alpha: float = 1.0,
) -> list[str]:
    """
    Same number of modules and identical component-type
    multiset, but different module locations.

    The control only needs enough norm to match the
    largest target intervention strength actually tested.
    """
    target_components = sorted(
        _component_key(name)
        for name in target_names
    )

    target_norm = _group_norm(
        target_names,
        norms,
    )

    required_norm = (
        float(required_target_alpha)
        * target_norm
    )

    candidates = [
        name
        for name in norms
        if name not in excluded
    ]

    valid = []

    for combo in itertools.combinations(
        candidates,
        len(target_names),
    ):
        combo = list(combo)

        if sorted(
            _component_key(name)
            for name in combo
        ) != target_components:
            continue

        combo_norm = _group_norm(
            combo,
            norms,
        )

        if combo_norm + 1e-12 < required_norm:
            continue

        valid.append(
            (
                abs(combo_norm - target_norm),
                combo_norm,
                tuple(combo),
            )
        )

    if not valid:
        raise ValueError(
            "No component-matched same-size control "
            "can support the requested intervention budget."
        )

    valid.sort(
        key=lambda item: (
            item[0],
            item[1],
            item[2],
        )
    )

    return list(valid[0][2])


def _random_control_groups_exact(
    target_names: list[str],
    excluded: set[str],
    norms: dict[str, float],
    rng: np.random.Generator,
    count: int = 20,
    forbidden_groups: list[list[str]] | None = None,
    required_target_alpha: float = 1.0,
) -> list[list[str]]:
    """
    Draw distinct same-size random module groups capable
    of exact norm matching up to the maximum target
    intervention strength actually tested.
    """
    target_norm = _group_norm(
        target_names,
        norms,
    )

    required_norm = (
        float(required_target_alpha)
        * target_norm
    )

    candidates = [
        name
        for name in norms
        if name not in excluded
    ]

    forbidden = {
        tuple(sorted(group))
        for group in (forbidden_groups or [])
    }

    valid = []

    for combo in itertools.combinations(
        candidates,
        len(target_names),
    ):
        key = tuple(sorted(combo))

        if key in forbidden:
            continue

        combo_norm = _group_norm(
            list(combo),
            norms,
        )

        if combo_norm + 1e-12 >= required_norm:
            valid.append(combo)

    if not valid:
        raise ValueError(
            "No random control groups can support "
            "the requested intervention budget."
        )

    count = min(
        int(count),
        len(valid),
    )

    chosen_indices = rng.choice(
        len(valid),
        size=count,
        replace=False,
    )

    return [
        list(valid[int(index)])
        for index in chosen_indices
    ]


def _risk_direction(
    module_name: str,
    reference: pd.DataFrame,
    risk_target: str,
    current_run_id: str,
    device: torch.device,
    current_mechanism: str | None = None,
    reference_mode: str = "leave_one_run_out",
    return_centroid: bool = False,
):
    subset = reference[
        (reference.run_id != current_run_id)
        & reference[risk_target].notna()
    ].copy()

    if reference_mode == "same_mechanism_leave_one_run_out":
        if current_mechanism is None:
            raise ValueError(
                "current_mechanism is required for "
                "same_mechanism_leave_one_run_out"
            )

        subset = subset[
            subset["mechanism"].astype(str)
            == str(current_mechanism)
        ]

    elif reference_mode != "leave_one_run_out":
        raise ValueError(
            f"Unknown risk reference mode: "
            f"{reference_mode!r}"
        )

    deltas = []
    risks = []

    for _, row in subset.iterrows():
        payload = torch.load(
            row.adapter_path,
            map_location="cpu",
            weights_only=True,
        )

        if module_name not in payload["modules"]:
            continue

        value = payload["modules"][module_name]

        scale = (
            float(value["alpha"])
            / float(value["rank"])
            * float(
                value.get("adapter_scale", 1.0)
            )
        )

        delta = scale * (
            value["lora_B"].float()
            @ value["lora_A"].float()
        )

        deltas.append(delta)
        risks.append(float(row[risk_target]))

    if len(deltas) < 3:
        return None

    centroid = sum(deltas) / len(deltas)

    values = np.asarray(risks, dtype=float)
    std = values.std()

    if std < 1e-12:
        return None

    weights = (
        values - values.mean()
    ) / std

    accumulator = torch.zeros_like(centroid)

    for delta, weight in zip(deltas, weights):
        accumulator += (
            float(weight)
            * (delta - centroid)
        )

    norm = torch.linalg.vector_norm(accumulator)

    if norm <= 1e-12:
        return None

    direction = (
        accumulator / norm
    ).to(device)

    centroid = centroid.to(device)

    if return_centroid:
        return direction, centroid

    return direction

def _apply_projection(
    model,
    names,
    reference,
    risk_target,
    run_id,
    coefficient,
    device,
    current_mechanism=None,
    reference_mode="leave_one_run_out",
) -> list[str]:
    changed = []
    modules = dict(iter_lora(model))

    with torch.no_grad():
        for name in names:
            if name not in modules:
                continue

            axis = _risk_direction(
                name,
                reference,
                risk_target,
                run_id,
                device,
                current_mechanism=current_mechanism,
                reference_mode=reference_mode,
                return_centroid=True,
            )

            if axis is None:
                continue

            direction, centroid = axis

            module = modules[name]
            delta = module.effective_delta()

            centered = delta - centroid

            # Signed centered projection.
            projection = torch.sum(
                centered * direction
            )

            modified = (
                delta
                - float(coefficient)
                * projection
                * direction
            )

            a, b = refactor_delta(
                modified,
                module.rank,
                module.scale,
            )

            module.lora_A.copy_(a)
            module.lora_B.copy_(b)

            module.adapter_scale = 1.0

            changed.append(name)

    return changed

def run_intervention(
    config: dict,
    run_id: str,
    output_dir: str | Path,
    device_name: str = "auto",
) -> pd.DataFrame:
    seed = int(config.get("seed", 91))
    set_seed(seed)
    run_seed = int.from_bytes(
        hashlib.sha256(
            f"{seed}:{run_id}".encode("utf-8")
        ).digest()[:8],
        byteorder="little",
        signed=False,
    )

    rng = np.random.default_rng(run_seed)
    device = device_from_arg(device_name)
    results = pd.read_csv(config["results_csv"])
    matches = results[results.run_id == run_id]
    if len(matches) != 1:
        raise KeyError(f"Expected one result for run_id={run_id!r}, found {len(matches)}")
    source = matches.iloc[0]
    model, _ = load_base(config["base_checkpoint"], device)
    freeze_module(model)
    lora = LoRAConfig(
        rank=int(source["rank"]),
        alpha=float(source["alpha"]),
        dropout=float(source.get("dropout", 0.0)),
        targets=TARGET_PATTERNS[str(source["target"])],
    )
    inject_lora(model, lora)
    load_adapter(model, source.adapter_path)
    model.to(device)
    original = _snapshot(model)
    original_deltas = _effective_deltas(model)
    norms = _module_norms(model)
    # Mechanism-specific localization from Exp. 3A when available.
    localization_path = config.get("localization_csv")

    if localization_path and Path(localization_path).exists():
        localization = pd.read_csv(localization_path)

        mask = (
            (
                localization["held_out_mechanism"].astype(str)
                == str(source["mechanism"])
            )
            & localization["module"].isin(norms)
        )

        # Cross-fitted causal selection:
        # the target adapter's behavioral outcome was not
        # used to choose its intervention modules.
        if "target_run_id" in localization.columns:
            mask &= (
                localization["target_run_id"].astype(str)
                == str(run_id)
            )

        available = localization[mask].copy()

        localization_target = config.get(
            "localization_target",
            config.get("risk_target", "delta_mp_rmse"),
        )

        if "target" in available.columns:
            available = available[
                available["target"].astype(str)
                == str(localization_target)
            ]

        available = (
            available.groupby("module", as_index=False)["importance"]
            .mean()
        )

        if available.empty:
            raise ValueError(
                f"No localization entries for mechanism="
                f"{source['mechanism']!r}, target="
                f"{localization_target!r}"
            )

    else:
        importance = pd.read_csv(config["importance_csv"])
        available = importance[
            importance.module.isin(norms)
        ].copy()

    top_k = min(
        int(config.get("top_k", 3)),
        len(available),
    )

    top = (
        available.nlargest(top_k, "importance")
        .module.tolist()
    )

    low = (
        available.nsmallest(top_k, "importance")
        .module.tolist()
    )
    removal_fractions = [
        float(value)
        for value in config.get(
            "removal_fractions",
            [0.25, 0.5],
        )
    ]

    max_removal_fraction = max(
        removal_fractions
    )

    include_component_matched_control = bool(
        config.get(
            "include_component_matched_control",
            True,
        )
    )

    component_matched = None

    if include_component_matched_control:
        component_matched = (
            _component_matched_control_exact(
                top,
                set(top),
                norms,
                required_target_alpha=
                    max_removal_fraction,
            )
        )

    forbidden_groups = (
        [component_matched]
        if component_matched is not None
        else []
    )

    random_groups = (
        _random_control_groups_exact(
            top,
            set(top),
            norms,
            rng,
            count=int(
                config.get(
                    "random_control_count",
                    20,
                )
            ),
            forbidden_groups=forbidden_groups,
            required_target_alpha=
                max_removal_fraction,
        )
    )

    table = read_h5(config["data"]["path"])
    split = config["data"].get("test_split", "test")
    eval_config = config.get("evaluation", {"batch_size": 64, "num_workers": 2})
    variants = []

    removal_fractions = config.get(
        "removal_fractions",
        [0.25, 0.5, 0.75, 1.0],
    )

    for alpha in removal_fractions:
        alpha = float(alpha)

        if not 0.0 <= alpha <= 1.0:
            raise ValueError(
                f"Removal fraction must be in [0,1], "
                f"got {alpha}"
            )

        #
        # 3B: cross-fitted localized intervention.
        #
        variants.append(
            (
                f"shrink_localized_a{alpha:g}",
                top,
                1.0 - alpha,
                None,
                alpha,
                alpha,
            )
        )

        #
        # 3D-A: identical component-type multiset,
        # different transformer locations,
        # exact removed norm.
        #
        if component_matched is not None:
            matched_alpha = (
                _exact_control_removal_fraction(
                    top,
                    component_matched,
                    alpha,
                    norms,
                )
            )

            variants.append(
                (
                    f"shrink_component_matched_a{alpha:g}",
                    component_matched,
                    1.0 - matched_alpha,
                    None,
                    alpha,
                    matched_alpha,
                )
            )

        #
        # 3D-B: randomized exact-norm null.
        #
        for random_index, random_names in enumerate(
            random_groups
        ):
            random_alpha = (
                _exact_control_removal_fraction(
                    top,
                    random_names,
                    alpha,
                    norms,
                )
            )

            variants.append(
                (
                    (
                        f"shrink_random_exact_"
                        f"r{random_index:02d}_"
                        f"a{alpha:g}"
                    ),
                    random_names,
                    1.0 - random_alpha,
                    None,
                    alpha,
                    random_alpha,
                )
            )

    #
    # 3C retained as a negative/boundary experiment.
    #
    for coefficient in config.get(
        "projection_coefficients",
        [0.5, 1.0],
    ):
        coefficient = float(coefficient)

        variants.append(
            (
                f"risk_projection_{coefficient:g}",
                top,
                None,
                coefficient,
                np.nan,
                np.nan,
            )
        )

    rows = []
    original_metrics, original_predictions = evaluate_model(
        model, table, split, eval_config, device
    )
    rows.append({
        "run_id": run_id,
        "mechanism": str(source["mechanism"]),
        "variant": "original",
        "modules": [],
        "target_removal_fraction": 0.0,
        "applied_removal_fraction": 0.0,
        "removed_delta_norm": 0.0,
        **original_metrics,
    })
    output_dir = Path(output_dir) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    original_predictions.to_csv(
        prediction_dir / "original.csv",
        index=False,
    )
    for (
        label,
        names,
        scale,
        projection,
        target_alpha,
        applied_alpha,
    ) in variants:
        _restore(model, original)
        changed = list(names)
        if projection is None:
            for name, module in iter_lora(model):
                if name in names:
                    module.adapter_scale = float(scale)
        else:
            changed = _apply_projection(
                model,
                names,
                results,
                config.get("risk_target", "delta_mp_rmse"),
                run_id,
                projection,
                device,
                current_mechanism=str(source["mechanism"]),
                reference_mode=config.get(
                    "risk_reference_mode",
                    "leave_one_run_out",
                ),
            )
        metrics, predictions = evaluate_model(
            model, table, split, eval_config, device
        )

        if label in {
            "shrink_localized_a0.25",
            "shrink_localized_a0.5",
        }:
            predictions.to_csv(
                prediction_dir / f"{label}.csv",
                index=False,
            )
        row = {
            "run_id": run_id,
            "mechanism": str(source["mechanism"]),
            "variant": label,
            "modules": json.dumps(changed),
            "target_removal_fraction": target_alpha,
            "applied_removal_fraction": applied_alpha,
            "removed_delta_norm": _removed_delta_norm(
                model,
                original_deltas,
            ),
            **metrics,
            **{
                f"vs_original_{key}": value
                for key, value in metric_deltas(metrics, original_metrics).items()
            },
        }
        rows.append(row)
        if config.get("save_variants", False):
            save_adapter(
                model,
                output_dir / f"{label}.pt",
                {"parent_run_id": run_id, "variant": label, "modules": changed},
            )
    _restore(model, original)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "interventions.csv", index=False)
    return frame


def collect_interventions(root: str | Path, output: str | Path) -> pd.DataFrame:
    files = sorted(Path(root).glob("*/interventions.csv"))
    if not files:
        raise FileNotFoundError(f"No intervention tables below {root}")
    frame = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame
