from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.metrics import precision_score, r2_score, recall_score, roc_auc_score


def robust_scatter(residual: np.ndarray) -> float:
    residual = np.asarray(residual, dtype=float)
    center = np.nanmedian(residual)
    return float(1.4826 * np.nanmedian(np.abs(residual - center)))


def regression_metrics(
    target: np.ndarray,
    prediction: np.ndarray,
    uncertainty: np.ndarray | None = None,
    prefix: str = "",
) -> dict[str, float]:
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    valid = np.isfinite(target) & np.isfinite(prediction)
    target, prediction = target[valid], prediction[valid]
    residual = prediction - target
    out = {
        f"{prefix}n": float(len(target)),
        f"{prefix}rmse": float(np.sqrt(np.mean(residual**2))) if len(target) else np.nan,
        f"{prefix}mae": float(np.mean(np.abs(residual))) if len(target) else np.nan,
        f"{prefix}bias": float(np.median(residual)) if len(target) else np.nan,
        f"{prefix}scatter": robust_scatter(residual) if len(target) else np.nan,
        f"{prefix}r2": float(r2_score(target, prediction)) if len(target) > 1 else np.nan,
        f"{prefix}mdf_wasserstein": float(wasserstein_distance(target, prediction))
        if len(target)
        else np.nan,
    }
    if not len(target):
        out[f"{prefix}vmp_recall"] = np.nan
        out[f"{prefix}vmp_precision"] = np.nan
        out[f"{prefix}vmp_auroc"] = np.nan
        if uncertainty is not None:
            out[f"{prefix}coverage_68"] = np.nan
            out[f"{prefix}coverage_95"] = np.nan
            out[f"{prefix}mean_sigma"] = np.nan
        return out
    truth_vmp, pred_vmp = target < -2.0, prediction < -2.0
    out[f"{prefix}vmp_recall"] = float(recall_score(truth_vmp, pred_vmp, zero_division=0))
    out[f"{prefix}vmp_precision"] = float(precision_score(truth_vmp, pred_vmp, zero_division=0))
    if len(np.unique(truth_vmp)) == 2:
        out[f"{prefix}vmp_auroc"] = float(roc_auc_score(truth_vmp, -prediction))
    else:
        out[f"{prefix}vmp_auroc"] = np.nan
    if uncertainty is not None:
        sigma = np.asarray(uncertainty, dtype=float)[valid]
        for width, label in [(1.0, "68"), (1.96, "95")]:
            out[f"{prefix}coverage_{label}"] = float(np.mean(np.abs(residual) <= width * sigma))
        out[f"{prefix}mean_sigma"] = float(np.mean(sigma))
    return out


def stratified_metrics(
    target: np.ndarray,
    prediction: np.ndarray,
    uncertainty: np.ndarray | None = None,
    metal_poor_threshold: float = -1.0,
) -> dict[str, float]:
    out = regression_metrics(target, prediction, uncertainty, prefix="all_")
    target = np.asarray(target)
    for label, mask in {
        "mp_": target < metal_poor_threshold,
        "mr_": target >= metal_poor_threshold,
        "vmp_": target < -2.0,
    }.items():
        subset_uncertainty = None if uncertainty is None else np.asarray(uncertainty)[mask]
        out.update(
            regression_metrics(
                target[mask], np.asarray(prediction)[mask], subset_uncertainty, label
            )
        )
    return out


def metric_deltas(metrics: dict[str, float], baseline: dict[str, float]) -> dict[str, float]:
    return {
        f"delta_{key}": float(value - baseline[key])
        for key, value in metrics.items()
        if key in baseline
        and np.isfinite(value)
        and np.isfinite(baseline[key])
        and not key.endswith("_n")
    }


def silent_failure(
    metrics: dict[str, float], baseline: dict[str, float], tolerance: float = 0.0
) -> bool:
    return bool(
        metrics["all_rmse"] < baseline["all_rmse"] - tolerance
        and metrics["mp_rmse"] > baseline["mp_rmse"] + tolerance
    )
