from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import combine_kernels, load_kernel_bundle


def kernel_gp_predict(
    kernel: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    y: np.ndarray,
    ridge: float,
) -> tuple[np.ndarray, np.ndarray]:
    train_kernel = kernel[np.ix_(train, train)]
    cross_kernel = kernel[np.ix_(test, train)]
    y_mean = y[train].mean(0)
    y_scale = y[train].std(0)
    y_scale[y_scale < 1e-8] = 1.0
    standardized = (y[train] - y_mean) / y_scale
    regularized = train_kernel + ridge * np.eye(len(train))
    chol = np.linalg.cholesky(regularized + 1e-10 * np.eye(len(train)))
    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, standardized))
    prediction = cross_kernel @ alpha * y_scale + y_mean
    projection = np.linalg.solve(chol, cross_kernel.T)
    latent_variance = np.clip(np.diag(kernel)[test] - np.sum(projection**2, axis=0), 1e-10, None)
    sigma = np.sqrt(latent_variance)[:, None] * y_scale[None, :]
    return prediction, sigma


def _lomo_score(
    kernel: np.ndarray,
    mechanisms: np.ndarray,
    y: np.ndarray,
    ridge: float,
    indices: np.ndarray | None = None,
) -> float:
    indices = np.arange(len(kernel)) if indices is None else np.asarray(indices)
    errors = []
    for mechanism in np.unique(mechanisms[indices]):
        test = indices[mechanisms[indices] == mechanism]
        train = indices[mechanisms[indices] != mechanism]
        if not len(train) or not len(test):
            continue
        prediction, _ = kernel_gp_predict(kernel, train, test, y, ridge)
        errors.append(np.mean(np.abs(prediction - y[test])))
    return float(np.mean(errors))


def select_hyperparameters(
    kernels: dict[str, np.ndarray],
    mechanisms: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray | None = None,
) -> tuple[tuple[float, float, float], float]:
    beta_grid = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (2.0, 1.0, 1.0),
        (1.0, 2.0, 1.0),
        (1.0, 1.0, 2.0),
    ]
    ridge_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    best = (float("inf"), beta_grid[0], ridge_grid[0])
    for beta, ridge in itertools.product(beta_grid, ridge_grid):
        kernel = combine_kernels(kernels, beta)
        score = _lomo_score(kernel, mechanisms, y, ridge, indices)
        if score < best[0]:
            best = (score, beta, ridge)
    return best[1], best[2]


def conformal_multiplier(
    kernel: np.ndarray,
    mechanisms: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    ridge: float,
    miscoverage: float = 0.1,
) -> np.ndarray:
    """Calibrate GP scale on inner mechanism folds; no OOD-coverage claim is implied."""

    scores = []
    for mechanism in np.unique(mechanisms[indices]):
        calibration = indices[mechanisms[indices] == mechanism]
        fit_indices = indices[mechanisms[indices] != mechanism]
        if not len(fit_indices) or not len(calibration):
            continue
        prediction, sigma = kernel_gp_predict(kernel, fit_indices, calibration, y, ridge)
        scores.append(np.abs(y[calibration] - prediction) / np.maximum(sigma, 1e-8))
    if not scores:
        return np.ones(y.shape[1])
    values = np.concatenate(scores, axis=0)
    quantile = min(1.0, np.ceil((len(values) + 1) * (1 - miscoverage)) / len(values))
    return np.quantile(values, quantile, axis=0, method="higher")


def _prediction_scores(frame: pd.DataFrame, targets: list[str], prefix: str) -> list[dict]:
    output = []
    for target in targets:
        truth = frame[f"true__{target}"].to_numpy()
        prediction = frame[f"pred__{target}"].to_numpy()
        correlation = (
            spearmanr(truth, prediction).statistic if len(np.unique(truth)) > 1 else np.nan
        )
        output.append(
            {
                "model": prefix,
                "target": target,
                "mae": mean_absolute_error(truth, prediction),
                "r2": r2_score(truth, prediction) if len(truth) > 1 else np.nan,
                "spearman": correlation,
            }
        )
    return output


def _tabular_lomo(
    x: pd.DataFrame,
    metadata_columns: list[str],
    results: pd.DataFrame,
    targets: list[str],
    model_name: str,
) -> pd.DataFrame:
    rows = []
    mechanisms = results.mechanism.astype(str).to_numpy()
    numeric = [column for column in x.columns if column not in metadata_columns]
    if metadata_columns:
        transform = ColumnTransformer(
            [
                ("metadata", OneHotEncoder(handle_unknown="ignore"), metadata_columns),
                ("numeric", StandardScaler(), numeric),
            ]
        )
        make_estimator = lambda: make_pipeline(transform, Ridge(alpha=1.0))
    else:
        make_estimator = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    for held_out in np.unique(mechanisms):
        train = mechanisms != held_out
        test = ~train
        estimator = make_estimator()
        estimator.fit(x.loc[train], results.loc[train, targets])
        prediction = np.asarray(estimator.predict(x.loc[test]))
        if prediction.ndim == 1:
            prediction = prediction[:, None]
        for local, global_index in enumerate(results.index[test]):
            row = {
                "model": model_name,
                "held_out_mechanism": held_out,
                "run_id": results.loc[global_index, "run_id"],
            }
            for column_index, target in enumerate(targets):
                row[f"true__{target}"] = results.loc[global_index, target]
                row[f"pred__{target}"] = prediction[local, column_index]
            rows.append(row)
    return pd.DataFrame(rows)


def kernel_pca(kernel: np.ndarray, dimensions: int = 2) -> tuple[np.ndarray, np.ndarray]:
    count = len(kernel)
    center = np.eye(count) - np.ones((count, count)) / count
    centered = center @ kernel @ center
    eigenvalues, eigenvectors = np.linalg.eigh((centered + centered.T) / 2)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order[:dimensions]], 0, None)
    return eigenvectors[:, order[:dimensions]] * np.sqrt(eigenvalues), eigenvalues


def run_forecasting(config: dict, output_dir: str | Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(config["results_csv"])
    kernels, metadata = load_kernel_bundle(config["kernel_bundle"])
    if results.run_id.tolist() != metadata["run_ids"]:
        raise ValueError("Kernel bundle and results table run order differ; rebuild features")
    targets = [target for target in config["targets"] if target in results.columns]
    if not targets:
        raise KeyError(f"None of the configured targets exist: {config['targets']}")
    y = results[targets].to_numpy(dtype=float)
    mechanisms = results.mechanism.astype(str).to_numpy()
    structural_rows = []
    fold_hyperparameters = {}
    for held_out in np.unique(mechanisms):
        test = np.flatnonzero(mechanisms == held_out)
        train = np.flatnonzero(mechanisms != held_out)
        beta, ridge = select_hyperparameters(kernels, mechanisms, y, train)
        fold_kernel = combine_kernels(kernels, beta)
        multiplier = conformal_multiplier(fold_kernel, mechanisms, y, train, ridge)
        prediction, sigma = kernel_gp_predict(fold_kernel, train, test, y, ridge)
        fold_hyperparameters[held_out] = {
            "beta": beta,
            "ridge": ridge,
            "conformal_90": multiplier.tolist(),
        }
        for local, index in enumerate(test):
            row = {
                "model": "structural_kernel",
                "held_out_mechanism": held_out,
                "run_id": results.run_id.iloc[index],
            }
            for column, target in enumerate(targets):
                row[f"true__{target}"] = y[index, column]
                row[f"pred__{target}"] = prediction[local, column]
                row[f"sigma__{target}"] = sigma[local, column]
                row[f"lower90__{target}"] = (
                    prediction[local, column] - multiplier[column] * sigma[local, column]
                )
                row[f"upper90__{target}"] = (
                    prediction[local, column] + multiplier[column] * sigma[local, column]
                )
            structural_rows.append(row)
    structural = pd.DataFrame(structural_rows)
    feature_frame = pd.read_csv(Path(config["kernel_bundle"]).with_suffix(".features.csv"))
    weight_x = feature_frame.drop(columns=["run_id"])
    weight_predictions = _tabular_lomo(weight_x, [], results, targets, "weight_statistics")
    metadata_columns = ["rank", "alpha", "target", "learning_rate", "strength"]
    metadata_x = results[metadata_columns].copy()
    metadata_predictions = _tabular_lomo(
        metadata_x,
        [column for column in metadata_columns if not is_numeric_dtype(metadata_x[column])],
        results,
        targets,
        "training_metadata",
    )
    predictions = pd.concat(
        [structural, weight_predictions, metadata_predictions], ignore_index=True, sort=False
    )
    predictions.to_csv(output_dir / "held_out_predictions.csv", index=False)
    scores = []
    for model_name, frame in predictions.groupby("model"):
        scores.extend(_prediction_scores(frame, targets, model_name))
    pd.DataFrame(scores).to_csv(output_dir / "forecast_scores.csv", index=False)
    map_beta, map_ridge = select_hyperparameters(kernels, mechanisms, y)
    combined = combine_kernels(kernels, map_beta)
    coordinates, eigenvalues = kernel_pca(combined)
    map_frame = results[["run_id", "mechanism"]].copy()
    map_frame["kpca_1"], map_frame["kpca_2"] = coordinates[:, 0], coordinates[:, 1]
    map_frame.to_csv(output_dir / "risk_map.csv", index=False)
    _plot_map(map_frame, results, targets[0], output_dir / "risk_map.png")
    summary = {
        "targets": targets,
        "map_beta_direction_subspace_scale": map_beta,
        "map_ridge": map_ridge,
        "nested_fold_hyperparameters": fold_hyperparameters,
        "kernel_pca_eigenvalues": eigenvalues.tolist(),
        "interpretation": "LOMO intervals are model-support indicators, not OOD coverage guarantees.",
    }
    with (output_dir / "forecast_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    return summary


def component_importance(config: dict, output: str | Path) -> pd.DataFrame:
    results = pd.read_csv(config["results_csv"])
    kernels, metadata = load_kernel_bundle(config["kernel_bundle"])
    targets = [target for target in config["targets"] if target in results.columns]
    y = results[targets].to_numpy(dtype=float)
    mechanisms = results.mechanism.astype(str).to_numpy()
    beta, ridge = select_hyperparameters(kernels, mechanisms, y)
    all_modules = set(range(len(metadata["modules"])))
    full_score = _lomo_score(combine_kernels(kernels, beta), mechanisms, y, ridge)
    rows = []
    for index, name in enumerate(metadata["modules"]):
        reduced = combine_kernels(kernels, beta, all_modules - {index})
        reduced_score = _lomo_score(reduced, mechanisms, y, ridge)
        rows.append(
            {
                "module_index": index,
                "module": name,
                "full_lomo_mae": full_score,
                "without_module_lomo_mae": reduced_score,
                "importance": reduced_score - full_score,
            }
        )
    frame = pd.DataFrame(rows).sort_values("importance", ascending=False)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


def select_next_adapters(config: dict, output: str | Path, count: int = 10) -> pd.DataFrame:
    """Optional information-efficient audit: greedily select high posterior variance runs."""

    results = pd.read_csv(config["results_csv"])
    kernels, _ = load_kernel_bundle(config["kernel_bundle"])
    kernel = combine_kernels(kernels)
    selected = [int(np.argmax(np.diag(kernel)))]
    candidates = set(range(len(kernel))) - set(selected)
    rows = []
    while candidates and len(selected) < count:
        train = np.array(selected)
        candidate_array = np.array(sorted(candidates))
        regularized = kernel[np.ix_(train, train)] + 1e-3 * np.eye(len(train))
        cross = kernel[np.ix_(candidate_array, train)]
        variance = np.diag(kernel)[candidate_array] - np.sum(
            cross * np.linalg.solve(regularized, cross.T).T, axis=1
        )
        choice = int(candidate_array[np.argmax(variance)])
        rows.append(
            {
                "selection_order": len(selected) + 1,
                "run_id": results.run_id.iloc[choice],
                "conditional_variance": float(variance.max()),
            }
        )
        selected.append(choice)
        candidates.remove(choice)
    frame = pd.DataFrame(rows)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


def _plot_map(map_frame: pd.DataFrame, results: pd.DataFrame, target: str, output: Path) -> None:
    joined = map_frame.merge(results[["run_id", target]], on="run_id")
    figure, axis = plt.subplots(figsize=(8, 6))
    points = axis.scatter(
        joined.kpca_1, joined.kpca_2, c=joined[target], cmap="coolwarm", s=38, alpha=0.85
    )
    axis.set(xlabel="kernel PC 1", ylabel="kernel PC 2", title=f"Weight-space risk map: {target}")
    figure.colorbar(points, ax=axis, label=target)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
