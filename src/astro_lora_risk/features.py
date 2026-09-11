from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .lora import compact_svd_from_factors


@dataclass
class Component:
    a: torch.Tensor
    b: torch.Tensor
    scale: float
    base_norm: float
    left: torch.Tensor
    singular: torch.Tensor
    right: torch.Tensor

    @property
    def norm(self) -> float:
        return float(torch.linalg.vector_norm(self.singular))

    @property
    def stable_rank(self) -> float:
        if self.singular.numel() == 0 or float(self.singular.max()) == 0:
            return 0.0
        return float(self.singular.square().sum() / self.singular.max().square())

    @property
    def effective_rank(self) -> float:
        values = self.singular / self.singular.sum().clamp_min(1e-12)
        entropy = -(values * values.clamp_min(1e-12).log()).sum()
        return float(torch.exp(entropy))


def load_components(adapter_path: str | Path) -> dict[str, Component]:
    payload = torch.load(adapter_path, map_location="cpu", weights_only=True)
    output = {}
    for name, value in payload["modules"].items():
        a = value["lora_A"].double()
        b = value["lora_B"].double()
        scale = (
            float(value["alpha"]) / float(value["rank"]) * float(value.get("adapter_scale", 1.0))
        )
        left, singular, right = compact_svd_from_factors(a, b, scale)
        nonzero = singular > max(float(singular.max()) * 1e-10, 1e-14)
        output[name] = Component(
            a=a,
            b=b,
            scale=scale,
            base_norm=float(value.get("base_norm", 1.0)),
            left=left[:, nonzero],
            singular=singular[nonzero],
            right=right[:, nonzero],
        )
    return output


def factor_inner(first: Component, second: Component) -> float:
    value = torch.sum((first.b.T @ second.b) * (first.a @ second.a.T))
    return float(first.scale * second.scale * value)


def directional_similarity(first: Component | None, second: Component | None) -> float:
    if first is None or second is None or first.norm == 0 or second.norm == 0:
        return 0.0
    return float(np.clip(factor_inner(first, second) / (first.norm * second.norm), -1.0, 1.0))


def subspace_similarity(first: Component | None, second: Component | None) -> float:
    if (
        first is None
        or second is None
        or first.singular.numel() == 0
        or second.singular.numel() == 0
    ):
        return 0.0
    left = float(torch.linalg.matrix_norm(first.left.T @ second.left).square())
    right = float(torch.linalg.matrix_norm(first.right.T @ second.right).square())
    left /= np.sqrt(first.left.shape[1] * second.left.shape[1])
    right /= np.sqrt(first.right.shape[1] * second.right.shape[1])
    size = max(len(first.singular), len(second.singular))
    s1 = torch.zeros(size, dtype=torch.float64)
    s2 = torch.zeros(size, dtype=torch.float64)
    s1[: len(first.singular)] = first.singular / first.singular.norm().clamp_min(1e-12)
    s2[: len(second.singular)] = second.singular / second.singular.norm().clamp_min(1e-12)
    spectral = float(torch.dot(s1, s2))
    return float((left * right + spectral) / 2.0)


def scale_features(component: Component | None) -> np.ndarray:
    if component is None or component.norm == 0:
        return np.zeros(3, dtype=float)
    return np.array(
        [
            np.log10(component.norm / max(component.base_norm, 1e-12) + 1e-12),
            np.log1p(component.stable_rank),
            np.log1p(component.effective_rank),
        ],
        dtype=float,
    )


def scale_similarity(
    first: Component | None, second: Component | None, lengthscale: float = 1.0
) -> float:
    if first is None or second is None:
        return 0.0
    distance = np.sum((scale_features(first) - scale_features(second)) ** 2)
    return float(np.exp(-0.5 * distance / lengthscale**2))


def _gram(adapters, module: str, function) -> np.ndarray:
    count = len(adapters)
    matrix = np.zeros((count, count), dtype=float)
    for i in range(count):
        for j in range(i, count):
            value = function(adapters[i].get(module), adapters[j].get(module))
            matrix[i, j] = matrix[j, i] = value
    return matrix


def feature_row(components: dict[str, Component]) -> dict[str, float]:
    rows = []
    output: dict[str, float] = {"component_count": float(len(components))}
    for name, component in components.items():
        values = {
            "log_norm_ratio": scale_features(component)[0],
            "stable_rank": component.stable_rank,
            "effective_rank": component.effective_rank,
            "top_singular_fraction": float(
                component.singular.max() / component.singular.sum().clamp_min(1e-12)
            ),
        }
        rows.append(values)
        safe = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
        output.update({f"{safe}__{key}": float(value) for key, value in values.items()})
    for key in ["log_norm_ratio", "stable_rank", "effective_rank", "top_singular_fraction"]:
        values = np.array([row[key] for row in rows], dtype=float)
        output[f"mean_{key}"] = float(values.mean()) if len(values) else 0.0
        output[f"std_{key}"] = float(values.std()) if len(values) else 0.0
        output[f"max_{key}"] = float(values.max()) if len(values) else 0.0
    return output


def build_kernel_bundle(results_csv: str | Path, output: str | Path) -> dict[str, object]:
    results = pd.read_csv(results_csv)
    if "adapter_path" not in results:
        raise KeyError("Results table must contain adapter_path")
    adapters = [load_components(path) for path in results.adapter_path]
    modules = sorted(set().union(*(set(adapter) for adapter in adapters)))
    bundle: dict[str, np.ndarray] = {}
    for index, module in enumerate(modules):
        bundle[f"direction__{index}"] = _gram(adapters, module, directional_similarity)
        bundle[f"subspace__{index}"] = _gram(adapters, module, subspace_similarity)
        bundle[f"scale__{index}"] = _gram(adapters, module, scale_similarity)
    feature_frame = pd.DataFrame([feature_row(adapter) for adapter in adapters]).fillna(0.0)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **bundle)
    feature_frame.insert(0, "run_id", results.run_id.values)
    feature_frame.to_csv(output.with_suffix(".features.csv"), index=False)
    with output.with_suffix(".meta.json").open("w", encoding="utf-8") as handle:
        json.dump({"modules": modules, "run_ids": results.run_id.tolist()}, handle, indent=2)
        handle.write("\n")
    return {"n_adapters": len(adapters), "n_components": len(modules), "modules": modules}


def load_kernel_bundle(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    path = Path(path)
    with np.load(path) as payload:
        kernels = {key: payload[key] for key in payload.files}
    with path.with_suffix(".meta.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return kernels, metadata


def combine_kernels(
    kernels: dict[str, np.ndarray],
    beta: tuple[float, float, float] = (1.0, 1.0, 1.0),
    include_modules: set[int] | None = None,
) -> np.ndarray:
    prefixes = ("direction", "subspace", "scale")
    size = next(iter(kernels.values())).shape[0]
    combined = np.zeros((size, size), dtype=float)
    used = 0
    for key, matrix in kernels.items():
        prefix, index_text = key.split("__")
        index = int(index_text)
        if include_modules is not None and index not in include_modules:
            continue
        combined += beta[prefixes.index(prefix)] * matrix
        used += 1
    if not used:
        raise ValueError("No kernel components selected")
    diagonal = np.sqrt(np.clip(np.diag(combined), 1e-12, None))
    combined = combined / diagonal[:, None] / diagonal[None, :]
    return (combined + combined.T) / 2.0
