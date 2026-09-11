from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from torch.utils.data import Dataset

from .utils import stable_seed

SPLIT_NAMES = ("base_train", "adapter_train", "val", "test")


@dataclass
class SpectrumTable:
    flux: np.ndarray
    wavelength: np.ndarray
    feh: np.ndarray
    snr: np.ndarray
    object_id: np.ndarray
    split: np.ndarray
    survey: np.ndarray


def read_h5(path: str | Path) -> SpectrumTable:
    with h5py.File(path, "r") as handle:
        required = {"flux", "wavelength", "feh", "snr", "object_id", "split", "survey"}
        missing = required - set(handle.keys())
        if missing:
            raise KeyError(f"Missing HDF5 datasets: {sorted(missing)}")
        return SpectrumTable(**{key: handle[key][...] for key in required})


def write_h5(table: SpectrumTable, path: str | Path, attrs: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text_dtype = h5py.string_dtype("utf-8")
    with h5py.File(path, "w") as handle:
        handle.create_dataset(
            "flux", data=np.asarray(table.flux, dtype=np.float32), compression="gzip"
        )
        handle.create_dataset("wavelength", data=np.asarray(table.wavelength, dtype=np.float32))
        handle.create_dataset("feh", data=np.asarray(table.feh, dtype=np.float32))
        handle.create_dataset("snr", data=np.asarray(table.snr, dtype=np.float32))
        handle.create_dataset("object_id", data=np.asarray(table.object_id, dtype=text_dtype))
        handle.create_dataset("split", data=np.asarray(table.split, dtype=text_dtype))
        handle.create_dataset("survey", data=np.asarray(table.survey, dtype=text_dtype))
        for key, value in (attrs or {}).items():
            handle.attrs[key] = value


def stratified_splits(
    feh: np.ndarray,
    fractions: tuple[float, float, float, float] = (0.40, 0.30, 0.10, 0.20),
    seed: int = 13,
) -> np.ndarray:
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("Split fractions must sum to one")
    feh = np.asarray(feh)
    finite = np.isfinite(feh)
    if not finite.all():
        raise ValueError("[Fe/H] values must be finite before splitting")
    edges = np.unique(np.quantile(feh, np.linspace(0, 1, 11)))
    bins = np.digitize(feh, edges[1:-1])
    rng = np.random.default_rng(seed)
    split = np.empty(len(feh), dtype="U16")
    cumulative = np.cumsum(fractions)
    for value in np.unique(bins):
        idx = np.flatnonzero(bins == value)
        rng.shuffle(idx)
        cuts = [round(len(idx) * fraction) for fraction in cumulative[:-1]]
        for name, members in zip(SPLIT_NAMES, np.split(idx, cuts)):
            split[members] = name
    return split


class SpectrumDataset(Dataset):
    def __init__(
        self,
        table: SpectrumTable,
        split: str,
        mechanism: str = "clean",
        strength: float = 0.0,
        seed: int = 0,
        metal_poor_threshold: float = -1.0,
    ):
        base_indices = np.flatnonzero(_decode(table.split) == split)
        self.table = table
        self.mechanism = mechanism
        self.strength = float(strength)
        self.seed = int(seed)
        self.metal_poor_threshold = float(metal_poor_threshold)
        self.indices = self._select(base_indices)

    def _select(self, indices: np.ndarray) -> np.ndarray:
        if self.mechanism == "population_imbalance":
            rng = np.random.default_rng(stable_seed(self.seed, "population"))
            feh = self.table.feh[indices]
            minority = indices[feh < self.metal_poor_threshold]
            majority = indices[feh >= self.metal_poor_threshold]
            keep_fraction = float(np.clip(1.0 - self.strength, 0.02, 1.0))
            count = max(1, round(len(minority) * keep_fraction)) if len(minority) else 0
            selected = np.concatenate([majority, rng.choice(minority, count, replace=False)])
            rng.shuffle(selected)
            return selected
        if self.mechanism == "snr_selection":
            cutoff = np.quantile(self.table.snr[indices], np.clip(self.strength, 0.0, 0.9))
            return indices[self.table.snr[indices] >= cutoff]
        return indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor | str]:
        idx = int(self.indices[item])
        flux = self.table.flux[idx].astype(np.float32, copy=True)
        feh = float(self.table.feh[idx])
        rng = np.random.default_rng(
            stable_seed(self.seed, self.table.object_id[idx], self.mechanism)
        )
        flux, feh = apply_mechanism(
            flux,
            self.table.wavelength,
            feh,
            float(self.table.snr[idx]),
            self.mechanism,
            self.strength,
            rng,
            self.metal_poor_threshold,
        )
        return {
            "flux": torch.from_numpy(np.ascontiguousarray(flux)),
            "feh": torch.tensor(feh, dtype=torch.float32),
            "snr": torch.tensor(float(self.table.snr[idx]), dtype=torch.float32),
            "object_id": str(self.table.object_id[idx]),
            "index": torch.tensor(idx, dtype=torch.int64),
        }


def apply_mechanism(
    flux: np.ndarray,
    wavelength: np.ndarray,
    feh: float,
    snr: float,
    mechanism: str,
    strength: float,
    rng: np.random.Generator,
    metal_poor_threshold: float = -1.0,
) -> tuple[np.ndarray, float]:
    if mechanism in {"clean", "population_imbalance", "snr_selection"}:
        return flux, feh
    if mechanism == "metal_poor_label_offset":
        if feh < metal_poor_threshold:
            feh += strength
    elif mechanism == "global_label_offset":
        feh += strength
    elif mechanism == "resolution_shift":
        flux = gaussian_filter1d(flux, sigma=max(0.0, strength), mode="nearest")
    elif mechanism == "continuum_tilt":
        x = 2 * (wavelength - wavelength.min()) / max(np.ptp(wavelength), 1e-8) - 1
        flux *= 1.0 + strength * x.astype(np.float32)
    elif mechanism == "wavelength_mask":
        center = 5175.0
        half_width = max(1.0, 80.0 * strength)
        mask = np.abs(wavelength - center) <= half_width
        if mask.any():
            flux[mask] = np.median(flux[~mask]) if (~mask).any() else np.median(flux)
    elif mechanism == "noise_injection":
        scale = np.nanmedian(np.abs(flux)) * strength / max(snr, 1.0)
        flux += rng.normal(0.0, scale, size=flux.shape).astype(np.float32)
    else:
        raise ValueError(f"Unknown mechanism {mechanism!r}")
    return flux.astype(np.float32), float(feh)


def _decode(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind == "S":
        return np.char.decode(values, "utf-8")
    return values.astype(str)


def table_from_npz(path: str | Path, survey: str = "unknown", seed: int = 13) -> SpectrumTable:
    payload = np.load(path, allow_pickle=False)
    flux = np.asarray(payload["flux"], dtype=np.float32)
    wavelength = np.asarray(payload["wavelength"], dtype=np.float32)
    feh = np.asarray(payload["feh"], dtype=np.float32)
    snr = np.asarray(payload["snr"], dtype=np.float32) if "snr" in payload else np.ones(len(feh))
    object_id = (
        payload["object_id"].astype(str)
        if "object_id" in payload
        else np.arange(len(feh)).astype(str)
    )
    split = (
        payload["split"].astype(str) if "split" in payload else stratified_splits(feh, seed=seed)
    )
    surveys = payload["survey"].astype(str) if "survey" in payload else np.full(len(feh), survey)
    return SpectrumTable(flux, wavelength, feh, snr, object_id, split, surveys)


def make_synthetic_table(n: int = 800, length: int = 256, seed: int = 7) -> SpectrumTable:
    """Small spectra-like benchmark for installation and scheduler smoke tests."""

    rng = np.random.default_rng(seed)
    wavelength = np.linspace(4000, 5600, length, dtype=np.float32)
    feh = np.clip(rng.normal(-0.45, 0.65, n), -3.0, 0.7).astype(np.float32)
    snr = rng.uniform(20, 100, n).astype(np.float32)
    flux = np.ones((n, length), dtype=np.float32)
    for center, width, coefficient in [
        (4300, 8, 0.10),
        (4861, 10, 0.06),
        (5175, 12, 0.14),
        (5270, 7, 0.08),
    ]:
        line = np.exp(-0.5 * ((wavelength - center) / width) ** 2)
        depth = coefficient * (1.3 + feh[:, None])
        flux -= depth * line[None, :]
    tilt = rng.normal(0, 0.025, (n, 1))
    x = np.linspace(-1, 1, length, dtype=np.float32)
    flux *= 1 + tilt * x
    flux += rng.normal(0, 1 / snr[:, None], flux.shape).astype(np.float32)
    return SpectrumTable(
        flux=flux,
        wavelength=wavelength,
        feh=feh,
        snr=snr,
        object_id=np.array([f"synthetic-{i:05d}" for i in range(n)]),
        split=stratified_splits(feh, seed=seed),
        survey=np.full(n, "synthetic"),
    )


def metadata_frame(table: SpectrumTable) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "object_id": _decode(table.object_id),
            "feh": table.feh,
            "snr": table.snr,
            "split": _decode(table.split),
            "survey": _decode(table.survey),
        }
    )
