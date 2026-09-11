from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .data import SpectrumTable, stratified_splits, table_from_npz, write_h5


def convert_npz(input_path: str | Path, output_path: str | Path, survey: str, seed: int) -> None:
    write_h5(
        table_from_npz(input_path, survey=survey, seed=seed),
        output_path,
        {"source": str(input_path)},
    )


def prepare_sparcl(
    catalog_csv: str | Path,
    output_path: str | Path,
    id_column: str | None = None,
    feh_column: str = "feh",
    wavelength_min: float = 4000.0,
    wavelength_max: float = 5600.0,
    wavelength_step: float = 1.0,
    batch_size: int = 500,
    seed: int = 13,
) -> dict[str, int]:
    """Retrieve matched DESI spectra and place them on a fixed SpecCLIP-compatible grid."""

    try:
        from sparcl.client import SparclClient
    except ImportError as error:
        raise RuntimeError("Install the data extra: pip install -e '.[data]'") from error
    catalog = pd.read_csv(catalog_csv)
    if feh_column not in catalog:
        raise KeyError(f"Catalog needs a {feh_column!r} column")
    if id_column is None:
        id_column = (
            "sparcl_id" if "sparcl_id" in catalog else "specid" if "specid" in catalog else None
        )
    if id_column not in {"sparcl_id", "specid"}:
        raise KeyError("Supply --id-column sparcl_id or --id-column specid")
    catalog = catalog[catalog[feh_column].notna() & catalog[id_column].notna()].copy()
    catalog[id_column] = catalog[id_column].astype(str)
    catalog = catalog.drop_duplicates(id_column, keep="first").set_index(id_column)
    grid = np.arange(
        wavelength_min, wavelength_max + wavelength_step / 2, wavelength_step, dtype=np.float32
    )
    client = SparclClient(
        announcement=False,
        connect_timeout=10.0,
        read_timeout=5400,
    )
    ids = catalog.index.tolist()
    spectra, labels, snrs, object_ids, surveys, given_splits = [], [], [], [], [], []
    skipped = 0
    for start in tqdm(range(0, len(ids), batch_size), desc="SPARCL batches"):
        batch = ids[start : start + batch_size]
        include = [id_column, "flux", "wavelength", "ivar", "survey"]
        last_error: Exception | None = None

        for attempt in range(1, 11):
            try:
                if id_column == "sparcl_id":
                    retrieved = client.retrieve(
                        uuid_list=batch,
                        include=include,
                        dataset_list=["DESI-DR1"],
                        limit=len(batch),
                    )
                else:
                    numeric_batch = [
                        int(value) if value.isdigit() else value
                        for value in batch
                    ]
                    retrieved = client.retrieve_by_specid(
                        specid_list=numeric_batch,
                        include=include,
                        dataset_list=["DESI-DR1"],
                        limit=len(batch),
                    )
                break

            except Exception as error:
                last_error = error

                if attempt == 10:
                    raise RuntimeError(
                        f"SPARCL batch starting at row {start} "
                        f"failed after {attempt} attempts"
                    ) from error

                delay = min(90.0, 2.0**attempt)

                tqdm.write(
                    f"SPARCL batch {start // batch_size + 1} failed "
                    f"(attempt {attempt}/10: {type(error).__name__}); "
                    f"retrying in {delay:.0f}s"
                )

                time.sleep(delay)

                client = SparclClient(
                    announcement=False,
                    connect_timeout=10.0,
                    read_timeout=5400,
                )

        else:
            raise RuntimeError(
                "SPARCL retry loop ended unexpectedly"
            ) from last_error
        for record in retrieved.records:
            identifier = str(_field(record, id_column))
            if identifier not in catalog.index:
                skipped += 1
                continue
            flux = np.asarray(_field(record, "flux"), dtype=float)
            wavelength = np.asarray(_field(record, "wavelength"), dtype=float)
            ivar = np.asarray(_field(record, "ivar"), dtype=float)
            good = np.isfinite(flux) & np.isfinite(wavelength) & np.isfinite(ivar) & (ivar > 0)
            if good.sum() < 20:
                skipped += 1
                continue
            order = np.argsort(wavelength[good])
            wave_good = wavelength[good][order]
            flux_good = flux[good][order]
            if wave_good.min() > wavelength_min or wave_good.max() < wavelength_max:
                skipped += 1
                continue
            interpolated = np.interp(grid, wave_good, flux_good).astype(np.float32)
            row = catalog.loc[identifier]
            estimated_snr = np.nanmedian(np.abs(flux[good]) * np.sqrt(ivar[good]))
            spectra.append(interpolated)
            labels.append(float(row[feh_column]))
            snrs.append(
                float(row["snr"]) if "snr" in row and np.isfinite(row["snr"]) else estimated_snr
            )
            object_ids.append(identifier)
            surveys.append(str(_field(record, "survey", "DESI")))
            given_splits.append(
                str(row["split"]) if "split" in row and pd.notna(row["split"]) else ""
            )
    if not spectra:
        raise RuntimeError("No usable spectra were retrieved; check IDs and wavelength coverage")
    labels_array = np.asarray(labels, dtype=np.float32)
    if all(value in {"base_train", "adapter_train", "val", "test"} for value in given_splits):
        splits = np.asarray(given_splits)
    else:
        splits = stratified_splits(labels_array, seed=seed)
    table = SpectrumTable(
        flux=np.stack(spectra),
        wavelength=grid,
        feh=labels_array,
        snr=np.asarray(snrs, dtype=np.float32),
        object_id=np.asarray(object_ids),
        split=splits,
        survey=np.asarray(surveys),
    )
    write_h5(
        table,
        output_path,
        {
            "catalog": str(catalog_csv),
            "wavelength_unit": "Angstrom",
            "flux_processing": "linear interpolation; SpecCLIP normalizes internally",
        },
    )
    return {
        "catalog_rows": len(catalog),
        "saved_spectra": len(table.feh),
        "skipped_records": skipped,
    }


def _field(record, key: str, default=None):
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)
