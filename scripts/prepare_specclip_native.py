from pathlib import Path
import os

import h5py
import numpy as np
from scipy.signal import medfilt, savgol_filter

SOURCE = Path("data/desi_apogee.h5")
OUTPUT = Path("data/desi_apogee_specclip.h5")
TEMP = Path("data/desi_apogee_specclip.h5.tmp")
BATCH_SIZE = 256


def vacuum_to_air(wavelength_vac):
    s = 1.0e4 / wavelength_vac
    refractive_index = (
        1.0
        + 0.0000834254
        + 0.02406147 / (130.0 - s**2)
        + 0.00015998 / (38.9 - s**2)
    )
    return wavelength_vac / refractive_index


def continuum_batch(wavelength, flux):
    """Vectorized blue-arm implementation of SpecCLIP's GASPP continuum."""

    filtered = medfilt(
        np.asarray(flux, dtype=np.float64),
        kernel_size=(1, 7),
    )

    x = 2.0 * (wavelength - wavelength.min()) / np.ptp(wavelength) - 1.0
    design = np.vander(x, 6, increasing=True)
    pseudo_inverse = np.linalg.pinv(design)

    def polynomial_fit(values):
        return (design @ (pseudo_inverse @ values.T)).T

    smooth = savgol_filter(
        filtered,
        window_length=3,
        polyorder=2,
        axis=1,
        mode="nearest",
    )
    initial_fit = polynomial_fit(smooth)
    repair_rows = np.flatnonzero(
        wavelength[np.argmax(initial_fit, axis=1)] < 4500.0
    )

    for lower, upper in (
        (4030.0, 4160.0),
        (4270.0, 4410.0),
        (4800.0, 4940.0),
    ):
        middle = np.flatnonzero(
            (wavelength >= lower) & (wavelength <= upper)
        )
        left = (
            (wavelength >= lower - 10.0)
            & (wavelength <= lower + 10.0)
        )
        right = (
            (wavelength >= upper - 10.0)
            & (wavelength <= upper + 10.0)
        )

        left_flux = filtered[:, left].max(axis=1)
        right_flux = filtered[:, right].max(axis=1)
        fraction = (wavelength[middle] - lower) / (upper - lower)

        replacement = (
            left_flux[:, None]
            + (right_flux - left_flux)[:, None] * fraction[None, :]
        )

        if repair_rows.size:
            filtered[np.ix_(repair_rows, middle)] = replacement[repair_rows]

    envelope = filtered.copy()
    for _ in range(10):
        envelope = np.maximum(polynomial_fit(envelope), envelope)

    continuum = polynomial_fit(envelope)
    bad = (~np.isfinite(continuum)) | (continuum <= 0.0)
    continuum[bad] = 1.0
    return continuum


if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)

if TEMP.exists():
    TEMP.unlink()

# Exact grid used by the released SpecCLIP LRS downstream code.
native_log_wavelength = 3.602 + 1.0e-4 * np.arange(1462)
native_wavelength = 10.0**native_log_wavelength

with h5py.File(SOURCE, "r") as source:
    source_wavelength_vacuum = source["wavelength"][:].astype(np.float64)
    source_wavelength_air = vacuum_to_air(source_wavelength_vacuum)
    number_spectra = source["flux"].shape[0]

    with h5py.File(TEMP, "w") as output:
        for name in source.keys():
            if name not in {"flux", "wavelength"}:
                source.copy(name, output)

        output.create_dataset(
            "wavelength",
            data=native_wavelength.astype(np.float32),
        )
        output_flux = output.create_dataset(
            "flux",
            shape=(number_spectra, len(native_wavelength)),
            dtype=np.float32,
            chunks=(min(BATCH_SIZE, number_spectra), len(native_wavelength)),
            compression="gzip",
            shuffle=True,
        )

        for key, value in source.attrs.items():
            output.attrs[key] = value

        output.attrs["source_h5"] = str(SOURCE)
        output.attrs["source_wavelength_frame"] = "vacuum"
        output.attrs["wavelength_frame"] = "air"
        output.attrs["specclip_grid"] = (
            "log10(lambda/Angstrom)=3.602+1e-4*i; i=0..1461"
        )
        output.attrs["continuum_normalization"] = (
            "SpecCLIP GASPP blue-arm continuum"
        )

        for start in range(0, number_spectra, BATCH_SIZE):
            stop = min(start + BATCH_SIZE, number_spectra)
            raw_flux = source["flux"][start:stop].astype(np.float64)

            continuum = continuum_batch(source_wavelength_air, raw_flux)
            normalized_flux = raw_flux / continuum

            resampled = np.stack(
                [
                    np.interp(
                        native_wavelength,
                        source_wavelength_air,
                        spectrum,
                    )
                    for spectrum in normalized_flux
                ]
            ).astype(np.float32)

            if not np.isfinite(resampled).all():
                raise ValueError(
                    f"Non-finite values produced for rows {start}:{stop}"
                )

            output_flux[start:stop] = resampled
            print(f"Processed {stop}/{number_spectra}", flush=True)

os.replace(TEMP, OUTPUT)

with h5py.File(OUTPUT, "r") as handle:
    print("Output:", OUTPUT)
    print("Flux shape:", handle["flux"].shape)
    print(
        "Wavelength:",
        float(handle["wavelength"][0]),
        float(handle["wavelength"][-1]),
    )
