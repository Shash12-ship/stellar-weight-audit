import numpy as np

from astro_lora_risk.data import apply_mechanism, make_synthetic_table


def test_synthetic_splits_cover_every_row():
    table = make_synthetic_table(n=100, length=64, seed=3)
    assert len(table.flux) == 100
    assert set(table.split) == {"base_train", "adapter_train", "val", "test"}


def test_label_offset_only_changes_metal_poor():
    flux = np.ones(10, dtype=np.float32)
    wavelength = np.linspace(4000, 5600, 10)
    rng = np.random.default_rng(0)
    _, poor = apply_mechanism(flux, wavelength, -1.5, 50, "metal_poor_label_offset", 0.3, rng)
    _, rich = apply_mechanism(flux, wavelength, -0.5, 50, "metal_poor_label_offset", 0.3, rng)
    assert np.isclose(poor, -1.2)
    assert np.isclose(rich, -0.5)
