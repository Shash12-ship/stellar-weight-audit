import numpy as np
from torch import nn

from astro_lora_risk.features import combine_kernels, directional_similarity, load_components
from astro_lora_risk.lora import LoRALinear, save_adapter


def test_direction_is_factorization_invariant(tmp_path):
    first = LoRALinear(nn.Linear(4, 3), 2, 4)
    first.lora_B.data.normal_()
    model_one = nn.Sequential(first)
    path_one = tmp_path / "one.pt"
    save_adapter(model_one, path_one)
    second = LoRALinear(nn.Linear(4, 3), 2, 4)
    second.lora_A.data.copy_(2 * first.lora_A.data)
    second.lora_B.data.copy_(0.5 * first.lora_B.data)
    model_two = nn.Sequential(second)
    path_two = tmp_path / "two.pt"
    save_adapter(model_two, path_two)
    one = load_components(path_one)["0"]
    two = load_components(path_two)["0"]
    assert np.isclose(directional_similarity(one, two), 1.0)


def test_combined_kernel_is_symmetric_with_unit_diagonal():
    kernels = {
        "direction__0": np.eye(3),
        "subspace__0": np.eye(3),
        "scale__0": np.eye(3),
    }
    combined = combine_kernels(kernels)
    assert np.allclose(combined, combined.T)
    assert np.allclose(np.diag(combined), 1.0)
