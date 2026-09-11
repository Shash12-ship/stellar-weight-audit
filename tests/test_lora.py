import torch
from torch import nn

from astro_lora_risk.lora import LoRAConfig, LoRALinear, compact_svd_from_factors, inject_lora


def test_lora_matches_explicit_delta():
    torch.manual_seed(0)
    base = nn.Linear(5, 3)
    layer = LoRALinear(base, rank=2, alpha=4)
    layer.lora_B.data.normal_()
    x = torch.randn(7, 5)
    expected = torch.nn.functional.linear(x, base.weight + layer.effective_delta(), base.bias)
    assert torch.allclose(layer(x), expected, atol=1e-6)


def test_compact_svd_reconstructs_update():
    torch.manual_seed(1)
    a = torch.randn(3, 8, dtype=torch.float64)
    b = torch.randn(6, 3, dtype=torch.float64)
    left, singular, right = compact_svd_from_factors(a, b, 2.0)
    reconstructed = (left * singular) @ right.T
    assert torch.allclose(reconstructed, 2.0 * b @ a, atol=1e-9)


def test_injection_names_are_specclip_shaped():
    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4)
            self.kv_proj = nn.Linear(4, 8)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = Attention()

    model = Model()
    names = inject_lora(model, LoRAConfig(targets=(r"(?:^|\.)attention\.(q_proj|kv_proj)$",)))
    assert names == ["attention.q_proj", "attention.kv_proj"]
