import torch
from torch import nn

from astro_lora_risk.model import MetallicityModel


class ChannelEncoder(nn.Module):
    def forward(self, flux):
        assert flux.ndim == 3 and flux.shape[-1] == 1
        return {"embedding": flux.expand(-1, -1, 4)}


def test_specclip_channel_dimension_is_added():
    model = MetallicityModel(ChannelEncoder(), width=4, head_hidden=8, add_channel_dimension=True)
    mean, log_variance = model(torch.randn(3, 16))
    assert mean.shape == log_variance.shape == (3,)
