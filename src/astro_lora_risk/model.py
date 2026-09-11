from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class TinyAttention(nn.Module):
    """SpecCLIP-shaped attention used only by the synthetic smoke test."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.q_proj = nn.Linear(width, width)
        self.kv_proj = nn.Linear(width, 2 * width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        head_width = width // self.heads
        q = self.q_proj(x).view(batch, length, self.heads, head_width).transpose(1, 2)
        k, v = self.kv_proj(x).chunk(2, dim=-1)
        k = k.view(batch, length, self.heads, head_width).transpose(1, 2)
        v = v.view(batch, length, self.heads, head_width).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        return self.out_proj(attended)


class TinyBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = TinyAttention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TinySpectralEncoder(nn.Module):
    def __init__(self, width: int = 48, depth: int = 3, heads: int = 4, patch_size: int = 8):
        super().__init__()
        self.width = width
        self.patch_size = patch_size
        self.data_embed = nn.Linear(patch_size, width)
        self.blocks = nn.ModuleList([TinyBlock(width, heads) for _ in range(depth)])
        self.final_layernorm = nn.LayerNorm(width)

    def forward(self, flux: torch.Tensor) -> dict[str, torch.Tensor]:
        flux = (flux - flux.mean(1, keepdim=True)) / flux.std(1, keepdim=True).clamp_min(1e-5)
        usable = (flux.shape[1] // self.patch_size) * self.patch_size
        x = flux[:, :usable].reshape(flux.shape[0], -1, self.patch_size)
        x = self.data_embed(x)
        for block in self.blocks:
            x = block(x)
        return {"embedding": self.final_layernorm(x)}


class GaussianMetallicityHead(nn.Module):
    def __init__(self, width: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.network(embedding)
        mean = output[:, 0]
        log_variance = output[:, 1].clamp(-8.0, 5.0)
        return mean, log_variance


class MetallicityModel(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        width: int,
        head_hidden: int = 256,
        add_channel_dimension: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.head = GaussianMetallicityHead(width, head_hidden)
        self.add_channel_dimension = add_channel_dimension

    def forward(self, flux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.add_channel_dimension and flux.ndim == 2:
            flux = flux.unsqueeze(-1)
        output = self.encoder(flux)
        tokens = output["embedding"] if isinstance(output, dict) else output
        if tokens.ndim == 3:
            # Token zero in SpecCLIP stores the spectrum-scale statistic.
            pooled = tokens[:, 1:].mean(1) if tokens.shape[1] > 1 else tokens.mean(1)
        elif tokens.ndim == 2:
            pooled = tokens
        else:
            raise ValueError(f"Unexpected encoder output shape {tuple(tokens.shape)}")
        return self.head(pooled)


def load_specclip_encoder(repo: str | Path, checkpoint: str | Path) -> tuple[nn.Module, int]:
    repo = Path(repo).resolve()
    if not (repo / "specclip").is_dir():
        raise FileNotFoundError(
            f"{repo} does not contain the SpecCLIP package. Run astro-risk download-specclip first."
        )
    sys.path.insert(0, str(repo))
    try:
        module = importlib.import_module("specclip.models.specformer_control")
        klass = module.SpecFormerControl20_wstd
        encoder = klass.load_from_checkpoint(str(checkpoint), map_location="cpu")
    finally:
        if sys.path and sys.path[0] == str(repo):
            sys.path.pop(0)
    width = int(encoder.hparams.embed_dim)
    return encoder, width


def build_model(config: dict) -> MetallicityModel:
    kind = config.get("kind", "specclip")
    if kind == "specclip":
        encoder, width = load_specclip_encoder(config["repo"], config["checkpoint"])
        add_channel_dimension = True
    elif kind == "tiny":
        width = int(config.get("width", 48))
        encoder = TinySpectralEncoder(
            width=width,
            depth=int(config.get("depth", 3)),
            heads=int(config.get("heads", 4)),
            patch_size=int(config.get("patch_size", 8)),
        )
        add_channel_dimension = False
    else:
        raise ValueError(f"Unknown model kind {kind!r}")
    return MetallicityModel(
        encoder,
        width,
        int(config.get("head_hidden", 256)),
        add_channel_dimension=add_channel_dimension,
    )


def gaussian_nll(
    mean: torch.Tensor, log_variance: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    return 0.5 * (log_variance + (target - mean).square() * torch.exp(-log_variance)).mean()


def initialize_head_bias(model: MetallicityModel, mean: float, variance: float) -> None:
    last = model.head.network[-1]
    if not isinstance(last, nn.Linear):
        return
    with torch.no_grad():
        last.bias[0] = float(mean)
        last.bias[1] = math.log(max(float(variance), 1e-4))
