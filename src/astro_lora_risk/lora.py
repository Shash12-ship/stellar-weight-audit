from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 4
    alpha: float = 8.0
    dropout: float = 0.0
    targets: tuple[str, ...] = (r"(?:^|\.)attention\.(q_proj|kv_proj|out_proj)$",)


class LoRALinear(nn.Module):
    """A factorization-invariant LoRA wrapper around a frozen Linear layer."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.adapter_scale = 1.0
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        for parameter in self.base.parameters():
            parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return self.base(x) + self.adapter_scale * self.scale * update

    def effective_delta(self) -> torch.Tensor:
        return self.adapter_scale * self.scale * (self.lora_B @ self.lora_A)

    def factors(self) -> tuple[torch.Tensor, torch.Tensor, float]:
        return self.lora_A, self.lora_B, self.adapter_scale * self.scale


def freeze_module(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False


def inject_lora(model: nn.Module, config: LoRAConfig) -> list[str]:
    patterns = [re.compile(pattern) for pattern in config.targets]
    replacements: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(pattern.search(name) for pattern in patterns):
            replacements.append((name, module))
    if not replacements:
        available = [
            name for name, module in model.named_modules() if isinstance(module, nn.Linear)
        ]
        raise ValueError(
            "No Linear layers matched LoRA targets. "
            f"Patterns={config.targets}; first available names={available[:20]}"
        )
    for name, base in replacements:
        parent, leaf = _parent_and_leaf(model, name)
        setattr(parent, leaf, LoRALinear(base, config.rank, config.alpha, config.dropout))
    return [name for name, _ in replacements]


def _parent_and_leaf(model: nn.Module, path: str) -> tuple[nn.Module, str]:
    parts = path.split(".")
    parent = model
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    return parent, parts[-1]


def iter_lora(model: nn.Module) -> Iterable[tuple[str, LoRALinear]]:
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def adapter_state(model: nn.Module) -> dict[str, object]:
    modules: dict[str, dict[str, object]] = {}
    for name, module in iter_lora(model):
        modules[name] = {
            "lora_A": module.lora_A.detach().cpu(),
            "lora_B": module.lora_B.detach().cpu(),
            "rank": module.rank,
            "alpha": module.alpha,
            "adapter_scale": module.adapter_scale,
            "base_shape": tuple(module.base.weight.shape),
            "base_norm": float(torch.linalg.vector_norm(module.base.weight.detach().float()).cpu()),
        }
    return {"format_version": 1, "modules": modules}


def save_adapter(model: nn.Module, path: str | Path, metadata: dict | None = None) -> None:
    payload = adapter_state(model)
    payload["metadata"] = metadata or {}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_adapter(model: nn.Module, path: str | Path, strict: bool = True) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    current = dict(iter_lora(model))
    saved = payload["modules"]
    missing = sorted(set(saved) - set(current))
    extra = sorted(set(current) - set(saved))
    if strict and (missing or extra):
        raise KeyError(f"Adapter/module mismatch: missing={missing}, extra={extra}")
    with torch.no_grad():
        for name in set(saved) & set(current):
            source, target = saved[name], current[name]
            target.lora_A.copy_(source["lora_A"])
            target.lora_B.copy_(source["lora_B"])
            target.adapter_scale = float(source.get("adapter_scale", 1.0))
    return dict(payload.get("metadata", {}))


def compact_svd_from_factors(
    a: torch.Tensor, b: torch.Tensor, scale: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the thin SVD of scale * B @ A without forming the large matrix."""

    qb, rb = torch.linalg.qr(b, mode="reduced")
    qa, ra = torch.linalg.qr(a.T, mode="reduced")
    middle = float(scale) * (rb @ ra.T)
    u_small, singular, vh_small = torch.linalg.svd(middle, full_matrices=False)
    return qb @ u_small, singular, qa @ vh_small.T


def refactor_delta(
    delta: torch.Tensor, rank: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Best rank-r factors A,B satisfying scale * B@A ~= delta."""

    u, singular, vh = torch.linalg.svd(delta, full_matrices=False)
    keep = min(rank, singular.numel())
    root = torch.sqrt(singular[:keep].clamp_min(0) / max(abs(scale), 1e-12))
    b = u[:, :keep] * root.unsqueeze(0)
    a = root.unsqueeze(1) * vh[:keep, :]
    if keep < rank:
        b = F.pad(b, (0, rank - keep))
        a = F.pad(a, (0, 0, 0, rank - keep))
    if scale < 0:
        b = -b
    return a, b


def lora_config_dict(config: LoRAConfig) -> dict:
    value = asdict(config)
    value["targets"] = list(value["targets"])
    return value
