from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def stable_seed(*values: object) -> int:
    digest = hashlib.sha256("::".join(map(str, values)).encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**32 - 1)


def device_from_arg(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def resolve_project_path(path: str | Path) -> Path:
    return Path(os.path.expandvars(str(path))).expanduser().resolve()
