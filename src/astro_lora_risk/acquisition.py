from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

SPECCLIP_REPOSITORY = "https://github.com/Xiaosheng-Zhao/SpecCLIP.git"
SPECCLIP_MODEL_REPOSITORY = "astroshawn/SpecCLIP"
LRS_CHECKPOINT = "encoders/lrs_encoder.ckpt"


def download_specclip(repo_dir: str | Path, checkpoint_dir: str | Path) -> dict[str, str]:
    repo_dir = Path(repo_dir).resolve()
    checkpoint_dir = Path(checkpoint_dir).resolve()
    if not (repo_dir / "specclip").is_dir():
        if repo_dir.exists() and any(repo_dir.iterdir()):
            raise FileExistsError(f"Refusing to replace nonempty {repo_dir}")
        if shutil.which("git") is None:
            raise RuntimeError("git is required to obtain the SpecCLIP source")
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", SPECCLIP_REPOSITORY, str(repo_dir)], check=True
        )
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise RuntimeError("Install huggingface-hub before downloading the checkpoint") from error
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = hf_hub_download(
        repo_id=SPECCLIP_MODEL_REPOSITORY,
        filename=LRS_CHECKPOINT,
        local_dir=checkpoint_dir,
    )
    return {"repo": str(repo_dir), "checkpoint": str(Path(checkpoint).resolve())}


def verify_specclip(repo_dir: str | Path, checkpoint: str | Path) -> None:
    repo_dir, checkpoint = Path(repo_dir), Path(checkpoint)
    required = [
        repo_dir / "specclip" / "models" / "specformer_control.py",
        repo_dir / "specclip" / "modules.py",
        checkpoint,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"SpecCLIP installation is incomplete: {missing}")
