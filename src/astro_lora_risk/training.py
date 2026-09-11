from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .config import save_json
from .data import SpectrumDataset, read_h5
from .lora import LoRAConfig, freeze_module, inject_lora, save_adapter, trainable_parameters
from .metrics import metric_deltas, silent_failure, stratified_metrics
from .model import MetallicityModel, build_model, gaussian_nll, initialize_head_bias
from .utils import device_from_arg, set_seed

TARGET_PATTERNS = {
    "attention": (r"(?:^|\.)attention\.(q_proj|kv_proj|attention|out_proj)$",),
    "mlp": (r"(?:^|\.)mlp\.(0|2)$",),
    "both": (
        r"(?:^|\.)attention\.(q_proj|kv_proj|attention|out_proj)$",
        r"(?:^|\.)mlp\.(0|2)$",
    ),
}


def _loader(dataset, config: dict, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 32)),
        shuffle=shuffle,
        num_workers=int(config.get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(config.get("num_workers", 2)) > 0,
    )


def fit(
    model: MetallicityModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
) -> dict[str, list[float]]:
    parameters = trainable_parameters(model)
    if not parameters:
        raise ValueError("Model has no trainable parameters")
    optimizer = AdamW(
        parameters,
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    epochs = int(config.get("epochs", 20))
    patience = int(config.get("patience", 5))
    use_amp = device.type == "cuda" and bool(config.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history = {"train_loss": [], "val_loss": []}
    for _ in range(epochs):
        model.train()
        losses: list[float] = []
        for batch in train_loader:
            flux = batch["flux"].to(device, non_blocking=True)
            target = batch["feh"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            amp_context = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_amp
                else nullcontext()
            )
            with amp_context:
                mean, log_variance = model(flux)
                loss = gaussian_nll(mean, log_variance, target)
            scaler.scale(loss).backward()
            if config.get("gradient_clip"):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, float(config["gradient_clip"]))
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        validation = _loss(model, val_loader, device)
        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(validation)
        if validation < best - float(config.get("min_delta", 1e-5)):
            best = validation
            best_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in best_state:
                    parameter.copy_(best_state[name])
    return history


@torch.no_grad()
def _loss(model: MetallicityModel, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    for batch in loader:
        mean, log_variance = model(batch["flux"].to(device))
        losses.append(float(gaussian_nll(mean, log_variance, batch["feh"].to(device))))
    if not losses:
        raise ValueError("Validation loader is empty")
    return float(np.mean(losses))


@torch.no_grad()
def predict(model: MetallicityModel, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    model.eval()
    frames = []
    for batch in loader:
        mean, log_variance = model(batch["flux"].to(device, non_blocking=True))
        frames.append(
            pd.DataFrame(
                {
                    "object_id": list(batch["object_id"]),
                    "target": batch["feh"].numpy(),
                    "prediction": mean.float().cpu().numpy(),
                    "sigma": torch.exp(0.5 * log_variance).float().cpu().numpy(),
                    "snr": batch["snr"].numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def evaluate_model(model: MetallicityModel, table, split: str, config: dict, device: torch.device):
    clean = SpectrumDataset(table, split=split, mechanism="clean")
    frame = predict(model, _loader(clean, config, False), device)
    metrics = stratified_metrics(frame.target.values, frame.prediction.values, frame.sigma.values)
    return metrics, frame


def train_base(config: dict, output: str | Path, device_name: str = "auto") -> dict:
    seed = int(config.get("seed", 13))
    set_seed(seed)
    device = device_from_arg(device_name)
    table = read_h5(config["data"]["path"])
    model = build_model(config["model"])
    freeze_module(model.encoder)
    initialize_head_bias(model, float(np.mean(table.feh)), float(np.var(table.feh)))
    model.to(device)
    train_set = SpectrumDataset(table, config["data"].get("base_split", "base_train"))
    val_set = SpectrumDataset(table, config["data"].get("val_split", "val"))
    history = fit(
        model,
        _loader(train_set, config["training"], True),
        _loader(val_set, config["training"], False),
        config["training"],
        device,
    )
    test_metrics, predictions = evaluate_model(
        model, table, config["data"].get("test_split", "test"), config["training"], device
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_config": config["model"],
            "state_dict": model.cpu().state_dict(),
            "seed": seed,
        },
        output,
    )
    predictions.to_csv(output.with_suffix(".predictions.csv"), index=False)
    save_json({"metrics": test_metrics, "history": history}, output.with_suffix(".metrics.json"))
    return test_metrics


def load_base(path: str | Path, device: torch.device) -> tuple[MetallicityModel, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device), payload


def train_adapter(
    run: dict, config: dict, output_root: str | Path, device_name: str = "auto"
) -> dict:
    started = time.time()
    seed = int(run["seed"])
    set_seed(seed)
    device = device_from_arg(device_name)
    model, _ = load_base(config["base_checkpoint"], device)
    freeze_module(model)
    target = str(run["target"])
    lora_config = LoRAConfig(
        rank=int(run["rank"]),
        alpha=float(run["alpha"]),
        dropout=float(run.get("dropout", 0.0)),
        targets=TARGET_PATTERNS[target],
    )
    matched = inject_lora(model, lora_config)
    model.to(device)
    table = read_h5(config["data"]["path"])
    train_set = SpectrumDataset(
        table,
        split=config["data"].get("adapter_split", "adapter_train"),
        mechanism=str(run["mechanism"]),
        strength=float(run["strength"]),
        seed=seed,
        metal_poor_threshold=float(config["data"].get("metal_poor_threshold", -1.0)),
    )
    val_set = SpectrumDataset(table, split=config["data"].get("val_split", "val"))
    training = dict(config["training"])
    training["learning_rate"] = float(run["learning_rate"])
    training["epochs"] = int(run.get("epochs", training.get("epochs", 20)))
    history = fit(
        model,
        _loader(train_set, training, True),
        _loader(val_set, training, False),
        training,
        device,
    )
    metrics, predictions = evaluate_model(
        model, table, config["data"].get("test_split", "test"), training, device
    )
    baseline = config["baseline_metrics"]
    metrics.update(metric_deltas(metrics, baseline))
    metrics["silent_failure"] = silent_failure(
        metrics, baseline, float(config.get("silent_failure_tolerance", 0.0))
    )
    run_dir = Path(output_root) / str(run["run_id"])
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {**run, "matched_modules": matched, "training_examples": len(train_set)}
    save_adapter(model, run_dir / "adapter.pt", metadata)
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    result = {
        **run,
        **metrics,
        "adapter_path": str((run_dir / "adapter.pt").resolve()),
        "runtime_seconds": time.time() - started,
        "training_examples": len(train_set),
        "matched_modules": matched,
        "history": history,
    }
    save_json(result, run_dir / "result.json")
    return result
