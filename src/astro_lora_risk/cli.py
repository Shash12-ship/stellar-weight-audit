from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .acquisition import download_specclip, verify_specclip
from .config import load_config
from .data import make_synthetic_table, write_h5
from .features import build_kernel_bundle
from .forecasting import component_importance, run_forecasting, select_next_adapters
from .interventions import collect_interventions, run_intervention
from .manifest import collect_results, save_manifest
from .prepare import convert_npz, prepare_sparcl
from .reporting import reliability_atlas
from .training import train_adapter, train_base


def _show(value) -> None:
    if isinstance(value, pd.DataFrame):
        print(value.to_string(index=False))
    else:
        print(json.dumps(value, indent=2, default=str))


def _config(path: str) -> dict:
    return load_config(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="astro-risk", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("download-specclip")
    command.add_argument("--repo", default="external/SpecCLIP")
    command.add_argument("--checkpoint-dir", default="checkpoints/specclip")

    command = commands.add_parser("verify-specclip")
    command.add_argument("--repo", default="external/SpecCLIP")
    command.add_argument("--checkpoint", default="checkpoints/specclip/encoders/lrs_encoder.ckpt")

    command = commands.add_parser("make-synthetic")
    command.add_argument("--output", default="data/synthetic.h5")
    command.add_argument("--samples", type=int, default=800)
    command.add_argument("--length", type=int, default=256)
    command.add_argument("--seed", type=int, default=7)

    command = commands.add_parser("convert-npz")
    command.add_argument("--input", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--survey", default="unknown")
    command.add_argument("--seed", type=int, default=13)

    command = commands.add_parser("prepare-sparcl")
    command.add_argument("--catalog", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--id-column", choices=["sparcl_id", "specid"])
    command.add_argument("--feh-column", default="feh")
    command.add_argument("--wavelength-min", type=float, default=4000)
    command.add_argument("--wavelength-max", type=float, default=5600)
    command.add_argument("--wavelength-step", type=float, default=1.0)
    command.add_argument("--batch-size", type=int, default=500)
    command.add_argument("--seed", type=int, default=13)

    command = commands.add_parser("train-base")
    command.add_argument("--config", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--device", default="auto")

    command = commands.add_parser("make-manifest")
    command.add_argument("--config", required=True)
    command.add_argument("--output", required=True)

    command = commands.add_parser("train-adapter")
    command.add_argument("--config", required=True)
    command.add_argument("--manifest", required=True)
    command.add_argument("--index", type=int, required=True)
    command.add_argument("--output-root", required=True)
    command.add_argument("--device", default="auto")

    command = commands.add_parser("collect")
    command.add_argument("--adapter-root", required=True)
    command.add_argument("--output", required=True)

    command = commands.add_parser("atlas")
    command.add_argument("--results", required=True)
    command.add_argument("--output-dir", required=True)

    command = commands.add_parser("features")
    command.add_argument("--results", required=True)
    command.add_argument("--output", required=True)

    command = commands.add_parser("forecast")
    command.add_argument("--config", required=True)
    command.add_argument("--output-dir", required=True)

    command = commands.add_parser("importance")
    command.add_argument("--config", required=True)
    command.add_argument("--output", required=True)

    command = commands.add_parser("select-next")
    command.add_argument("--config", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--count", type=int, default=10)

    command = commands.add_parser("intervene")
    command.add_argument("--config", required=True)
    identity = command.add_mutually_exclusive_group(required=True)
    identity.add_argument("--run-id")
    identity.add_argument("--run-index", type=int)
    command.add_argument("--output-dir", required=True)
    command.add_argument("--device", default="auto")

    command = commands.add_parser("collect-interventions")
    command.add_argument("--root", required=True)
    command.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "download-specclip":
        _show(download_specclip(args.repo, args.checkpoint_dir))
    elif args.command == "verify-specclip":
        verify_specclip(args.repo, args.checkpoint)
        _show({"status": "ok"})
    elif args.command == "make-synthetic":
        table = make_synthetic_table(args.samples, args.length, args.seed)
        write_h5(table, args.output, {"purpose": "end-to-end smoke test"})
        _show({"output": str(Path(args.output).resolve()), "samples": len(table.feh)})
    elif args.command == "convert-npz":
        convert_npz(args.input, args.output, args.survey, args.seed)
        _show({"output": str(Path(args.output).resolve())})
    elif args.command == "prepare-sparcl":
        _show(
            prepare_sparcl(
                args.catalog,
                args.output,
                args.id_column,
                args.feh_column,
                args.wavelength_min,
                args.wavelength_max,
                args.wavelength_step,
                args.batch_size,
                args.seed,
            )
        )
    elif args.command == "train-base":
        _show(train_base(_config(args.config), args.output, args.device))
    elif args.command == "make-manifest":
        frame = save_manifest(_config(args.config), args.output)
        _show(
            {
                "output": str(Path(args.output).resolve()),
                "runs": len(frame),
                "max_array_index": len(frame) - 1,
            }
        )
    elif args.command == "train-adapter":
        config = _config(args.config)
        if "baseline_metrics" not in config:
            with Path(config["baseline_metrics_path"]).open("r", encoding="utf-8") as handle:
                config["baseline_metrics"] = json.load(handle)["metrics"]
        manifest = pd.read_csv(args.manifest)
        matches = manifest[manifest.array_index == args.index]
        if len(matches) != 1:
            raise IndexError(f"No unique manifest row for array index {args.index}")
        _show(train_adapter(matches.iloc[0].to_dict(), config, args.output_root, args.device))
    elif args.command == "collect":
        _show({"runs": len(collect_results(args.adapter_root, args.output)), "output": args.output})
    elif args.command == "atlas":
        _show(
            {
                "groups": len(reliability_atlas(args.results, args.output_dir)),
                "output_dir": args.output_dir,
            }
        )
    elif args.command == "features":
        _show(build_kernel_bundle(args.results, args.output))
    elif args.command == "forecast":
        _show(run_forecasting(_config(args.config), args.output_dir))
    elif args.command == "importance":
        _show(component_importance(_config(args.config), args.output).head(20))
    elif args.command == "select-next":
        _show(select_next_adapters(_config(args.config), args.output, args.count))
    elif args.command == "intervene":
        config = _config(args.config)
        if args.run_id is None:
            results = pd.read_csv(config["results_csv"])
            run_id = str(results.iloc[args.run_index].run_id)
        else:
            run_id = args.run_id
        _show(run_intervention(config, run_id, args.output_dir, args.device).head())
    elif args.command == "collect-interventions":
        _show({"rows": len(collect_interventions(args.root, args.output)), "output": args.output})


if __name__ == "__main__":
    main()
