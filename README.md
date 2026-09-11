# Stellar Weight Audit

Weight-space auditing of LoRA adaptation for stellar spectroscopy.

<p align="center">
  <img src="assets/overview.png" width="850"
       alt="Overview of the stellar weight-space auditing pipeline">
</p>

## Overview

A model can perform well on average while still failing on rare,
scientifically important examples.

We study this problem in stellar spectroscopy using metal-poor stars as a
stress-test population. Starting from the same frozen SpecCLIP model, we train
LoRA adapters on either clean data or data containing one controlled training
systematic.

We then ask two questions:

1. **Can LoRA weights predict scientific errors from a new systematic?**

   We represent each adapter through its effective LoRA weight updates and test
   whether this weight-space information predicts scientific performance when
   an entire training systematic is excluded from audit training.

2. **Can LoRA weights still help when the systematic is already familiar?**

   Within a known systematic, we use cross-fitted localization to identify
   modules associated with metal-poor prediction error. We then edit those
   modules and compare against equally large control edits.

The main result is a boundary: adapter weights contain useful
mechanism-conditioned information, but weight-space geometry does not reliably
predict performance for a qualitatively unseen systematic.

## Experimental setup

The adapter bank contains:

- one clean training condition;
- six controlled training systematics;
- LoRA ranks 4 and 8;
- attention- and MLP-targeted adapters;
- three random seeds per configuration;
- 84 adapters in total.

All adapters are evaluated on the same clean test set. The main subgroup
analysis uses metal-poor stars with `[Fe/H] < -1`.

The six controlled systematics are:

- population imbalance;
- S/N selection;
- metal-poor label offset;
- spectral-resolution shift;
- continuum tilt;
- wavelength masking.

## Repository structure

    configs/                 experiment configurations
    src/astro_lora_risk/     core Python package
    scripts/                 experiment and analysis scripts
    scripts/slurm/           optional Slurm launchers
    data/                    local input data
    checkpoints/             pretrained checkpoints
    results/                 experiment outputs and summaries
    figures/                 paper figures
    assets/                  README assets
    tests/                   tests

The core implementation does not depend on DeltaAI or Slurm.
`scripts/slurm/` contains optional examples for users running on a Slurm
cluster.

## Installation

Clone the repository:

    git clone https://github.com/Shash12-ship/stellar-weight-audit.git
    cd stellar-weight-audit

Create an environment:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip

Install a PyTorch build appropriate for your hardware first. NVIDIA CUDA and
AMD ROCm installations should follow the official PyTorch installation
instructions:

https://pytorch.org/get-started/locally/

Then install the project:

    pip install -e .

Check the command-line interface:

    astro-risk --help

Run the tests:

    python -m pytest -q

## Hardware

Training and intervention experiments are designed to use GPU acceleration,
but the code does not depend on a specific GPU model or computing cluster.

A CUDA- or ROCm-capable GPU is recommended. Lightweight analysis scripts can
also run on CPU.

Batch sizes and worker counts can be adjusted in the configuration files to
match the available hardware.

## Weight representation

For a LoRA-modified module we analyze the effective update

    Delta W = s (alpha / r) B A

rather than the individual LoRA factors `A` and `B`.

This representation captures the actual change applied to the model and is
invariant to equivalent refactorizations of the LoRA matrices.

The audit compares adapters using information about:

- update direction;
- low-rank subspace and singular-value structure;
- update scale and effective rank.

These similarities are combined across modules into the structural kernel
used for weight-space forecasting.

## Controlled scientific failures

Each corrupted adapter is compared with a clean adapter using the same LoRA
rank, target family, and random seed.

This matched comparison separates the effect of the injected training
systematic from ordinary fine-tuning.

## Leave-one-mechanism-out forecasting

To test generalization to a new training problem, all adapters from one
systematic are held out.

The audit is fit and tuned using only the remaining mechanisms and then
predicts the scientific performance of the held-out adapters.

This tests transfer to a qualitatively new systematic rather than another
adapter from a familiar one.

## Cross-fitted localization and intervention

For each target adapter, module rankings are learned from the other adapters
with the same mechanism. The target adapter's own measured error is not used
to choose its modules.

The selected modules are then partially shrunk and compared against:

- module-family-matched controls; and
- random module sets.

Control edits are rescaled so that the total removed effective-update norm
matches the localized intervention.

## Paper analysis scripts

Important analysis scripts include:

    scripts/exp3_localize_crossfit.py
    scripts/reviewer_forecasting_robustness.py
    scripts/reviewer_intervention_analysis.py
    scripts/reviewer_mp_two_way_bootstrap.py
    scripts/summarize_topk_robustness.py
    scripts/analyze_final_exp3.py
    scripts/make_ml4ps_figures_v4.py

Experiment settings are stored under `configs/`, while generated summaries are
stored under `results/`.

For exact paper reproduction, use the committed configuration files.

## Cluster use

Slurm is optional.

Users on a workstation or GPU server can invoke the Python package and
experiment scripts directly. The files under `scripts/slurm/` are provided
only as examples for running the same jobs on a scheduler.

## Large files

Large checkpoints and datasets are managed with Git LFS where applicable.

After cloning a repository containing LFS objects:

    git lfs install
    git lfs pull

## Citation

Citation information will be added with the paper release.

## License

License information will be added before public release.
