# Project Structure

This repository now has a deliberate three-way split so it is easier to see what came from the
authors' upstream `rlm` repository and what was added locally for the Applied AI Lab work.

## 1. Upstream author code

These areas mirror the upstream project from the authors at:

- https://github.com/alexzhang13/rlm

The main upstream-shaped areas are:

- `rlm/`
- `examples/`
- `docs/`
- `tests/`
- `visualizer/`
- root project metadata such as `pyproject.toml`, `LICENSE`, `Makefile`, and CI files

The repository root still preserves that upstream layout on purpose, so it remains obvious where the
authors' codebase begins.

## 2. Local extension layer

All Applied AI Lab implementation work that sits on top of upstream RLM now lives under:

- `local_rlm/`

This directory contains:

- `local_rlm/clients/`
  Local client implementations, currently the pure-local `vLLM` client.
- `local_rlm/benchmarks/`
  Local benchmark runners, sweep scripts, and summarizers.
- `local_rlm/scripts/`
  DGX shell entry points for smoke tests, full weight-class evaluation,
  direct-only baselines, and logged inspection sweeps.
- `local_rlm/compose/`
  Shared Docker Compose base plus profile overlays for `single_gpu` and `dgx`.
- `local_rlm/configs/`
  Per-profile env defaults and model lists.
- `local_rlm/docker/`
  Docker image and startup scripts for the local GPU workflow.
- `local_rlm/docker-compose.gpu.yml`
  The older single-GPU compose shortcut kept for backward compatibility.
- `local_rlm/docs/`
  Local reproduction notes, including the paper comparison.
- `local_rlm/outputs/`
  Generated local runs and sweeps split by hardware profile, plus shared analysis outputs.

This is the clearest answer to “what was implemented on top”.

## 3. Data and analysis area

Everything related to pulled datasets, notebook source files, and presentation material stays in:

- `Data_analysis/`

This directory is now intentionally data-focused:

- fetch/import scripts
- notebooks and notebook helpers
- raw pulled datasets
- presentation material

Generated artifacts now live in `local_rlm/outputs/`, so `Data_analysis/` stays focused on inputs and notebook source.

The current split is:

- `local_rlm/outputs/single_gpu/`
- `local_rlm/outputs/dgx/`
- `local_rlm/outputs/analysis/`

## Minimal upstream touchpoints

There are still a few intentional integration points in the upstream tree so the local extension can
plug into the original library:

- `rlm/clients/__init__.py`
  Registers the `local_vllm` backend by importing it from `local_rlm.clients.local_vllm`.
- `rlm/core/types.py`
  Includes the `local_vllm` backend literal so the upstream type surface can reference the local backend.

Those touchpoints are small by design; the implementation itself lives in `local_rlm/`.
