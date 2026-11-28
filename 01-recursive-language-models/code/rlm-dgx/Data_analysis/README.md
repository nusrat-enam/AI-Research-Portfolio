# Data_analysis

This directory is the data and notebook-source area of the project.

It is intentionally separate from the local implementation layer in `local_rlm/`.

## What belongs here

- dataset fetch/import scripts
- notebooks and notebook helper scripts
- raw pulled benchmark data
- presentation source material

## What does not belong here

- local `vLLM` client code
- local Docker runtime files
- local benchmark runner implementation
- generated local run artifacts
- executed notebooks
- generated figures and tables

Those implementation pieces now live in:

- `local_rlm/clients/`
- `local_rlm/benchmarks/`
- `local_rlm/docker/`

Generated artifacts now live in:

- `local_rlm/outputs/single_gpu/`
- `local_rlm/outputs/dgx/`
- `local_rlm/outputs/analysis/`

If you want the upstream-vs-local split for the whole repository, see:

- [`../PROJECT_STRUCTURE.md`](../PROJECT_STRUCTURE.md)
