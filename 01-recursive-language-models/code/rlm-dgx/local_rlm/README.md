# local_rlm

`local_rlm/` is the Applied AI Lab overlay for running RLM experiments against a
local Dockerized `vllm` stack.

It now supports two hardware profiles without replacing the original
single-GPU workflow:

- `single_gpu`
  The default workstation-friendly profile.
- `dgx`
  A scale-up profile for the DGX box and larger local models.

The current `dgx` profile is tuned for a specific host:

- `4 x Tesla V100-DGXS-32GB`
- CUDA `12.5`
- NVIDIA driver `555.42.02`

## What lives here

- `benchmarks/`
  Local runners, sweeps, notebook generators, and summarizers.
- `clients/`
  The local `LocalVLLMClient` backend registered as `local_vllm`.
- `compose/`
  Profile-aware Docker Compose files.
- `configs/profiles/`
  Per-profile runtime defaults such as model, context length, and parallelism.
- `configs/models/`
  Per-profile model lists for direct sweeps and logged sweeps.
- `docker/`
  The `lab` Dockerfile plus the `vllm` startup wrapper.
- `outputs/`
  Generated benchmark artifacts and executed analysis outputs.

## Hardware profiles

The current defaults are defined in [profiles.py](profiles.py).

- `single_gpu`
  Uses the existing workstation baseline and writes results under
  `local_rlm/outputs/single_gpu/`.
- `dgx`
  Keeps the same code path but swaps in DGX-oriented defaults and writes results
  under `local_rlm/outputs/dgx/`.
  The current implementation assumes a 4 x 32 GB V100 box and therefore uses
  `float16` plus Volta-safe dense and GPTQ model selections.

The profile abstraction controls:

- which compose overlay is used
- which env file is loaded
- which models sweeps default to
- default context/window limits
- output roots for generated artifacts

## Compose layout

The profile-aware stack is split into a shared base file plus a profile overlay:

- [compose/base.yml](compose/base.yml)
- [compose/single_gpu.yml](compose/single_gpu.yml)
- [compose/dgx.yml](compose/dgx.yml)

Per-profile defaults live in:

- [configs/profiles/single_gpu.env](configs/profiles/single_gpu.env)
- [configs/profiles/dgx.env](configs/profiles/dgx.env)

The services are still the same:

- `vllm`
  A GPU-backed OpenAI-compatible server on `http://localhost:8000/v1`.
- `lab`
  A workspace container with the repo mounted at `/workspace`, intended for
  running benchmark scripts against `http://vllm:8000/v1`.

## Quick start

Run commands from the repo root.

### Single GPU

```bash
set -a
source local_rlm/configs/profiles/single_gpu.env
set +a

docker compose \
  -f local_rlm/compose/base.yml \
  -f local_rlm/compose/single_gpu.yml \
  build lab

docker compose \
  -f local_rlm/compose/base.yml \
  -f local_rlm/compose/single_gpu.yml \
  up -d vllm

docker compose \
  -f local_rlm/compose/base.yml \
  -f local_rlm/compose/single_gpu.yml \
  run --rm lab bash
```

### DGX

```bash
set -a
source local_rlm/configs/profiles/dgx.env
set +a

docker compose \
  -f local_rlm/compose/base.yml \
  -f local_rlm/compose/dgx.yml \
  build lab

docker compose \
  -f local_rlm/compose/base.yml \
  -f local_rlm/compose/dgx.yml \
  up -d vllm

docker compose \
  -f local_rlm/compose/base.yml \
  -f local_rlm/compose/dgx.yml \
  run --rm lab bash
```

For a one-command weight-class smoke test after the repo is pulled and
`HF_TOKEN` is set:

```bash
bash local_rlm/scripts/dgx_weight_class_smoke.sh
```

For a fuller single-model DGX test run across the local benchmark slices, use:

```bash
bash local_rlm/scripts/dgx_test_run.sh
```

The runner defaults to 5 examples per dataset. Set `DGX_LIMIT=0` to run the
full selected datasets, or narrow the scope with `DGX_DATASETS="s_niah
longbench_codeqa"`.

For full DGX evaluation entry points:

```bash
# Fast preflight: load every selected weight-class model and run one case.
bash local_rlm/scripts/dgx_weight_class_smoke.sh

# Main full eval: direct/RLM fallback across 8B, 14B, 32B, and 70B classes.
bash local_rlm/scripts/dgx_full_weight_eval.sh

# Direct-only baseline sweep over the configured DGX model list.
bash local_rlm/scripts/dgx_full_direct_eval.sh

# Logged inspection sweep that produces raw trajectory JSON plus notebooks.
bash local_rlm/scripts/dgx_logged_eval.sh
```

Watch startup:

```bash
docker logs -f applied-ai-lab-vllm
```

Health check:

```bash
curl http://localhost:8000/health
```

## Backward compatibility

[docker-compose.gpu.yml](docker-compose.gpu.yml)
still exists as the older single-GPU shortcut. The new profile-based compose
files are the preferred path for ongoing workstation-vs-DGX comparisons.

## Runtime knobs

[docker/start_vllm.sh](docker/start_vllm.sh)
accepts the existing model/context settings plus the DGX-oriented serving knobs:

- `LAB_VLLM_MODEL`
- `LAB_VLLM_MAX_MODEL_LEN`
- `LAB_VLLM_GPU_MEMORY_UTILIZATION`
- `LAB_VLLM_TENSOR_PARALLEL_SIZE`
- `LAB_VLLM_PIPELINE_PARALLEL_SIZE`
- `LAB_VLLM_DTYPE`
- `LAB_VLLM_MAX_NUM_SEQS`
- `LAB_VLLM_TOKENIZER_MODE`
- `LAB_VLLM_CONFIG_FORMAT`
- `LAB_VLLM_LOAD_FORMAT`
- `LAB_VLLM_CPU_OFFLOAD_GB`
- `LAB_VLLM_ENFORCE_EAGER`
- `LAB_VLLM_ENABLE_REASONING`
- `LAB_VLLM_REASONING_PARSER`

For the current V100 DGX host, the important practical defaults are:

- `LAB_VLLM_DTYPE=float16`
- `LAB_VLLM_TENSOR_PARALLEL_SIZE=4`
- lower `LAB_VLLM_MAX_NUM_SEQS` for 32B, dense 70B, and 72B runs than on newer GPUs
- CPU offload for dense 70B runs when the model weights exceed practical GPU memory
- eager execution for dense 70B candidates to avoid fragile compiled kernels on Volta

The compose file defaults to `vllm/vllm-openai:v0.18.1-x86_64-cu130`, but the
DGX scripts also respect `VLLM_IMAGE`. On the V100 host, a known working option
is:

```bash
VLLM_IMAGE=vllm/vllm-openai:v0.8.5 \
bash local_rlm/scripts/dgx_weight_class_smoke.sh
```

It also normalizes any of these to `HF_TOKEN`:

- `HF_TOKEN`
- `hf_token`
- `HUGGINGFACE_TOKEN`
- `huggingface_token`

## Output layout

Generated artifacts now split by hardware profile:

- `local_rlm/outputs/single_gpu/runs/`
  Ad hoc JSONL benchmark runs from `run_local_benchmarks.py`.
- `local_rlm/outputs/single_gpu/local_runs/`
  Single-GPU sweeps, manifests, inspections, and summaries.
- `local_rlm/outputs/dgx/runs/`
  DGX ad hoc JSONL benchmark runs.
- `local_rlm/outputs/dgx/local_runs/`
  DGX sweeps, manifests, inspections, and summaries.
- `local_rlm/outputs/dgx/test_runs/`
  Timestamped runs from `dgx_test_run.sh`.
- `local_rlm/outputs/dgx/model_smoke/`
  Timestamped one-case weight-class preflights from `dgx_weight_class_smoke.sh`.
- `local_rlm/outputs/dgx/full_eval/`
  Timestamped weight-class evaluation runs from `dgx_full_weight_eval.sh`.
- `local_rlm/outputs/dgx/full_direct_eval/`
  Timestamped direct-only DGX baseline runs from `dgx_full_direct_eval.sh`.
- `local_rlm/outputs/dgx/logged_eval/`
  Logged inspection sweeps and notebooks from `dgx_logged_eval.sh`.
- `local_rlm/outputs/analysis/`
  Executed notebooks, figures, and tables from the data-analysis workflow.

This keeps hardware-specific benchmark outputs out of `Data_analysis/`, which is
now just the input/notebook-source area.

## Benchmark entry points

### `run_local_benchmarks.py`

Main ad hoc runner for direct baselines, RLM runs, or both.

- default backend: `local_vllm`
- supported datasets: `s_niah`, `oolong`, `oolong_pairs`, `longbench_codeqa`
- supports `--profile single_gpu|dgx` for default model/base URL/context values
- accepts `--max-context-len 0` to disable the local benchmark-side cap
- supports `--mode fallback`, which tries direct first and only falls back to RLM when direct is over budget
- supports `--balanced-context-sample` so a limited run is split as evenly as possible across known `context_len` buckets
- prints live solved/skipped progress and a final score summary for each run

Example:

```bash
python local_rlm/benchmarks/run_local_benchmarks.py \
  --profile single_gpu \
  --dataset s_niah \
  --backend local_vllm \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --rlm-model Qwen/Qwen2.5-3B-Instruct \
  --output local_rlm/outputs/single_gpu/runs/s_niah_qwen25_3b.jsonl \
  --limit 5
```

Progress lines are cumulative. For example:

```text
[10/26] finished niah_single_1_64k:0 (context_len=65536; direct solved=2/7 skipped=3; rlm solved=0/10)
```

Here `solved=2/7` means 2 exact matches out of 7 scored direct attempts; skipped
rows are shown separately. `longbench_codeqa` rows currently log
`context_len=None` because the raw LongBench-v2 file carries textual
`short`/`medium`/`long` labels rather than a numeric token bucket.

### `summarize_local_runs.py`

Summarizes one or more JSONL files from `run_local_benchmarks.py`.

```bash
python local_rlm/benchmarks/summarize_local_runs.py \
  local_rlm/outputs/single_gpu/runs/s_niah_qwen25_3b.jsonl \
  --output local_rlm/outputs/single_gpu/runs/s_niah_qwen25_3b_summary.csv
```

### `run_local_direct_sweep.py`

Profile-aware direct-only sweep runner. It recreates `vllm` per model, waits for
health, and writes JSONL outputs plus manifest/summary files.

- defaults to `single_gpu`
- loads candidate models from `configs/models/<profile>_direct_sweep.json`
- writes into `local_rlm/outputs/<profile>/local_runs/`
- the DGX config is now tuned for the V100 host: 14B dense, 32B dense, two official 72B GPTQ-Int4 instruct comparisons, and 32B coder GPTQ-Int4
- supports repeated `--dataset-limit DATASET=LIMIT` caps for expensive full-run datasets
- dataset-limited full runs are sampled evenly across numeric `context_len` buckets

```bash
python local_rlm/benchmarks/run_local_direct_sweep.py \
  --profile dgx \
  --datasets s_niah longbench_codeqa oolong oolong_pairs \
  --dataset-limit oolong=50 \
  --dataset-limit oolong_pairs=50
```

### `generate_logged_inspection.py`

Generates one direct-vs-RLM inspection bundle for a single model.

- supports `--profile`
- defaults to `local_rlm/outputs/<profile>/local_runs/inspection_both_logged.*`

```bash
python local_rlm/benchmarks/generate_logged_inspection.py \
  --profile single_gpu \
  --model Qwen/Qwen2.5-3B-Instruct
```

### `run_logged_model_sweep.py`

Runs the logged inspection generator repeatedly across a profile-specific model
set and writes per-model notebooks plus sweep summaries.

- defaults to `single_gpu`
- loads candidates from `configs/models/<profile>_logged_sweep.json`
- defaults to `local_rlm/outputs/<profile>/local_runs/model_sweep_depth1/`
- supports per-candidate serving overrides so larger V100-safe candidates can reduce scheduler pressure with lower `max_num_seqs`
- the DGX logged sweep includes Qwen 72B GPTQ candidates plus official dense 70B candidates for Meta Llama 3.3 and DeepSeek R1 Distill Llama

```bash
python local_rlm/benchmarks/run_logged_model_sweep.py \
  --profile dgx \
  --model qwen25_14b \
  --model qwen25_coder_14b
```

### `run_dgx_weight_class_eval.py`

Runs a DGX-focused direct evaluation over representative weight classes using the
fetched benchmark datasets in `Data_analysis/raw/`.

- default weight classes: `8b`, `14b`, `32b`, `70b`
- default datasets: `s_niah`, `longbench_codeqa`, `oolong`, `oolong_pairs`
- the `8b` class runs `Qwen/Qwen2.5-7B-Instruct` as the small-model baseline
- the `14b` class runs `Qwen/Qwen2.5-14B-Instruct`
- the `32b` class runs `Qwen/Qwen2.5-32B-Instruct`
- the `70b` class runs `meta-llama/Llama-3.3-70B-Instruct` and `deepseek-ai/DeepSeek-R1-Distill-Llama-70B`
- the optional `72b` class keeps `Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4` as a quantized large-model comparison
- defaults to `--max-context-len 0`, meaning no benchmark-side local cap
- defaults to `--benchmark-mode fallback`, so over-budget direct rows can still be attempted with RLM
- `dgx_full_weight_eval.sh` defaults to `DGX_DATASET_LIMITS="oolong=50 oolong_pairs=50"` for expensive Oolong datasets
- those limited Oolong runs are balanced across `context_len` buckets and write `_balanced_seed<seed>` in the output filename
- use `local_rlm/scripts/dgx_weight_class_smoke.sh` before the full run to load every selected model and run one `s_niah` case
- the Python runner writes into `local_rlm/outputs/dgx/local_runs/weight_class_eval/` by default
- the shell wrapper writes timestamped runs under `local_rlm/outputs/dgx/full_eval/`

```bash
VLLM_IMAGE=vllm/vllm-openai:v0.8.5 \
bash local_rlm/scripts/dgx_weight_class_smoke.sh

VLLM_IMAGE=vllm/vllm-openai:v0.8.5 \
bash local_rlm/scripts/dgx_full_weight_eval.sh
```

## Current caveats

- The code path is shared across profiles; only config, model choice, and output
  roots change.
- `single_gpu` remains the baseline for comparability with earlier local runs.
- `run_local_benchmarks.py` and `generate_logged_inspection.py` still default to
  `max_depth=2`, while `run_logged_model_sweep.py` defaults to `max_depth=1`.
- The local scoring layer keeps a few stability shims for small local models,
  including `FINAL(...)` unwrapping during scoring.

## Related docs

- [local_rlm/docs/local-rlm-vs-paper.md](docs/local-rlm-vs-paper.md)
- [README.md](../README.md)
- [PROJECT_STRUCTURE.md](../PROJECT_STRUCTURE.md)
