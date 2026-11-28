# Applied AI Lab

This repository is organized as:

- the upstream-shaped `rlm` project at the repository root
- a local extension layer in `local_rlm/`
- the data and notebook workflow in `Data_analysis/`

The analysis work in this repo focuses on the datasets discussed in:

- Recursive Language Models, arXiv:2512.24601

## Origin Split

To make authorship boundaries obvious:

- upstream author code from `https://github.com/alexzhang13/rlm` remains recognizable at the repository root
- local pure-Docker and local-vLLM implementation work lives in `local_rlm/`
- generated artifacts live in `local_rlm/outputs/`, split by hardware profile where needed
- pulled data, notebooks, and presentation material live in `Data_analysis/`

See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for the full split.

## Repository Layout

```text
Applied_AI_Lab/
|-- rlm/                 # upstream library surface
|-- docs/                # upstream docs site
|-- examples/            # upstream examples
|-- tests/               # upstream + integration tests
|-- visualizer/          # upstream visualizer
|-- local_rlm/
|   |-- benchmarks/
|   |-- clients/
|   |-- compose/
|   |-- configs/
|   |-- docker/
|   `-- outputs/         # profile-split benchmark outputs plus shared analysis outputs
|-- Data_analysis/
|   |-- fetch_experiment_data.py
|   |-- expl_data.ipynb
|   |-- raw/             # pulled benchmark data
|   `-- .env             # local secrets such as HF_TOKEN, ignored by git
|-- pyproject.toml
|-- README.md
`-- .gitlab-ci.yml
```

## What Is Included

- the upstream RLM implementation and supporting docs/examples
- the local `local_rlm/` overlay for pure-local Docker and vLLM experiments
- the `Data_analysis/` workflow for pulling, analyzing, and presenting benchmark data

## What Is Not Committed

To keep the repository lightweight and safe, the following are intentionally excluded:

- downloaded benchmark data in `Data_analysis/raw/`
- generated artifacts in `local_rlm/outputs/`
- local Hugging Face credentials in `Data_analysis/.env`
- Python cache folders and notebook checkpoints

## Setup

### 1. Install the project

Follow the root project setup:

```bash
pip install -e .
```

Or use the upstream workflow described in the RLM project files.

### 2. Install analysis dependencies

Recommended:

```bash
pip install -e ".[analysis]"
```

If you prefer a manual install, one working option is:

```bash
python -m pip install datasets pyarrow pandas seaborn matplotlib tiktoken python-dotenv nbformat nbclient ipykernel ipython numpy
```

### 3. Add your Hugging Face token

Create `Data_analysis/.env` from the example:

```bash
cp Data_analysis/.env.example Data_analysis/.env
```

Then set:

```env
HF_TOKEN=your_token_here
```

The importer reads this automatically.

## Download Experiment Data

Run:

```bash
python Data_analysis/fetch_experiment_data.py
```

You can also limit the import to a subset:

```bash
python Data_analysis/fetch_experiment_data.py --only s_niah
python Data_analysis/fetch_experiment_data.py --only browsecomp_plus
python Data_analysis/fetch_experiment_data.py --only longbench_codeqa
python Data_analysis/fetch_experiment_data.py --only oolong
```

Notes:

- `S-NIAH` is generated as a deterministic local proxy because the exact 50-task subset used in the paper is not publicly released.
- `BrowseComp-Plus` stores both the full released task set and a deterministic local 150-task sample.
- `OOLONG-Pairs` is derived locally from the paper's Appendix E.1 task templates when the source data is available.

## Local GPU And DGX Setup

If you want a pure-local GPU workflow, use the local extension layer in `local_rlm/`:

```bash
set -a
source local_rlm/configs/profiles/single_gpu.env
set +a

docker compose -f local_rlm/compose/base.yml -f local_rlm/compose/single_gpu.yml build lab
docker compose -f local_rlm/compose/base.yml -f local_rlm/compose/single_gpu.yml up -d vllm
docker compose -f local_rlm/compose/base.yml -f local_rlm/compose/single_gpu.yml run --rm lab bash
```

On the DGX host, swap `single_gpu.env` / `single_gpu.yml` for `dgx.env` /
`dgx.yml`.

This starts:

- `vllm`: a local GPU inference server in Docker on `http://localhost:8000/v1`
- `lab`: a workspace container with the repo mounted at `/workspace`

The compose stack now supports two profiles:

- `single_gpu` for the existing workstation baseline
- `dgx` for the new multi-GPU DGX host

The scripts in `local_rlm/benchmarks/` accept `--profile single_gpu|dgx` and
route compose files, env defaults, model lists, and output roots accordingly.

The underlying `vllm` wrapper still starts with deterministic defaults:

- image: `vllm/vllm-openai:v0.18.1-x86_64-cu130`
- seed: `0`
- generation config: `vllm`
- sampling override: `temperature=0.0`, `top_p=1.0`

The default server model in the `single_gpu` profile is conservative for a 16 GB GPU:

```bash
set -a
source local_rlm/configs/profiles/single_gpu.env
set +a

LAB_VLLM_MODEL=Qwen/Qwen2.5-3B-Instruct \
docker compose -f local_rlm/compose/base.yml -f local_rlm/compose/single_gpu.yml up -d --force-recreate vllm
```

To watch startup and wait until the server is ready:

```bash
docker logs -f applied-ai-lab-vllm
```

Inside the `lab` container, run the local benchmark runner with the pure-local backend:

```bash
python local_rlm/benchmarks/run_local_benchmarks.py \
    --profile single_gpu \
    --dataset s_niah \
    --backend local_vllm \
    --base-url http://vllm:8000/v1 \
    --base-model Qwen/Qwen2.5-3B-Instruct \
    --rlm-model Qwen/Qwen2.5-3B-Instruct \
    --output local_rlm/outputs/single_gpu/runs/s_niah_qwen25_3b.jsonl \
    --limit 5
```

Currently supported in the runner:

- `s_niah`
- `oolong`
- `oolong_pairs`
- `longbench_codeqa`

Practical note for this machine class:

- the full 1M-token tasks are not realistic on a single 16 GB consumer GPU
- the runner defaults to `--max-context-len 32768` so it stays in the range that is much more likely to work locally

Generated benchmark artifacts now land under:

- `local_rlm/outputs/single_gpu/...`
- `local_rlm/outputs/dgx/...`
- `local_rlm/outputs/analysis/` for notebook execution outputs

The older [local_rlm/docker-compose.gpu.yml](local_rlm/docker-compose.gpu.yml)
file still exists as a backward-compatible single-GPU shortcut, but the
profile-based compose files are the preferred path now.

### DGX evaluation wrappers

For the 4 x 32 GB V100 DGX station, the preferred entry points are shell
wrappers under `local_rlm/scripts/`:

```bash
# Load each selected weight-class model and run one case.
bash local_rlm/scripts/dgx_weight_class_smoke.sh

# Full weight-class eval. Defaults to 8B, 14B, 32B, and 70B classes.
bash local_rlm/scripts/dgx_full_weight_eval.sh

# Direct-only baseline sweep.
bash local_rlm/scripts/dgx_full_direct_eval.sh

# Logged trajectory/notebook sweep for inspection.
bash local_rlm/scripts/dgx_logged_eval.sh
```

The full weight-class wrapper defaults to:

- `DGX_MODE=fallback`
- `DGX_WEIGHT_CLASSES="8b 14b 32b 70b"`
- `DGX_DATASETS="s_niah longbench_codeqa oolong oolong_pairs"`
- `DGX_DATASET_LIMITS="oolong=50 oolong_pairs=50"`

The Oolong limits are deterministic and balanced across numeric `context_len`
buckets. Set `DGX_DATASET_LIMITS=""` to run all Oolong rows, or set a different
cap such as `DGX_DATASET_LIMITS="oolong=100 oolong_pairs=100"`.

On the V100 host, override the vLLM image if needed:

```bash
VLLM_IMAGE=vllm/vllm-openai:v0.8.5 \
DGX_WEIGHT_CLASSES="8b 14b 32b" \
bash local_rlm/scripts/dgx_full_weight_eval.sh
```

Use `DGX_MODE=both` only when you intentionally want direct and RLM scored on
every selected row. It is much more expensive than `fallback`.

### Reproducible direct baseline

For a trustworthy first pass, run `direct` only before enabling recursion:

```bash
docker compose -f local_rlm/compose/base.yml -f local_rlm/compose/single_gpu.yml run --rm --no-deps lab python local_rlm/benchmarks/run_local_benchmarks.py \
    --profile single_gpu \
    --dataset s_niah \
    --backend local_vllm \
    --base-url http://vllm:8000/v1 \
    --base-model Qwen/Qwen2.5-3B-Instruct \
    --mode direct \
    --output local_rlm/outputs/single_gpu/runs/s_niah_qwen25_3b_direct_seed0.jsonl
```

Notes:

- `s_niah` rows are serialized chat prompts, so the local client sends them through `vllm`'s plain completions endpoint instead of wrapping them as a new user chat turn.
- the runner normalizes trivial punctuation and partial special-token tails when computing exact match
- for borderline `32k` `s_niah` rows, the runner tokenizes both the prompt and the expected answer first, then skips only the rows that do not actually fit within the configured context window

With the current deterministic setup on this machine class, the verified local `s_niah` direct baseline produced exact match on all runnable examples, while correctly skipping the over-budget `32k` cases instead of counting them as model errors.

## Local Reproduction Notes

Local-vs-paper differences are documented in:

- [local_rlm/docs/local-rlm-vs-paper.md](local_rlm/docs/local-rlm-vs-paper.md)
- [local_rlm/README.md](local_rlm/README.md)

## Run The Analysis

Open and execute:

- [Data_analysis/expl_data.ipynb](Data_analysis/expl_data.ipynb)
- [Data_analysis/expl_briefing.ipynb](Data_analysis/expl_briefing.ipynb)

Or execute the notebook from the terminal:

```bash
python Data_analysis/run_expl_data_notebook.py
python Data_analysis/run_expl_briefing_notebook.py
```

Those runners write executed notebooks to `local_rlm/outputs/analysis/`.
If your default `python` points to the wrong environment, the runner will automatically retry with `C:/Users/maxmu/anaconda3/python.exe` when that interpreter is available.

The notebook is designed to:

- serve as a 5-minute benchmark briefing companion to the paper in Sections 1-4
- map each local artifact to the corresponding paper role and headline caveats
- keep deeper benchmark-specific EDA in appendices for follow-up discussion

The separate briefing notebook is designed to:

- present the benchmark portfolio with diagrams and polished presentation visuals
- give a presentation-friendly benchmark map, artifact alignment view, and visual anchors
- hand off to `expl_data.ipynb` when deeper appendix material is needed

Presentation notes for the separate briefing notebook are provided in:

- `Data_analysis/expl_briefing_presentation_guide.txt`

## GitLab Push Notes

Before pushing:

1. Make sure `Data_analysis/.env` is not staged.
2. Do not commit `Data_analysis/raw/` or `local_rlm/outputs/`.
3. Review the top-level `.gitignore`.

If Git reports a safe-directory warning on this machine, run:

```bash
git config --global --add safe.directory C:/Users/maxmu/OneDrive/Desktop/HHN/Applied_AI_Lab
```

## Source Material

- RLM paper: https://arxiv.org/abs/2512.24601
- Upstream RLM code: https://github.com/alexzhang13/rlm
