# RLM DGX Submission

This package contains the code and custom HHN MCQA dataset required to run the
local RLM weight-class evaluation on the DGX profile.

## Setup

1. Create the local secrets file. Do not commit or submit the populated file.

   ```bash
   cp Data_analysis/.env.example Data_analysis/.env
   ```

2. Add a valid Hugging Face token to `Data_analysis/.env`:

   ```text
   HF_TOKEN=your_token_here
   ```

3. Run from this repository root. A stable evaluation for the V100 DGX is:

   ```bash
   DGX_DATASETS="hhn_mcqa" \
   DGX_WEIGHT_CLASSES="8b 14b 32b" \
   DGX_MODE=both \
   DGX_FETCH_DATA=0 \
   DGX_SKIP_SMOKE=1 \
   DGX_DATASET_LIMITS="" \
   OUTPUT_ROOT="local_rlm/outputs/dgx/hhn_extension/full" \
   bash local_rlm/scripts/dgx_full_weight_eval.sh
   ```

The dense 70B candidates are retained in the configuration for completeness,
but they were not stable on the tested 4 x Tesla V100 32 GB DGX with vLLM
tensor parallelism. Run them separately as an experimental configuration.

## DGX Results

The original DGX outputs are retained under:

```text
local_rlm/outputs/dgx/hhn_extension/
```

They include the completed 8B, 14B, and 32B JSONL results, evaluation manifests,
summary CSV files, smoke-test results, and the 70B diagnostic run artifacts.

## Required Names

Do not rename these directories:

- `rlm/`
- `local_rlm/`
- `Data_analysis/`
- `Data_analysis/raw/hhn_extension/hhn_mcqa.jsonl`

Do not rename the scripts and configuration files under `local_rlm/`; they are
referenced by the shell scripts, Python modules, Docker Compose files, and
Dockerfile.

You may safely rename the outer repository folder, the zip archive, and any run
directory supplied through `OUTPUT_ROOT`.

## Excluded From This Submission

Local secrets, caches, macOS metadata, website/visualizer sources, media assets,
notebooks, examples, and CI/development metadata were removed because they are
not required for the DGX evaluation. DGX experiment outputs were retained.
