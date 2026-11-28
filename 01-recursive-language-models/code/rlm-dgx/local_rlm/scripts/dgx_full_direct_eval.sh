#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Run the full DGX direct-only baseline sweep.

This wraps local_rlm/benchmarks/run_local_direct_sweep.py. It is useful as the
non-recursive baseline before comparing RLM/fallback behavior.

Defaults:
  models: local_rlm/configs/models/dgx_direct_sweep.json
  DGX_DATASETS="s_niah longbench_codeqa oolong oolong_pairs"
  DGX_MAX_CONTEXT_LEN=0 when LAB_VLLM_MAX_MODEL_LEN=auto
  DGX_DATASET_LIMITS="oolong=50 oolong_pairs=50"

Examples:
  bash local_rlm/scripts/dgx_full_direct_eval.sh

  DGX_MODELS="Qwen/Qwen2.5-14B-Instruct Qwen/Qwen2.5-32B-Instruct" \
  bash local_rlm/scripts/dgx_full_direct_eval.sh

Environment knobs:
  PROFILE_NAME            default: dgx
  PYTHON_BIN              default: python, falling back to python3
  DGX_MODELS              optional explicit model names
  DGX_DATASETS            supported: s_niah longbench_codeqa oolong oolong_pairs
  DGX_MAX_CONTEXT_LEN     benchmark/server context cap; 0 disables benchmark cap and lets vLLM infer model max
  DGX_SMOKE_LIMIT         smoke rows for oolong/oolong_pairs, default: 5
  DGX_DATASET_LIMITS      DATASET=LIMIT pairs for deterministic balanced full-run subsampling,
                          default: oolong=50 oolong_pairs=50; set to empty to run all rows
  DGX_DATASET_LIMIT_SEED  shuffle seed for balanced DGX_DATASET_LIMITS, default: 0
  DGX_SKIP_SMOKE          1 to skip smoke passes, default: 0
  DGX_FETCH_DATA          auto | 1 | 0, default: auto
  DGX_BUILD_LAB           1 | 0, default: 1
  DGX_READINESS_TIMEOUT   default: 1800
  OUTPUT_ROOT             default: local_rlm/outputs/dgx/full_direct_eval/<timestamp>
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/dgx_common.sh"
REPO_ROOT=$(dgx_repo_root)
cd "$REPO_ROOT"

PROFILE_NAME=${PROFILE_NAME:-dgx}
PYTHON_BIN=$(dgx_default_python_bin)
PROFILE_ENV="local_rlm/configs/profiles/${PROFILE_NAME}.env"
[[ -f "$PROFILE_ENV" ]] || dgx_die "Missing profile env file: $PROFILE_ENV"

set -a
source "$PROFILE_ENV"
set +a

RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}
DGX_DATASETS=${DGX_DATASETS:-"s_niah longbench_codeqa oolong oolong_pairs"}
if [[ "${LAB_VLLM_MAX_MODEL_LEN:-auto}" == "auto" ]]; then
  DGX_MAX_CONTEXT_LEN=${DGX_MAX_CONTEXT_LEN:-0}
else
  DGX_MAX_CONTEXT_LEN=${DGX_MAX_CONTEXT_LEN:-${LAB_VLLM_MAX_MODEL_LEN:-131072}}
fi
DGX_SMOKE_LIMIT=${DGX_SMOKE_LIMIT:-5}
if [[ -z "${DGX_DATASET_LIMITS+x}" ]]; then
  DGX_DATASET_LIMITS="oolong=50 oolong_pairs=50"
fi
DGX_DATASET_LIMIT_SEED=${DGX_DATASET_LIMIT_SEED:-0}
DGX_SKIP_SMOKE=${DGX_SKIP_SMOKE:-0}
DGX_FETCH_DATA=${DGX_FETCH_DATA:-auto}
DGX_BUILD_LAB=${DGX_BUILD_LAB:-1}
DGX_READINESS_TIMEOUT=${DGX_READINESS_TIMEOUT:-1800}
DGX_API_KEY=${DGX_API_KEY:-${VLLM_API_KEY:-EMPTY}}
OUTPUT_ROOT=${OUTPUT_ROOT:-"local_rlm/outputs/${PROFILE_NAME}/full_direct_eval/${RUN_ID}"}
SUMMARY_CSV=${SUMMARY_CSV:-"${OUTPUT_ROOT}/direct_eval_summary.csv"}
MANIFEST_JSON=${MANIFEST_JSON:-"${OUTPUT_ROOT}/direct_eval_manifest.json"}

case "$DGX_FETCH_DATA" in
  auto | 0 | 1) ;;
  *) dgx_die "DGX_FETCH_DATA must be auto, 0, or 1" ;;
esac

COMPOSE_ARGS=(-f local_rlm/compose/base.yml -f local_rlm/compose/dgx.yml)
read -r -a DATASETS <<< "$DGX_DATASETS"

dgx_log "Preflight"
dgx_preflight
dgx_build_lab_if_needed
dgx_fetch_data_if_needed "$DGX_FETCH_DATA" "${DATASETS[@]}"
mkdir -p "$OUTPUT_ROOT"

dgx_log "Full DGX Direct Eval"
cat <<EOF
profile:            ${PROFILE_NAME}
datasets:           ${DGX_DATASETS}
models:             ${DGX_MODELS:-configured dgx direct sweep}
context cap:        ${DGX_MAX_CONTEXT_LEN}
smoke limit:        ${DGX_SMOKE_LIMIT}
dataset limits:     ${DGX_DATASET_LIMITS:-none}
dataset limit seed: ${DGX_DATASET_LIMIT_SEED}
skip smoke:         ${DGX_SKIP_SMOKE}
output root:        ${OUTPUT_ROOT}
summary csv:        ${SUMMARY_CSV}
manifest json:      ${MANIFEST_JSON}
EOF

command=(
  "$PYTHON_BIN" local_rlm/benchmarks/run_local_direct_sweep.py
  --profile "$PROFILE_NAME"
  --max-context-len "$DGX_MAX_CONTEXT_LEN"
  --smoke-limit "$DGX_SMOKE_LIMIT"
  --dataset-limit-seed "$DGX_DATASET_LIMIT_SEED"
  --readiness-timeout "$DGX_READINESS_TIMEOUT"
  --api-key "$DGX_API_KEY"
  --output-dir "$OUTPUT_ROOT"
  --summary-csv "$SUMMARY_CSV"
  --manifest "$MANIFEST_JSON"
  --datasets "${DATASETS[@]}"
)

if [[ -n "$DGX_DATASET_LIMITS" ]]; then
  read -r -a DATASET_LIMITS <<< "$DGX_DATASET_LIMITS"
  for dataset_limit in "${DATASET_LIMITS[@]}"; do
    command+=(--dataset-limit "$dataset_limit")
  done
fi

if [[ -n "${DGX_MODELS:-}" ]]; then
  read -r -a MODELS <<< "$DGX_MODELS"
  command+=(--models "${MODELS[@]}")
fi

if [[ "$DGX_SKIP_SMOKE" == "1" ]]; then
  command+=(--skip-smoke)
fi

"${command[@]}"

dgx_log "Done"
printf 'Outputs: %s\n' "$OUTPUT_ROOT"
printf 'Summary: %s\n' "$SUMMARY_CSV"
printf 'Manifest: %s\n' "$MANIFEST_JSON"
