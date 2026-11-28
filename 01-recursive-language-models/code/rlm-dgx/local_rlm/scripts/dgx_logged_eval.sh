#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Run the DGX logged inspection sweep.

This wraps local_rlm/benchmarks/run_logged_model_sweep.py and produces raw JSON
plus notebooks with direct-vs-RLM trajectory details. It is smaller than the full
benchmark eval, but richer for diagnosis and presentation artifacts.

Examples:
  bash local_rlm/scripts/dgx_logged_eval.sh

  DGX_LOGGED_MODELS="qwen25_14b qwen25_32b" \
  DGX_MAX_DEPTH=2 \
  bash local_rlm/scripts/dgx_logged_eval.sh

Environment knobs:
  PROFILE_NAME                 default: dgx
  PYTHON_BIN                   default: python, falling back to python3
  DGX_LOGGED_MODELS            optional candidate slugs from dgx_logged_sweep.json
  DGX_MAX_CONTEXT_LEN          benchmark/server context cap; 0 disables benchmark cap and lets vLLM infer model max
  DGX_MAX_DEPTH                default: 1
  DGX_MAX_ITERATIONS           default: 12
  DGX_RLM_REQUEST_TIMEOUT      default: 45
  DGX_RLM_GENERATION_CAP       default: 384
  DGX_RLM_MAX_TIMEOUT          default: 60
  DGX_GPU_MEMORY_UTILIZATION   default: LAB_VLLM_GPU_MEMORY_UTILIZATION
  DGX_FETCH_DATA               auto | 1 | 0, default: auto
  DGX_BUILD_LAB                1 | 0, default: 1
  DGX_HEALTH_TIMEOUT           default: 1800
  OUTPUT_ROOT                  default: local_rlm/outputs/dgx/logged_eval/<timestamp>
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
if [[ "${LAB_VLLM_MAX_MODEL_LEN:-auto}" == "auto" ]]; then
  DGX_MAX_CONTEXT_LEN=${DGX_MAX_CONTEXT_LEN:-0}
else
  DGX_MAX_CONTEXT_LEN=${DGX_MAX_CONTEXT_LEN:-${LAB_VLLM_MAX_MODEL_LEN:-131072}}
fi
DGX_MAX_DEPTH=${DGX_MAX_DEPTH:-1}
DGX_MAX_ITERATIONS=${DGX_MAX_ITERATIONS:-12}
DGX_RLM_REQUEST_TIMEOUT=${DGX_RLM_REQUEST_TIMEOUT:-45}
DGX_RLM_GENERATION_CAP=${DGX_RLM_GENERATION_CAP:-384}
DGX_RLM_MAX_TIMEOUT=${DGX_RLM_MAX_TIMEOUT:-60}
DGX_GPU_MEMORY_UTILIZATION=${DGX_GPU_MEMORY_UTILIZATION:-${LAB_VLLM_GPU_MEMORY_UTILIZATION:-0.90}}
DGX_FETCH_DATA=${DGX_FETCH_DATA:-auto}
DGX_BUILD_LAB=${DGX_BUILD_LAB:-1}
DGX_HEALTH_TIMEOUT=${DGX_HEALTH_TIMEOUT:-1800}
OUTPUT_ROOT=${OUTPUT_ROOT:-"local_rlm/outputs/${PROFILE_NAME}/logged_eval/${RUN_ID}"}

case "$DGX_FETCH_DATA" in
  auto | 0 | 1) ;;
  *) dgx_die "DGX_FETCH_DATA must be auto, 0, or 1" ;;
esac

COMPOSE_ARGS=(-f local_rlm/compose/base.yml -f local_rlm/compose/dgx.yml)
DATASETS=(s_niah longbench_codeqa)

dgx_log "Preflight"
dgx_preflight
dgx_build_lab_if_needed
dgx_fetch_data_if_needed "$DGX_FETCH_DATA" "${DATASETS[@]}"
mkdir -p "$OUTPUT_ROOT"

dgx_log "DGX Logged Eval"
cat <<EOF
profile:                 ${PROFILE_NAME}
models:                  ${DGX_LOGGED_MODELS:-configured dgx logged sweep}
context cap:             ${DGX_MAX_CONTEXT_LEN}
max depth:               ${DGX_MAX_DEPTH}
max iterations:          ${DGX_MAX_ITERATIONS}
rlm request timeout:     ${DGX_RLM_REQUEST_TIMEOUT}
rlm generation cap:      ${DGX_RLM_GENERATION_CAP}
rlm max timeout:         ${DGX_RLM_MAX_TIMEOUT}
gpu memory utilization:  ${DGX_GPU_MEMORY_UTILIZATION}
output root:             ${OUTPUT_ROOT}
EOF

command=(
  "$PYTHON_BIN" local_rlm/benchmarks/run_logged_model_sweep.py
  --profile "$PROFILE_NAME"
  --output-root "$OUTPUT_ROOT"
  --gpu-memory-utilization "$DGX_GPU_MEMORY_UTILIZATION"
  --max-depth "$DGX_MAX_DEPTH"
  --max-iterations "$DGX_MAX_ITERATIONS"
  --max-context-len "$DGX_MAX_CONTEXT_LEN"
  --rlm-request-timeout "$DGX_RLM_REQUEST_TIMEOUT"
  --rlm-generation-cap "$DGX_RLM_GENERATION_CAP"
  --rlm-max-timeout "$DGX_RLM_MAX_TIMEOUT"
  --health-timeout "$DGX_HEALTH_TIMEOUT"
)

if [[ -n "${DGX_LOGGED_MODELS:-}" ]]; then
  read -r -a LOGGED_MODELS <<< "$DGX_LOGGED_MODELS"
  for model_slug in "${LOGGED_MODELS[@]}"; do
    command+=(--model "$model_slug")
  done
fi

"${command[@]}"

dgx_log "Done"
printf 'Outputs: %s\n' "$OUTPUT_ROOT"
