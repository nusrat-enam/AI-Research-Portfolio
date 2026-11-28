#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Run a one-case DGX smoke test for every selected weight-class model.

This wraps local_rlm/benchmarks/run_dgx_weight_class_eval.py with --limit 1 and
--fail-on-error, so each selected model is loaded by vLLM and answers at least
one benchmark example before you start the long evaluation.

Defaults:
  DGX_WEIGHT_CLASSES="8b 14b 32b 70b"
  DGX_DATASETS="s_niah"
  DGX_MODE=both
  DGX_CASE_LIMIT=1
  DGX_MAX_CONTEXT_LEN=0 when LAB_VLLM_MAX_MODEL_LEN=auto

Examples:
  bash local_rlm/scripts/dgx_weight_class_smoke.sh

  DGX_WEIGHT_CLASSES="70b" \
  VLLM_IMAGE=vllm/vllm-openai:v0.8.5 \
  bash local_rlm/scripts/dgx_weight_class_smoke.sh

Environment knobs:
  PROFILE_NAME            default: dgx
  PYTHON_BIN              default: python, falling back to python3
  DGX_WEIGHT_CLASSES      supported: 8b 14b 32b 70b 72b
  DGX_DATASETS            default: s_niah
  DGX_MODE                direct | rlm | both | fallback
  DGX_CASE_LIMIT          examples per dataset/model, default: 1
  DGX_MAX_CONTEXT_LEN     benchmark/server context cap; 0 disables benchmark cap and lets vLLM infer model max
  DGX_FETCH_DATA          auto | 1 | 0, default: auto
  DGX_BUILD_LAB           1 | 0, default: 1
  DGX_READINESS_TIMEOUT   default: 1800
  OUTPUT_ROOT             default: local_rlm/outputs/dgx/model_smoke/<timestamp>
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
DGX_WEIGHT_CLASSES=${DGX_WEIGHT_CLASSES:-"8b 14b 32b 70b"}
DGX_DATASETS=${DGX_DATASETS:-s_niah}
DGX_MODE=${DGX_MODE:-both}
if [[ "${LAB_VLLM_MAX_MODEL_LEN:-auto}" == "auto" ]]; then
  DGX_MAX_CONTEXT_LEN=${DGX_MAX_CONTEXT_LEN:-0}
else
  DGX_MAX_CONTEXT_LEN=${DGX_MAX_CONTEXT_LEN:-${LAB_VLLM_MAX_MODEL_LEN:-131072}}
fi
DGX_CASE_LIMIT=${DGX_CASE_LIMIT:-1}
DGX_FETCH_DATA=${DGX_FETCH_DATA:-auto}
DGX_BUILD_LAB=${DGX_BUILD_LAB:-1}
DGX_READINESS_TIMEOUT=${DGX_READINESS_TIMEOUT:-1800}
DGX_API_KEY=${DGX_API_KEY:-${VLLM_API_KEY:-EMPTY}}
OUTPUT_ROOT=${OUTPUT_ROOT:-"local_rlm/outputs/${PROFILE_NAME}/model_smoke/${RUN_ID}"}
SUMMARY_CSV=${SUMMARY_CSV:-"${OUTPUT_ROOT}/weight_class_smoke_summary.csv"}
MANIFEST_JSON=${MANIFEST_JSON:-"${OUTPUT_ROOT}/weight_class_smoke_manifest.json"}

case "$DGX_MODE" in
  direct | rlm | both | fallback) ;;
  *) dgx_die "DGX_MODE must be one of: direct, rlm, both, fallback" ;;
esac

case "$DGX_FETCH_DATA" in
  auto | 0 | 1) ;;
  *) dgx_die "DGX_FETCH_DATA must be auto, 0, or 1" ;;
esac

COMPOSE_ARGS=(-f local_rlm/compose/base.yml -f local_rlm/compose/dgx.yml)
read -r -a DATASETS <<< "$DGX_DATASETS"
read -r -a WEIGHT_CLASSES <<< "$DGX_WEIGHT_CLASSES"

dgx_log "Preflight"
dgx_preflight
dgx_build_lab_if_needed
dgx_fetch_data_if_needed "$DGX_FETCH_DATA" "${DATASETS[@]}"
mkdir -p "$OUTPUT_ROOT"

dgx_log "DGX Weight-Class Smoke"
cat <<EOF
profile:            ${PROFILE_NAME}
weight classes:     ${DGX_WEIGHT_CLASSES}
datasets:           ${DGX_DATASETS}
mode:               ${DGX_MODE}
case limit:         ${DGX_CASE_LIMIT}
context cap:        ${DGX_MAX_CONTEXT_LEN}
output root:        ${OUTPUT_ROOT}
summary csv:        ${SUMMARY_CSV}
manifest json:      ${MANIFEST_JSON}
EOF

command=(
  "$PYTHON_BIN" local_rlm/benchmarks/run_dgx_weight_class_eval.py
  --profile "$PROFILE_NAME"
  --benchmark-mode "$DGX_MODE"
  --max-context-len "$DGX_MAX_CONTEXT_LEN"
  --limit "$DGX_CASE_LIMIT"
  --skip-smoke
  --fail-on-error
  --readiness-timeout "$DGX_READINESS_TIMEOUT"
  --api-key "$DGX_API_KEY"
  --output-dir "$OUTPUT_ROOT"
  --summary-csv "$SUMMARY_CSV"
  --manifest "$MANIFEST_JSON"
  --datasets "${DATASETS[@]}"
)

for weight_class in "${WEIGHT_CLASSES[@]}"; do
  command+=(--weight-class "$weight_class")
done

"${command[@]}"

dgx_log "Done"
printf 'Outputs: %s\n' "$OUTPUT_ROOT"
printf 'Summary: %s\n' "$SUMMARY_CSV"
printf 'Manifest: %s\n' "$MANIFEST_JSON"
