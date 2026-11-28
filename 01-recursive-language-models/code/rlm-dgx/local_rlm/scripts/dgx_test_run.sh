#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Run a DGX-profile local RLM test against Dockerized vLLM.

Defaults are intentionally test-sized:
  - profile: dgx
  - model: value from local_rlm/configs/profiles/dgx.env
  - datasets: s_niah longbench_codeqa oolong oolong_pairs
  - mode: fallback
  - limit: 5 examples per dataset

Examples:
  bash local_rlm/scripts/dgx_test_run.sh

  DGX_MODEL=Qwen/Qwen2.5-32B-Instruct \
  DGX_MAX_NUM_SEQS=2 \
  bash local_rlm/scripts/dgx_test_run.sh

  DGX_MODEL=Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4 \
  DGX_MAX_NUM_SEQS=1 \
  DGX_DATASETS="s_niah longbench_codeqa" \
  DGX_LIMIT=0 \
  bash local_rlm/scripts/dgx_test_run.sh

Environment knobs:
  PROFILE_NAME                 default: dgx
  DGX_MODEL                    default: LAB_VLLM_MODEL from dgx.env
  DGX_MODEL_SLUG               default: derived from DGX_MODEL
  DGX_DATASETS                 default: s_niah longbench_codeqa oolong oolong_pairs
  DGX_MODE                     direct | rlm | both | fallback, default: fallback
  DGX_LIMIT                    examples per dataset; 0 means full selected datasets, default: 5
  DGX_SERVER_MAX_MODEL_LEN      vLLM --max-model-len; auto lets vLLM infer per-model max
  DGX_BENCHMARK_MAX_CONTEXT_LEN runner context cap; 0 disables cap, default: server max len or 0 for auto
  DGX_MAX_NUM_SEQS             default: LAB_VLLM_MAX_NUM_SEQS from dgx.env
  DGX_MAX_DEPTH                default: 2
  DGX_MAX_ITERATIONS           default: 12
  DGX_RLM_MAX_COMPLETION_TOKENS default: 384
  DGX_FETCH_DATA               auto | 1 | 0, default: auto
  DGX_BUILD_LAB                1 | 0, default: 1
  DGX_RECREATE_VLLM            1 | 0, default: 1
  DGX_STOP_AFTER               1 | 0, default: 0
  OUTPUT_ROOT                  default: local_rlm/outputs/dgx/test_runs/<timestamp>
EOF
}

log() {
  printf '\n== %s ==\n' "$*"
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}

slugify_model_name() {
  local raw=${1##*/}
  raw=${raw//./}
  raw=${raw//-/_}
  raw=${raw//__/_}
  raw=${raw%_}
  printf '%s' "${raw,,}"
}

dataset_path_ok() {
  case "$1" in
    s_niah)
      [[ -s Data_analysis/raw/s_niah/tasks.jsonl ]]
      ;;
    longbench_codeqa)
      [[ -s Data_analysis/raw/longbench_v2/codeqa/codeqa.jsonl ]]
      ;;
    oolong)
      [[ -s Data_analysis/raw/oolong/trec_coarse_paper_8k_to_1m.jsonl ]]
      ;;
    oolong_pairs)
      [[ -s Data_analysis/raw/oolong_pairs/pairs.jsonl && -s Data_analysis/raw/oolong_pairs/contexts.jsonl ]]
      ;;
    *)
      die "Unsupported DGX_DATASETS entry: $1"
      ;;
  esac
}

dataset_fetch_name() {
  case "$1" in
    s_niah) printf 's_niah' ;;
    longbench_codeqa) printf 'longbench_codeqa' ;;
    oolong | oolong_pairs) printf 'oolong' ;;
    *) die "Unsupported dataset for fetch: $1" ;;
  esac
}

append_unique() {
  local value=$1
  shift
  local existing
  for existing in "$@"; do
    [[ "$existing" == "$value" ]] && return 1
  done
  printf '%s' "$value"
}

wait_for_vllm() {
  local health_url=$1
  local timeout_seconds=$2
  local interval=5
  local attempts=$((timeout_seconds / interval))
  if (( attempts < 1 )); then
    attempts=1
  fi

  for _ in $(seq 1 "$attempts"); do
    if curl -fsS "$health_url" >/dev/null; then
      return 0
    fi
    sleep "$interval"
  done

  return 1
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
cd "${REPO_ROOT}"

PROFILE_NAME=${PROFILE_NAME:-dgx}
PROFILE_ENV="local_rlm/configs/profiles/${PROFILE_NAME}.env"
[[ -f "$PROFILE_ENV" ]] || die "Missing profile env file: $PROFILE_ENV"

set -a
source "$PROFILE_ENV"
set +a

RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}
DGX_MODEL=${DGX_MODEL:-${LAB_VLLM_MODEL:-Qwen/Qwen2.5-14B-Instruct}}
DGX_MODEL_SLUG=${DGX_MODEL_SLUG:-$(slugify_model_name "$DGX_MODEL")}
DGX_DATASETS=${DGX_DATASETS:-"s_niah longbench_codeqa oolong oolong_pairs"}
DGX_MODE=${DGX_MODE:-fallback}
DGX_LIMIT=${DGX_LIMIT:-5}
DGX_SERVER_MAX_MODEL_LEN=${DGX_SERVER_MAX_MODEL_LEN:-${LAB_VLLM_MAX_MODEL_LEN:-auto}}
if [[ "$DGX_SERVER_MAX_MODEL_LEN" == "auto" ]]; then
  DGX_BENCHMARK_MAX_CONTEXT_LEN=${DGX_BENCHMARK_MAX_CONTEXT_LEN:-0}
else
  DGX_BENCHMARK_MAX_CONTEXT_LEN=${DGX_BENCHMARK_MAX_CONTEXT_LEN:-$DGX_SERVER_MAX_MODEL_LEN}
fi
DGX_MAX_NUM_SEQS=${DGX_MAX_NUM_SEQS:-${LAB_VLLM_MAX_NUM_SEQS:-4}}
DGX_MAX_DEPTH=${DGX_MAX_DEPTH:-2}
DGX_MAX_ITERATIONS=${DGX_MAX_ITERATIONS:-12}
DGX_RLM_MAX_COMPLETION_TOKENS=${DGX_RLM_MAX_COMPLETION_TOKENS:-384}
DGX_FETCH_DATA=${DGX_FETCH_DATA:-auto}
DGX_BUILD_LAB=${DGX_BUILD_LAB:-1}
DGX_RECREATE_VLLM=${DGX_RECREATE_VLLM:-1}
DGX_STOP_AFTER=${DGX_STOP_AFTER:-0}
DGX_READINESS_TIMEOUT=${DGX_READINESS_TIMEOUT:-1800}
DGX_API_KEY=${DGX_API_KEY:-${VLLM_API_KEY:-EMPTY}}
DGX_BASE_URL=${DGX_BASE_URL:-${VLLM_BASE_URL:-http://vllm:8000/v1}}
DGX_HEALTH_URL=${DGX_HEALTH_URL:-${HOST_HEALTH_URL:-http://localhost:8000/health}}
OUTPUT_ROOT=${OUTPUT_ROOT:-"local_rlm/outputs/${PROFILE_NAME}/test_runs/${RUN_ID}"}
SUMMARY_CSV=${SUMMARY_CSV:-"${OUTPUT_ROOT}/summary.csv"}

case "$DGX_MODE" in
  direct | rlm | both | fallback) ;;
  *) die "DGX_MODE must be one of: direct, rlm, both, fallback" ;;
esac

case "$DGX_FETCH_DATA" in
  auto | 0 | 1) ;;
  *) die "DGX_FETCH_DATA must be auto, 0, or 1" ;;
esac

COMPOSE_ARGS=(
  -f local_rlm/compose/base.yml
  -f local_rlm/compose/dgx.yml
)

read -r -a DATASETS <<< "$DGX_DATASETS"
[[ "${#DATASETS[@]}" -gt 0 ]] || die "DGX_DATASETS resolved to no datasets."

log "Preflight"
require_cmd docker
require_cmd curl
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
  nvidia-smi topo -m || true
else
  printf 'WARNING: nvidia-smi not found on host. Continuing because Docker may still expose GPUs.\n'
fi
docker compose version

[[ -f Data_analysis/.env ]] || die "Missing Data_analysis/.env. Create it from Data_analysis/.env.example and set HF_TOKEN."
if ! grep -Eq '^(HF_TOKEN|hf_token|HUGGINGFACE_TOKEN|huggingface_token)=' Data_analysis/.env; then
  die "No HF token found in Data_analysis/.env. Add HF_TOKEN=... before running DGX tests."
fi

mkdir -p "$OUTPUT_ROOT"

log "Run Configuration"
cat <<EOF
profile:                 ${PROFILE_NAME}
model:                   ${DGX_MODEL}
model slug:              ${DGX_MODEL_SLUG}
datasets:                ${DGX_DATASETS}
mode:                    ${DGX_MODE}
limit:                   ${DGX_LIMIT}
server max model len:    ${DGX_SERVER_MAX_MODEL_LEN}
benchmark context cap:   ${DGX_BENCHMARK_MAX_CONTEXT_LEN}
max num seqs:            ${DGX_MAX_NUM_SEQS}
max depth:               ${DGX_MAX_DEPTH}
max iterations:          ${DGX_MAX_ITERATIONS}
rlm completion tokens:   ${DGX_RLM_MAX_COMPLETION_TOKENS}
output root:             ${OUTPUT_ROOT}
summary csv:             ${SUMMARY_CSV}
EOF

if [[ "$DGX_BUILD_LAB" == "1" ]]; then
  log "Build lab container"
  docker compose "${COMPOSE_ARGS[@]}" build lab
fi

missing_fetches=()
for dataset in "${DATASETS[@]}"; do
  if ! dataset_path_ok "$dataset"; then
    fetch_name=$(dataset_fetch_name "$dataset")
    if unique_value=$(append_unique "$fetch_name" "${missing_fetches[@]}"); then
      missing_fetches+=("$unique_value")
    fi
  fi
done

if [[ "${#missing_fetches[@]}" -gt 0 ]]; then
  if [[ "$DGX_FETCH_DATA" == "0" ]]; then
    die "Missing raw data for selected datasets. Re-run with DGX_FETCH_DATA=auto or DGX_FETCH_DATA=1."
  fi
  log "Fetch missing benchmark data"
  docker compose "${COMPOSE_ARGS[@]}" run --rm --no-deps lab \
    python Data_analysis/fetch_experiment_data.py --only "${missing_fetches[@]}"
elif [[ "$DGX_FETCH_DATA" == "1" ]]; then
  fetches=()
  for dataset in "${DATASETS[@]}"; do
    fetch_name=$(dataset_fetch_name "$dataset")
    if unique_value=$(append_unique "$fetch_name" "${fetches[@]}"); then
      fetches+=("$unique_value")
    fi
  done
  log "Refresh selected benchmark data"
  docker compose "${COMPOSE_ARGS[@]}" run --rm --no-deps lab \
    python Data_analysis/fetch_experiment_data.py --only "${fetches[@]}"
fi

export LAB_HARDWARE_PROFILE="$PROFILE_NAME"
export LAB_VLLM_MODEL="$DGX_MODEL"
export LAB_VLLM_MAX_MODEL_LEN="$DGX_SERVER_MAX_MODEL_LEN"
export LAB_VLLM_MAX_NUM_SEQS="$DGX_MAX_NUM_SEQS"
export VLLM_API_KEY="$DGX_API_KEY"
export VLLM_BASE_URL="$DGX_BASE_URL"

if [[ "$DGX_RECREATE_VLLM" == "1" ]]; then
  log "Start vLLM"
  docker compose "${COMPOSE_ARGS[@]}" up -d --force-recreate vllm
else
  log "Use existing vLLM"
fi

log "Wait for vLLM health"
if ! wait_for_vllm "$DGX_HEALTH_URL" "$DGX_READINESS_TIMEOUT"; then
  docker logs --tail 240 applied-ai-lab-vllm || true
  die "vLLM did not become healthy at ${DGX_HEALTH_URL}"
fi
printf 'vLLM is healthy at %s\n' "$DGX_HEALTH_URL"

run_files=()
for dataset in "${DATASETS[@]}"; do
  output_path="${OUTPUT_ROOT}/${dataset}_${DGX_MODEL_SLUG}_${DGX_MODE}"
  if [[ "$DGX_LIMIT" == "0" ]]; then
    output_path="${output_path}_full.jsonl"
  else
    output_path="${output_path}_limit${DGX_LIMIT}.jsonl"
  fi

  command=(
    docker compose "${COMPOSE_ARGS[@]}" run --rm --no-deps lab
    python local_rlm/benchmarks/run_local_benchmarks.py
    --profile "$PROFILE_NAME"
    --dataset "$dataset"
    --backend local_vllm
    --base-url "$DGX_BASE_URL"
    --api-key "$DGX_API_KEY"
    --base-model "$DGX_MODEL"
    --rlm-model "$DGX_MODEL"
    --mode "$DGX_MODE"
    --max-context-len "$DGX_BENCHMARK_MAX_CONTEXT_LEN"
    --max-depth "$DGX_MAX_DEPTH"
    --max-iterations "$DGX_MAX_ITERATIONS"
    --rlm-max-completion-tokens "$DGX_RLM_MAX_COMPLETION_TOKENS"
    --output "$output_path"
  )

  if [[ "$DGX_LIMIT" != "0" ]]; then
    command+=(--limit "$DGX_LIMIT")
  fi

  log "Run ${dataset}"
  "${command[@]}"
  run_files+=("$output_path")
done

if [[ "${#run_files[@]}" -gt 0 ]]; then
  log "Summarize"
  docker compose "${COMPOSE_ARGS[@]}" run --rm --no-deps lab \
    python local_rlm/benchmarks/summarize_local_runs.py \
      "${run_files[@]}" \
      --output "$SUMMARY_CSV"
fi

if [[ "$DGX_STOP_AFTER" == "1" ]]; then
  log "Stop vLLM"
  docker compose "${COMPOSE_ARGS[@]}" stop vllm
fi

log "Done"
printf 'Outputs: %s\n' "$OUTPUT_ROOT"
printf 'Summary: %s\n' "$SUMMARY_CSV"
