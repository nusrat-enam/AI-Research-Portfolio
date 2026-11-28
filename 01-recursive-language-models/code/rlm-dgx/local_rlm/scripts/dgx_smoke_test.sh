#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
cd "${REPO_ROOT}"

PROFILE_NAME=${PROFILE_NAME:-dgx}
DGX_MODEL=${DGX_MODEL:-Qwen/Qwen2-72B-Instruct-GPTQ-Int4}
DGX_MODEL_SLUG=${DGX_MODEL_SLUG:-qwen2_72b_gptq}
DGX_MAX_NUM_SEQS=${DGX_MAX_NUM_SEQS:-1}
DGX_MAX_CONTEXT_LEN=${DGX_MAX_CONTEXT_LEN:-0}
DGX_LIMIT=${DGX_LIMIT:-3}
DGX_DATASET=${DGX_DATASET:-s_niah}
OUTPUT_PATH=${OUTPUT_PATH:-local_rlm/outputs/dgx/runs/smoke_${DGX_MODEL_SLUG}.jsonl}
SUMMARY_CSV=${SUMMARY_CSV:-local_rlm/outputs/dgx/runs/smoke_${DGX_MODEL_SLUG}_summary.csv}

COMPOSE_ARGS=(
  -f local_rlm/compose/base.yml
  -f local_rlm/compose/dgx.yml
)

echo "== Load ${PROFILE_NAME} profile =="
set -a
source "local_rlm/configs/profiles/${PROFILE_NAME}.env"
set +a

if [[ ! -f Data_analysis/.env ]]; then
  echo "Missing Data_analysis/.env"
  echo "Create it from Data_analysis/.env.example and set HF_TOKEN first."
  exit 1
fi

if ! grep -q '^HF_TOKEN=' Data_analysis/.env; then
  echo "HF_TOKEN is missing in Data_analysis/.env"
  exit 1
fi

echo "== Build lab container =="
docker compose "${COMPOSE_ARGS[@]}" build lab

echo "== Start vLLM model ${DGX_MODEL} =="
export LAB_VLLM_MODEL="${DGX_MODEL}"
export LAB_VLLM_MAX_NUM_SEQS="${DGX_MAX_NUM_SEQS}"

docker compose "${COMPOSE_ARGS[@]}" up -d --force-recreate vllm

echo "== Wait for vLLM health =="
for _ in $(seq 1 180); do
  if curl -fsS http://localhost:8000/health >/dev/null; then
    echo "vLLM is healthy"
    break
  fi
  sleep 5
done

if ! curl -fsS http://localhost:8000/health >/dev/null; then
  echo "vLLM did not become healthy in time"
  docker logs --tail 200 applied-ai-lab-vllm || true
  exit 1
fi

echo "== Run smoke benchmark =="
docker compose "${COMPOSE_ARGS[@]}" run --rm --no-deps lab \
  python local_rlm/benchmarks/run_local_benchmarks.py \
    --profile "${PROFILE_NAME}" \
    --dataset "${DGX_DATASET}" \
    --backend local_vllm \
    --base-model "${DGX_MODEL}" \
    --rlm-model "${DGX_MODEL}" \
    --mode fallback \
    --max-context-len "${DGX_MAX_CONTEXT_LEN}" \
    --limit "${DGX_LIMIT}" \
    --output "${OUTPUT_PATH}"

echo "== Summarize =="
docker compose "${COMPOSE_ARGS[@]}" run --rm --no-deps lab \
  python local_rlm/benchmarks/summarize_local_runs.py \
    "${OUTPUT_PATH}" \
    --output "${SUMMARY_CSV}"

echo "== Done =="
echo "Smoke output: ${OUTPUT_PATH}"
echo "Summary CSV: ${SUMMARY_CSV}"
