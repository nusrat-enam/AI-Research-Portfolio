#!/bin/sh
set -eu

if [ -z "${HF_TOKEN:-}" ]; then
  if [ -n "${hf_token:-}" ]; then
    export HF_TOKEN="${hf_token}"
  elif [ -n "${HUGGINGFACE_TOKEN:-}" ]; then
    export HF_TOKEN="${HUGGINGFACE_TOKEN}"
  elif [ -n "${huggingface_token:-}" ]; then
    export HF_TOKEN="${huggingface_token}"
  fi
fi

if [ -n "${HF_TOKEN:-}" ]; then
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi

if [ "${VLLM_USE_V1+x}" = "x" ] && [ -z "${VLLM_USE_V1}" ]; then
  export VLLM_USE_V1=0
fi

MODEL="${LAB_VLLM_MODEL:-${VLLM_MODEL:-Qwen/Qwen2.5-3B-Instruct}}"
API_KEY="${VLLM_API_KEY:-EMPTY}"
MAX_MODEL_LEN="${LAB_VLLM_MAX_MODEL_LEN:-${VLLM_MAX_MODEL_LEN:-auto}}"
GPU_MEMORY_UTILIZATION="${LAB_VLLM_GPU_MEMORY_UTILIZATION:-${VLLM_GPU_MEMORY_UTILIZATION:-0.92}}"
SEED="${LAB_VLLM_SEED:-${VLLM_SEED:-0}}"
GENERATION_CONFIG="${LAB_VLLM_GENERATION_CONFIG:-${VLLM_GENERATION_CONFIG:-vllm}}"
TENSOR_PARALLEL_SIZE="${LAB_VLLM_TENSOR_PARALLEL_SIZE:-${VLLM_TENSOR_PARALLEL_SIZE:-1}}"
PIPELINE_PARALLEL_SIZE="${LAB_VLLM_PIPELINE_PARALLEL_SIZE:-${VLLM_PIPELINE_PARALLEL_SIZE:-1}}"
DTYPE="${LAB_VLLM_DTYPE:-${VLLM_DTYPE:-}}"
MAX_NUM_SEQS="${LAB_VLLM_MAX_NUM_SEQS:-${VLLM_MAX_NUM_SEQS:-}}"
TOKENIZER_MODE="${LAB_VLLM_TOKENIZER_MODE:-${VLLM_TOKENIZER_MODE:-}}"
CONFIG_FORMAT="${LAB_VLLM_CONFIG_FORMAT:-${VLLM_CONFIG_FORMAT:-}}"
LOAD_FORMAT="${LAB_VLLM_LOAD_FORMAT:-${VLLM_LOAD_FORMAT:-}}"
CPU_OFFLOAD_GB="${LAB_VLLM_CPU_OFFLOAD_GB:-${VLLM_CPU_OFFLOAD_GB:-}}"
ENFORCE_EAGER="${LAB_VLLM_ENFORCE_EAGER:-${VLLM_ENFORCE_EAGER:-}}"
DISABLE_CUSTOM_ALL_REDUCE="${LAB_VLLM_DISABLE_CUSTOM_ALL_REDUCE:-${VLLM_DISABLE_CUSTOM_ALL_REDUCE:-}}"
ENABLE_CHUNKED_PREFILL="${LAB_VLLM_ENABLE_CHUNKED_PREFILL:-${VLLM_ENABLE_CHUNKED_PREFILL:-}}"
MAX_NUM_BATCHED_TOKENS="${LAB_VLLM_MAX_NUM_BATCHED_TOKENS:-${VLLM_MAX_NUM_BATCHED_TOKENS:-}}"
ENABLE_REASONING="${LAB_VLLM_ENABLE_REASONING:-${VLLM_ENABLE_REASONING:-}}"
REASONING_PARSER="${LAB_VLLM_REASONING_PARSER:-${VLLM_REASONING_PARSER:-}}"
MAX_MODEL_LEN_CAP="${LAB_VLLM_MAX_MODEL_LEN_CAP:-${VLLM_MAX_MODEL_LEN_CAP:-}}"

case "${MODEL}" in
  deepseek-ai/DeepSeek-R1-Distill-Llama-70B | meta-llama/Llama-3.3-70B-Instruct)
    MAX_MODEL_LEN_CAP="${MAX_MODEL_LEN_CAP:-65536}"
    DISABLE_CUSTOM_ALL_REDUCE="${DISABLE_CUSTOM_ALL_REDUCE:-1}"
    ENABLE_CHUNKED_PREFILL="${ENABLE_CHUNKED_PREFILL:-0}"
    ;;
esac

if [ -n "${MAX_MODEL_LEN_CAP}" ] && [ "${MAX_MODEL_LEN_CAP}" != "auto" ]; then
  case "${MAX_MODEL_LEN}" in
    "" | auto)
      MAX_MODEL_LEN="${MAX_MODEL_LEN_CAP}"
      ;;
    *[!0-9]*)
      echo "[start_vllm] ignoring non-numeric max model len: ${MAX_MODEL_LEN}" >&2
      ;;
    *)
      if [ "${MAX_MODEL_LEN}" -gt "${MAX_MODEL_LEN_CAP}" ]; then
        echo "[start_vllm] clamping max model len ${MAX_MODEL_LEN} to ${MAX_MODEL_LEN_CAP} for ${MODEL}" >&2
        MAX_MODEL_LEN="${MAX_MODEL_LEN_CAP}"
      fi
      ;;
  esac
fi

if [ -n "${LAB_VLLM_OVERRIDE_GENERATION_CONFIG:-}" ]; then
  OVERRIDE_GENERATION_CONFIG="${LAB_VLLM_OVERRIDE_GENERATION_CONFIG}"
elif [ -n "${VLLM_OVERRIDE_GENERATION_CONFIG:-}" ]; then
  OVERRIDE_GENERATION_CONFIG="${VLLM_OVERRIDE_GENERATION_CONFIG}"
else
  OVERRIDE_GENERATION_CONFIG='{"temperature":0.0,"top_p":1.0}'
fi

set -- \
  vllm serve "${MODEL}" \
  --host 0.0.0.0 \
  --port 8000 \
  --api-key "${API_KEY}" \
  --seed "${SEED}" \
  --generation-config "${GENERATION_CONFIG}" \
  --override-generation-config "${OVERRIDE_GENERATION_CONFIG}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --pipeline-parallel-size "${PIPELINE_PARALLEL_SIZE}"

if [ -n "${MAX_MODEL_LEN}" ] && [ "${MAX_MODEL_LEN}" != "auto" ]; then
  set -- "$@" --max-model-len "${MAX_MODEL_LEN}"
fi

if [ -n "${DTYPE}" ]; then
  set -- "$@" --dtype "${DTYPE}"
fi

if [ -n "${MAX_NUM_SEQS}" ]; then
  set -- "$@" --max-num-seqs "${MAX_NUM_SEQS}"
fi

if [ -n "${TOKENIZER_MODE}" ]; then
  set -- "$@" --tokenizer-mode "${TOKENIZER_MODE}"
fi

if [ -n "${CONFIG_FORMAT}" ]; then
  set -- "$@" --config-format "${CONFIG_FORMAT}"
fi

if [ -n "${LOAD_FORMAT}" ]; then
  set -- "$@" --load-format "${LOAD_FORMAT}"
fi

if [ -n "${CPU_OFFLOAD_GB}" ]; then
  set -- "$@" --cpu-offload-gb "${CPU_OFFLOAD_GB}"
fi

case "${DISABLE_CUSTOM_ALL_REDUCE}" in
  1 | true | True | TRUE | yes | Yes | YES)
    set -- "$@" --disable-custom-all-reduce
    ;;
esac

case "${ENABLE_CHUNKED_PREFILL}" in
  0 | false | False | FALSE | no | No | NO)
    set -- "$@" --enable-chunked-prefill False
    ;;
  1 | true | True | TRUE | yes | Yes | YES)
    set -- "$@" --enable-chunked-prefill
    ;;
esac

if [ -n "${MAX_NUM_BATCHED_TOKENS}" ]; then
  set -- "$@" --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
fi

case "${ENFORCE_EAGER}" in
  1 | true | True | TRUE | yes | Yes | YES)
    set -- "$@" --enforce-eager
    ;;
esac

case "${ENABLE_REASONING}" in
  1 | true | True | TRUE | yes | Yes | YES)
    set -- "$@" --enable-reasoning
    ;;
esac

if [ -n "${REASONING_PARSER}" ]; then
  set -- "$@" --reasoning-parser "${REASONING_PARSER}"
fi

echo "[start_vllm] model=${MODEL} max_model_len=${MAX_MODEL_LEN} gpu_memory_utilization=${GPU_MEMORY_UTILIZATION} tensor_parallel_size=${TENSOR_PARALLEL_SIZE} max_num_seqs=${MAX_NUM_SEQS:-unset} disable_custom_all_reduce=${DISABLE_CUSTOM_ALL_REDUCE:-unset} enable_chunked_prefill=${ENABLE_CHUNKED_PREFILL:-unset}" >&2

exec "$@"
