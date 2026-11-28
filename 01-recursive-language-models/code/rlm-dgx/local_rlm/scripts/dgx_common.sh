#!/usr/bin/env bash

dgx_log() {
  printf '\n== %s ==\n' "$*"
}

dgx_die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

dgx_repo_root() {
  local script_dir
  script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
  cd -- "${script_dir}/../.." && pwd
}

dgx_require_cmd() {
  command -v "$1" >/dev/null 2>&1 || dgx_die "Required command not found: $1"
}

dgx_default_python_bin() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    printf '%s' "$PYTHON_BIN"
  elif command -v python >/dev/null 2>&1; then
    printf 'python'
  elif command -v python3 >/dev/null 2>&1; then
    printf 'python3'
  else
    printf 'python'
  fi
}

dgx_slugify_model_name() {
  local raw=${1##*/}
  raw=${raw//./}
  raw=${raw//-/_}
  raw=${raw//__/_}
  raw=${raw%_}
  printf '%s' "${raw,,}"
}

dgx_dataset_path_ok() {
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
    hhn_mcqa)
      if [[ ! -s Data_analysis/raw/hhn_extension/hhn_mcqa.jsonl ]]; then
        dgx_die "Missing custom dataset for hhn_mcqa: Data_analysis/raw/hhn_extension/hhn_mcqa.jsonl"
      fi
      [[ -s Data_analysis/raw/hhn_extension/hhn_mcqa.jsonl ]]
      ;;
    *)
      dgx_die "Unsupported dataset: $1"
      ;;
  esac
}

dgx_dataset_fetch_name() {
  case "$1" in
    s_niah) printf 's_niah' ;;
    longbench_codeqa) printf 'longbench_codeqa' ;;
    oolong | oolong_pairs) printf 'oolong' ;;
    hhn_mcqa) dgx_die "hhn_mcqa is a custom dataset and cannot be fetched from Hugging Face. Ensure Data_analysis/raw/hhn_extension/hhn_mcqa.jsonl exists." ;;
    *) dgx_die "Unsupported dataset for fetch: $1" ;;
  esac
}

dgx_preflight() {
  dgx_require_cmd docker
  dgx_require_cmd curl
  dgx_require_cmd "$PYTHON_BIN"

  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
    nvidia-smi topo -m || true
  else
    printf 'WARNING: nvidia-smi not found on host. Continuing because Docker may still expose GPUs.\n'
  fi

  docker compose version

  [[ -f Data_analysis/.env ]] || dgx_die "Missing Data_analysis/.env. Create it from Data_analysis/.env.example and set HF_TOKEN."
  if ! grep -Eq '^(HF_TOKEN|hf_token|HUGGINGFACE_TOKEN|huggingface_token)=' Data_analysis/.env; then
    dgx_die "No HF token found in Data_analysis/.env. Add HF_TOKEN=... before running DGX evals."
  fi
}

dgx_build_lab_if_needed() {
  if [[ "$DGX_BUILD_LAB" == "1" ]]; then
    dgx_log "Build lab container"
    docker compose "${COMPOSE_ARGS[@]}" build lab
  fi
}

dgx_fetch_data_if_needed() {
  local fetch_mode=$1
  shift
  local datasets=("$@")
  local missing_fetches=()
  local refresh_fetches=()
  local dataset fetch_name

  for dataset in "${datasets[@]}"; do
    if ! dgx_dataset_path_ok "$dataset"; then
      fetch_name=$(dgx_dataset_fetch_name "$dataset")
      if [[ " ${missing_fetches[*]} " != *" ${fetch_name} "* ]]; then
        missing_fetches+=("$fetch_name")
      fi
    fi
  done

  if [[ "${#missing_fetches[@]}" -gt 0 ]]; then
    if [[ "$fetch_mode" == "0" ]]; then
      dgx_die "Missing raw data for selected datasets. Re-run with DGX_FETCH_DATA=auto or DGX_FETCH_DATA=1."
    fi
    dgx_log "Fetch missing benchmark data"
    docker compose "${COMPOSE_ARGS[@]}" run --rm --no-deps lab \
      python Data_analysis/fetch_experiment_data.py --only "${missing_fetches[@]}"
    return
  fi

  if [[ "$fetch_mode" == "1" ]]; then
    for dataset in "${datasets[@]}"; do
      fetch_name=$(dgx_dataset_fetch_name "$dataset")
      if [[ " ${refresh_fetches[*]} " != *" ${fetch_name} "* ]]; then
        refresh_fetches+=("$fetch_name")
      fi
    done

    dgx_log "Refresh selected benchmark data"
    docker compose "${COMPOSE_ARGS[@]}" run --rm --no-deps lab \
      python Data_analysis/fetch_experiment_data.py --only "${refresh_fetches[@]}"
  fi
}
