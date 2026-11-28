from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from local_rlm.benchmarks.summarize_local_runs import iter_jsonl, summarize_mode, write_csv
from local_rlm.profiles import (
    build_compose_env,
    compose_file_args,
    default_local_runs_output_dir,
    effective_max_model_len,
    get_default_profile_name,
    get_profile,
    load_direct_sweep_models,
)

DEFAULT_DATASETS = ["s_niah", "longbench_codeqa", "oolong", "oolong_pairs"]
SUPPORTED_DATASETS = DEFAULT_DATASETS + ["hhn_mcqa"]
SMOKE_DATASETS = {"oolong", "oolong_pairs"}


def normalize_max_context_len(max_context_len: int | None) -> int | None:
    if max_context_len is not None and max_context_len <= 0:
        return None
    return max_context_len


def parse_dataset_limits(
    raw_limits: list[str],
    valid_datasets: set[str] | None = None,
) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for item in raw_limits:
        if "=" not in item:
            raise ValueError(f"Dataset limit must use DATASET=LIMIT, got: {item}")
        dataset, raw_limit = item.split("=", 1)
        dataset = dataset.strip()
        raw_limit = raw_limit.strip()
        if not dataset:
            raise ValueError(f"Dataset limit is missing a dataset name: {item}")
        if valid_datasets is not None and dataset not in valid_datasets:
            raise ValueError(
                f"Unknown dataset in dataset limit: {dataset}. "
                f"Expected one of: {', '.join(sorted(valid_datasets))}"
            )
        try:
            limit = int(raw_limit)
        except ValueError as exc:
            raise ValueError(
                f"Dataset limit for {dataset} must be an integer: {raw_limit}"
            ) from exc
        if limit <= 0:
            raise ValueError(f"Dataset limit for {dataset} must be greater than 0.")
        parsed[dataset] = limit
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local direct benchmark sweep against Dockerized vLLM.")
    parser.add_argument(
        "--profile",
        default=get_default_profile_name(),
        help="Hardware profile to use. Defaults to the existing single_gpu setup.",
    )
    parser.add_argument("--models", nargs="+", default=None, help="Models to test.")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, help="Datasets to run.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for JSONL outputs and summary files.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="CSV path for the aggregated summary table.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="JSON manifest path for run status details.",
    )
    parser.add_argument(
        "--max-context-len",
        type=int,
        default=None,
        help="Maximum known context length passed to the benchmark runner. Use 0 to disable the local cap.",
    )
    parser.add_argument(
        "--smoke-limit",
        type=int,
        default=5,
        help="Number of examples to use for smoke runs on the larger datasets.",
    )
    parser.add_argument(
        "--dataset-limit",
        action="append",
        default=[],
        metavar="DATASET=LIMIT",
        help=(
            "Deterministically subsample a full-run dataset to LIMIT examples, "
            "balanced across known context_len buckets when possible. "
            "Can be repeated, for example: --dataset-limit oolong=50 --dataset-limit oolong_pairs=50."
        ),
    )
    parser.add_argument(
        "--dataset-limit-seed",
        type=int,
        default=0,
        help="Shuffle seed used before applying balanced --dataset-limit caps.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Base URL passed to the benchmark runner inside the lab container.",
    )
    parser.add_argument(
        "--host-health-url",
        default=None,
        help="Host URL used to detect when the vLLM server is ready.",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("VLLM_API_KEY", "EMPTY"),
        help="API key passed to the benchmark runner and readiness checks.",
    )
    parser.add_argument(
        "--readiness-timeout",
        type=int,
        default=180,
        help="Maximum number of seconds to wait for vLLM readiness after a model switch.",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip smoke passes for the large datasets and go straight to full runs.",
    )
    args = parser.parse_args()
    profile = get_profile(args.profile)

    if args.models is None:
        args.models = load_direct_sweep_models(profile)
    else:
        args.models = [{"model": model_name, "serving_overrides": {}} for model_name in args.models]
    if args.output_dir is None:
        args.output_dir = default_local_runs_output_dir(profile)
    if args.summary_csv is None:
        args.summary_csv = args.output_dir / "local_direct_sweep_summary.csv"
    if args.manifest is None:
        args.manifest = args.output_dir / "local_direct_sweep_manifest.json"
    if args.max_context_len is None:
        args.max_context_len = profile.default_max_context_len
    args.max_context_len = normalize_max_context_len(args.max_context_len)
    if args.base_url is None:
        args.base_url = profile.default_base_url
    if args.host_health_url is None:
        args.host_health_url = profile.default_host_health_url
    try:
        args.dataset_limits = parse_dataset_limits(
            args.dataset_limit,
            valid_datasets=set(SUPPORTED_DATASETS),
        )
    except ValueError as exc:
        parser.error(str(exc))
    return args


def slugify_model_name(model_name: str) -> str:
    last_segment = model_name.split("/")[-1]
    normalized = last_segment.replace(".", "").replace("-", "_")
    normalized = normalized.replace("Instruct", "").strip("_")
    return normalized.lower()


def run_subprocess(
    command: list[str],
    cwd: Path,
    env: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True, check=False)


def run_subprocess_streaming(
    command: list[str],
    cwd: Path,
    env: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    output_parts: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        output_parts.append(line)
    return_code = process.wait()
    return subprocess.CompletedProcess(
        args=command,
        returncode=return_code,
        stdout="".join(output_parts),
        stderr="",
    )


def persist_state(
    manifest_path: Path,
    summary_csv_path: Path,
    manifest_entries: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    write_csv(summary_csv_path, summary_rows)


def switch_vllm_model(repo_root: Path, profile_name: str, env: dict[str, str]) -> tuple[bool, str]:
    profile = get_profile(profile_name)
    result = run_subprocess(
        [
            "docker",
            "compose",
            *compose_file_args(profile),
            "up",
            "-d",
            "--force-recreate",
            "vllm",
        ],
        cwd=repo_root,
        env=env,
    )
    output = "\n".join(filter(None, [result.stdout, result.stderr])).strip()
    return result.returncode == 0, output


def vllm_service_running(repo_root: Path, profile_name: str, env: dict[str, str]) -> bool:
    profile = get_profile(profile_name)
    result = run_subprocess(
        [
            "docker",
            "compose",
            *compose_file_args(profile),
            "ps",
            "--status",
            "running",
            "--services",
            "vllm",
        ],
        cwd=repo_root,
        env=env,
    )
    return result.returncode == 0 and "vllm" in result.stdout.split()


def vllm_logs(repo_root: Path, profile_name: str, env: dict[str, str]) -> str:
    profile = get_profile(profile_name)
    result = run_subprocess(
        ["docker", "logs", "--tail", "60", profile.vllm_container_name],
        cwd=repo_root,
        env=env,
    )
    return "\n".join(filter(None, [result.stdout, result.stderr])).strip()


def wait_for_vllm_ready(
    repo_root: Path,
    profile_name: str,
    env: dict[str, str],
    health_url: str,
    api_key: str,
    timeout_seconds: int,
) -> tuple[bool, str]:
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    deadline = time.monotonic() + timeout_seconds
    last_error = "server did not respond"
    while time.monotonic() < deadline:
        try:
            response = requests.get(health_url, headers=headers, timeout=10)
            if response.ok:
                return True, "ready"
            last_error = f"health returned {response.status_code}: {response.text[:200]}"
        except requests.RequestException as exc:
            last_error = str(exc)
            if not vllm_service_running(repo_root, profile_name, env):
                logs = vllm_logs(repo_root, profile_name, env)
                return False, f"vllm service exited during startup\n{logs}"
        time.sleep(2)
    return False, last_error


def benchmark_command(
    profile_name: str,
    dataset: str,
    output_path: Path,
    model_name: str,
    benchmark_mode: str,
    max_context_len: int | None,
    max_example_context_len: int | None,
    base_url: str,
    api_key: str,
    limit: int | None,
    shuffle: bool = False,
    seed: int | None = None,
    balanced_context_sample: bool = False,
) -> list[str]:
    profile = get_profile(profile_name)
    command = [
        "docker",
        "compose",
        *compose_file_args(profile),
        "run",
        "--rm",
        "--no-deps",
        "lab",
        "python",
        "local_rlm/benchmarks/run_local_benchmarks.py",
        "--dataset",
        dataset,
        "--backend",
        "local_vllm",
        "--base-url",
        base_url,
        "--api-key",
        api_key,
        "--base-model",
        model_name,
        "--mode",
        benchmark_mode,
        "--max-context-len",
        "0" if max_context_len is None else str(max_context_len),
        "--output",
        str(output_path),
    ]
    if max_example_context_len is not None:
        command.extend(["--max-example-context-len", str(max_example_context_len)])
    if limit is not None:
        command.extend(["--limit", str(limit)])
    if shuffle:
        command.append("--shuffle")
    if seed is not None:
        command.extend(["--seed", str(seed)])
    if balanced_context_sample:
        command.append("--balanced-context-sample")
    return command


def run_benchmark(
    repo_root: Path,
    profile_name: str,
    env: dict[str, str],
    dataset: str,
    output_path: Path,
    model_name: str,
    benchmark_mode: str,
    max_context_len: int | None,
    max_example_context_len: int | None,
    base_url: str,
    api_key: str,
    limit: int | None,
    stream_output: bool = False,
    shuffle: bool = False,
    seed: int | None = None,
    balanced_context_sample: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    command = benchmark_command(
        profile_name=profile_name,
        dataset=dataset,
        output_path=output_path,
        model_name=model_name,
        benchmark_mode=benchmark_mode,
        max_context_len=max_context_len,
        max_example_context_len=max_example_context_len,
        base_url=base_url,
        api_key=api_key,
        limit=limit,
        shuffle=shuffle,
        seed=seed,
        balanced_context_sample=balanced_context_sample,
    )
    run_fn = run_subprocess_streaming if stream_output else run_subprocess
    result = run_fn(
        command,
        cwd=repo_root,
        env=env,
    )
    elapsed = time.perf_counter() - started
    combined_output = "\n".join(filter(None, [result.stdout, result.stderr])).strip()
    return {
        "ok": result.returncode == 0,
        "duration_seconds": elapsed,
        "output": combined_output,
    }


def append_summary_rows(
    summaries: list[dict[str, Any]],
    path: Path,
    *,
    profile_name: str,
) -> None:
    if not path.exists():
        return
    rows = iter_jsonl(path)
    for mode in ("direct", "rlm"):
        if any(row.get(mode) is not None for row in rows):
            summary = summarize_mode(path, rows, mode)
            summary["profile"] = profile_name
            summaries.append(summary)


def main() -> int:
    args = parse_args()
    repo_root = REPO_ROOT
    args.output_dir.mkdir(parents=True, exist_ok=True)
    profile = get_profile(args.profile)

    manifest_entries: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for model_entry in args.models:
        model_name = str(model_entry["model"])
        serving_overrides = dict(model_entry.get("serving_overrides", {}))
        model_slug = slugify_model_name(model_name)
        effective_context_len = effective_max_model_len(serving_overrides, args.max_context_len)
        env_overrides = dict(serving_overrides)
        env_overrides["LAB_VLLM_MODEL"] = model_name
        if effective_context_len is not None:
            env_overrides["LAB_VLLM_MAX_MODEL_LEN"] = effective_context_len
        env = build_compose_env(
            profile,
            base_env=dict(os.environ),
            overrides=env_overrides,
        )

        switched, switch_output = switch_vllm_model(repo_root, args.profile, env)
        manifest_entries.append(
            {
                "kind": "model_switch",
                "profile": args.profile,
                "profile_metadata": profile.metadata,
                "model_name": model_name,
                "serving_overrides": serving_overrides,
                "ok": switched,
                "output": switch_output,
            }
        )
        persist_state(args.manifest, args.summary_csv, manifest_entries, summary_rows)
        if not switched:
            continue

        ready, readiness_message = wait_for_vllm_ready(
            repo_root,
            args.profile,
            env,
            args.host_health_url,
            args.api_key,
            args.readiness_timeout,
        )
        manifest_entries.append(
            {
                "kind": "readiness",
                "profile": args.profile,
                "profile_metadata": profile.metadata,
                "model_name": model_name,
                "serving_overrides": serving_overrides,
                "ok": ready,
                "message": readiness_message,
            }
        )
        persist_state(args.manifest, args.summary_csv, manifest_entries, summary_rows)
        if not ready:
            continue

        for dataset in args.datasets:
            if dataset in SMOKE_DATASETS and not args.skip_smoke:
                smoke_output = args.output_dir / f"{dataset}_{model_slug}_direct_smoke.jsonl"
                smoke_result = run_benchmark(
                    repo_root=repo_root,
                    profile_name=args.profile,
                    env=env,
                    dataset=dataset,
                    output_path=smoke_output,
                    model_name=model_name,
                    benchmark_mode="direct",
                    max_context_len=effective_context_len,
                    max_example_context_len=None,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    limit=args.smoke_limit,
                )
                manifest_entries.append(
                    {
                        "kind": "smoke_run",
                        "profile": args.profile,
                        "profile_metadata": profile.metadata,
                        "model_name": model_name,
                        "serving_overrides": serving_overrides,
                        "dataset": dataset,
                        "output_path": str(smoke_output),
                        **smoke_result,
                    }
                )
                if smoke_result["ok"]:
                    append_summary_rows(summary_rows, smoke_output, profile_name=args.profile)
                else:
                    persist_state(args.manifest, args.summary_csv, manifest_entries, summary_rows)
                    continue
                persist_state(args.manifest, args.summary_csv, manifest_entries, summary_rows)

            dataset_limit = args.dataset_limits.get(dataset)
            dataset_is_subsampled = dataset_limit is not None
            run_tag = (
                f"limit{dataset_limit}_balanced_seed{args.dataset_limit_seed}"
                if dataset_is_subsampled
                else "seed0"
            )
            full_output = args.output_dir / f"{dataset}_{model_slug}_direct_{run_tag}.jsonl"
            full_result = run_benchmark(
                repo_root=repo_root,
                profile_name=args.profile,
                env=env,
                dataset=dataset,
                output_path=full_output,
                model_name=model_name,
                benchmark_mode="direct",
                max_context_len=effective_context_len,
                max_example_context_len=None,
                base_url=args.base_url,
                api_key=args.api_key,
                limit=dataset_limit,
                shuffle=dataset_is_subsampled,
                seed=args.dataset_limit_seed if dataset_is_subsampled else None,
                balanced_context_sample=dataset_is_subsampled,
            )
            manifest_entries.append(
                {
                    "kind": "full_run",
                    "profile": args.profile,
                    "profile_metadata": profile.metadata,
                    "model_name": model_name,
                    "serving_overrides": serving_overrides,
                    "dataset": dataset,
                    "limit": dataset_limit,
                    "shuffle": dataset_is_subsampled,
                    "balanced_context_sample": dataset_is_subsampled,
                    "subsample_seed": args.dataset_limit_seed if dataset_is_subsampled else None,
                    "output_path": str(full_output),
                    **full_result,
                }
            )
            if full_result["ok"]:
                append_summary_rows(summary_rows, full_output, profile_name=args.profile)
            persist_state(args.manifest, args.summary_csv, manifest_entries, summary_rows)

    persist_state(args.manifest, args.summary_csv, manifest_entries, summary_rows)

    for row in summary_rows:
        accuracy = "n/a" if row["accuracy"] is None else f"{row['accuracy']:.3f}"
        print(
            f"{row['dataset']} {row['model_slug'] or 'unknown-model'} {row['mode']} "
            f"accuracy={accuracy} runnable={row['runnable_rows']}/{row['total_rows']} "
            f"skipped={row['skipped_rows']}"
        )

    print(f"Wrote summary CSV to {args.summary_csv}")
    print(f"Wrote manifest JSON to {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
