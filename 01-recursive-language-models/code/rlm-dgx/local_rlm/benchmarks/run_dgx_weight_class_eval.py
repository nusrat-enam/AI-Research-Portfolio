from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from local_rlm.benchmarks.run_local_direct_sweep import (
    append_summary_rows,
    persist_state,
    parse_dataset_limits,
    run_benchmark,
    switch_vllm_model,
    wait_for_vllm_ready,
)
from local_rlm.profiles import (
    build_compose_env,
    default_local_runs_output_dir,
    effective_max_model_len,
    get_profile,
    load_logged_sweep_candidates,
)

WEIGHT_CLASS_TO_SLUGS = {
    "8b": ("qwen25_7b",),
    "14b": ("qwen25_14b",),
    "32b": ("qwen25_32b",),
    "70b": ("llama33_70b", "deepseek_r1_distill_llama_70b"),
    "72b": ("qwen25_72b_gptq_int4",),
}
WEIGHT_CLASS_TO_MODEL_MAX_CONTEXT_LEN = {
    "8b": 32_768,
    "14b": 32_768,
    "32b": 32_768,
    "70b": 131_072,
    "72b": 131_072,
}
CONTEXT_LENGTH_BUCKETS = (
    1_024,
    2_048,
    4_096,
    8_192,
    16_384,
    32_768,
    65_536,
    131_072,
    262_144,
    524_288,
    1_048_576,
)
DEFAULT_WEIGHT_CLASSES = ["8b", "14b", "32b", "70b"]
DEFAULT_DATASETS = ["s_niah", "longbench_codeqa", "oolong", "oolong_pairs"]
SUPPORTED_DATASETS = DEFAULT_DATASETS + ["hhn_mcqa"]
SMOKE_DATASETS = {"oolong", "oolong_pairs"}


@dataclass(frozen=True)
class EvalCandidate:
    weight_class: str
    slug: str
    model: str
    notes: tuple[str, ...]
    serving_overrides: dict[str, str]


def normalize_max_context_len(max_context_len: int | None) -> int | None:
    if max_context_len is not None and max_context_len <= 0:
        return None
    return max_context_len


def next_context_bucket_above(max_context_len: int) -> int | None:
    for bucket in CONTEXT_LENGTH_BUCKETS:
        if bucket > max_context_len:
            return bucket
    return None


def candidate_model_max_context_len(
    candidate: EvalCandidate,
    server_max_model_len: int | None,
) -> int:
    if server_max_model_len is not None:
        return server_max_model_len
    return WEIGHT_CLASS_TO_MODEL_MAX_CONTEXT_LEN[candidate.weight_class]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a DGX profile evaluation across several model weight classes."
    )
    parser.add_argument("--profile", default="dgx")
    parser.add_argument(
        "--weight-class",
        action="append",
        dest="weight_classes",
        choices=sorted(WEIGHT_CLASS_TO_SLUGS),
        default=[],
        help="Weight class to run. Can be repeated. Defaults to 8b, 14b, 32b, and 70b.",
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--summary-csv", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--benchmark-mode",
        choices=["direct", "rlm", "both", "fallback"],
        default="fallback",
        help="Benchmark mode passed through to run_local_benchmarks.py. Defaults to direct-then-RLM fallback.",
    )
    parser.add_argument(
        "--max-context-len",
        type=int,
        default=0,
        help="Benchmark-side context cap. Use 0 to disable the local cap.",
    )
    parser.add_argument("--smoke-limit", type=int, default=5)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum examples per dataset/model for the main run. Useful for preflight smoke tests.",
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
        "--skip-smoke",
        action="store_true",
        help="Skip smoke passes for the large datasets and go straight to full runs.",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Return a nonzero exit code if any selected model switch, readiness check, or benchmark run fails.",
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--host-health-url", default=None)
    parser.add_argument("--api-key", default=os.getenv("VLLM_API_KEY", "EMPTY"))
    parser.add_argument("--readiness-timeout", type=int, default=1800)
    args = parser.parse_args()

    profile = get_profile(args.profile)
    if args.output_dir is None:
        args.output_dir = default_local_runs_output_dir(profile) / "weight_class_eval"
    if args.summary_csv is None:
        args.summary_csv = args.output_dir / "weight_class_eval_summary.csv"
    if args.manifest is None:
        args.manifest = args.output_dir / "weight_class_eval_manifest.json"
    args.max_context_len = normalize_max_context_len(args.max_context_len)
    if args.limit is not None and args.limit <= 0:
        args.limit = None
    if args.base_url is None:
        args.base_url = profile.default_base_url
    if args.host_health_url is None:
        args.host_health_url = profile.default_host_health_url
    if not args.weight_classes:
        args.weight_classes = list(DEFAULT_WEIGHT_CLASSES)
    try:
        args.dataset_limits = parse_dataset_limits(
            args.dataset_limit,
            valid_datasets=set(SUPPORTED_DATASETS),
        )
    except ValueError as exc:
        parser.error(str(exc))
    return args


def load_candidates(profile_name: str, weight_classes: list[str]) -> list[EvalCandidate]:
    profile = get_profile(profile_name)
    configured_candidates = {
        str(item["slug"]): item for item in load_logged_sweep_candidates(profile)
    }
    selected: list[EvalCandidate] = []
    for weight_class in weight_classes:
        for slug in WEIGHT_CLASS_TO_SLUGS[weight_class]:
            item = configured_candidates[slug]
            selected.append(
                EvalCandidate(
                    weight_class=weight_class,
                    slug=slug,
                    model=str(item["model"]),
                    notes=tuple(str(note) for note in item.get("notes", [])),
                    serving_overrides={
                        str(key): str(value)
                        for key, value in item.get("serving_overrides", {}).items()
                    },
                )
            )
    return selected


def output_mode_tag(benchmark_mode: str) -> str:
    if benchmark_mode in {"both", "fallback"}:
        return "both"
    return benchmark_mode


def append_candidate_summary_rows(
    summary_rows: list[dict[str, Any]],
    output_path: Path,
    *,
    profile_name: str,
    candidate: EvalCandidate,
) -> None:
    start_index = len(summary_rows)
    append_summary_rows(summary_rows, output_path, profile_name=profile_name)
    for row in summary_rows[start_index:]:
        row["weight_class"] = candidate.weight_class
        row["candidate_slug"] = candidate.slug
        row["model_name"] = candidate.model


def main() -> int:
    args = parse_args()
    profile = get_profile(args.profile)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    candidates = load_candidates(args.profile, list(args.weight_classes))
    manifest_entries: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    had_failure = False

    for index, candidate in enumerate(candidates, start=1):
        server_max_model_len = effective_max_model_len(
            candidate.serving_overrides,
            args.max_context_len,
        )
        model_max_context_len = candidate_model_max_context_len(candidate, server_max_model_len)
        max_example_context_len = model_max_context_len
        print(
            f"[{index}/{len(candidates)}] weight_class={candidate.weight_class} "
            f"slug={candidate.slug} model={candidate.model} "
            f"server_max_model_len={server_max_model_len} "
            f"model_max_context_len={model_max_context_len} "
            f"max_example_context_len={max_example_context_len}",
            flush=True,
        )

        env_overrides = dict(candidate.serving_overrides)
        env_overrides["LAB_VLLM_MODEL"] = candidate.model
        if server_max_model_len is not None:
            env_overrides["LAB_VLLM_MAX_MODEL_LEN"] = server_max_model_len
        env = build_compose_env(profile, base_env=dict(os.environ), overrides=env_overrides)

        print(
            f"  -> switching vLLM model to {candidate.model} "
            f"(serving_overrides={candidate.serving_overrides or {}})",
            flush=True,
        )
        switched, switch_output = switch_vllm_model(REPO_ROOT, args.profile, env)
        print(
            f"  <- model switch {'ok' if switched else 'failed'}",
            flush=True,
        )
        manifest_entries.append(
            {
                "kind": "model_switch",
                "profile": args.profile,
                "profile_metadata": profile.metadata,
                "weight_class": candidate.weight_class,
                "slug": candidate.slug,
                "model_name": candidate.model,
                "serving_overrides": candidate.serving_overrides,
                "server_max_model_len": server_max_model_len,
                "model_max_context_len": model_max_context_len,
                "max_example_context_len": max_example_context_len,
                "ok": switched,
                "output": switch_output,
            }
        )
        persist_state(args.manifest, args.summary_csv, manifest_entries, summary_rows)
        if not switched:
            had_failure = True
            continue

        print(
            f"  -> waiting for vLLM readiness "
            f"(timeout={args.readiness_timeout}s, health={args.host_health_url})",
            flush=True,
        )
        ready, readiness_message = wait_for_vllm_ready(
            REPO_ROOT,
            args.profile,
            env,
            args.host_health_url,
            args.api_key,
            args.readiness_timeout,
        )
        print(
            f"  <- readiness {'ok' if ready else 'failed'}: {readiness_message}",
            flush=True,
        )
        manifest_entries.append(
            {
                "kind": "readiness",
                "profile": args.profile,
                "profile_metadata": profile.metadata,
                "weight_class": candidate.weight_class,
                "slug": candidate.slug,
                "model_name": candidate.model,
                "serving_overrides": candidate.serving_overrides,
                "server_max_model_len": server_max_model_len,
                "model_max_context_len": model_max_context_len,
                "max_example_context_len": max_example_context_len,
                "ok": ready,
                "message": readiness_message,
            }
        )
        persist_state(args.manifest, args.summary_csv, manifest_entries, summary_rows)
        if not ready:
            had_failure = True
            continue

        for dataset in args.datasets:
            output_prefix = f"{dataset}_{candidate.weight_class}_{candidate.slug}"
            mode_tag = output_mode_tag(args.benchmark_mode)
            dataset_limit = args.dataset_limits.get(dataset, args.limit)
            dataset_is_subsampled = dataset in args.dataset_limits
            if dataset_is_subsampled:
                run_tag = f"limit{dataset_limit}_balanced_seed{args.dataset_limit_seed}"
            elif args.limit is not None:
                run_tag = f"limit{args.limit}"
            else:
                run_tag = "seed0"

            if dataset in SMOKE_DATASETS and not args.skip_smoke:
                smoke_output = args.output_dir / f"{output_prefix}_{mode_tag}_smoke.jsonl"
                print(
                    f"  -> smoke dataset={dataset} mode={args.benchmark_mode} "
                    f"limit={args.smoke_limit} output={smoke_output}",
                    flush=True,
                )
                smoke_result = run_benchmark(
                    repo_root=REPO_ROOT,
                    profile_name=args.profile,
                    env=env,
                    dataset=dataset,
                    output_path=smoke_output,
                    model_name=candidate.model,
                    benchmark_mode=args.benchmark_mode,
                    max_context_len=server_max_model_len,
                    max_example_context_len=max_example_context_len,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    limit=args.smoke_limit,
                    stream_output=True,
                )
                print(
                    f"  <- smoke dataset={dataset} "
                    f"{'ok' if smoke_result['ok'] else 'failed'} "
                    f"duration={smoke_result['duration_seconds']:.1f}s",
                    flush=True,
                )
                manifest_entries.append(
                    {
                        "kind": "smoke_run",
                        "profile": args.profile,
                        "profile_metadata": profile.metadata,
                        "weight_class": candidate.weight_class,
                        "slug": candidate.slug,
                        "model_name": candidate.model,
                        "benchmark_mode": args.benchmark_mode,
                        "serving_overrides": candidate.serving_overrides,
                        "server_max_model_len": server_max_model_len,
                        "model_max_context_len": model_max_context_len,
                        "max_example_context_len": max_example_context_len,
                        "dataset": dataset,
                        "output_path": str(smoke_output),
                        **smoke_result,
                    }
                )
                if smoke_result["ok"]:
                    append_candidate_summary_rows(
                        summary_rows,
                        smoke_output,
                        profile_name=args.profile,
                        candidate=candidate,
                    )
                persist_state(args.manifest, args.summary_csv, manifest_entries, summary_rows)
                if not smoke_result["ok"]:
                    had_failure = True
                    continue

            full_output = args.output_dir / f"{output_prefix}_{mode_tag}_{run_tag}.jsonl"
            print(
                f"  -> full dataset={dataset} mode={args.benchmark_mode} "
                f"limit={dataset_limit if dataset_limit is not None else 'all'} "
                f"shuffle={dataset_is_subsampled} "
                f"balanced_context_sample={dataset_is_subsampled} "
                f"seed={args.dataset_limit_seed if dataset_is_subsampled else 'n/a'} "
                f"output={full_output}",
                flush=True,
            )
            full_result = run_benchmark(
                repo_root=REPO_ROOT,
                profile_name=args.profile,
                env=env,
                dataset=dataset,
                output_path=full_output,
                model_name=candidate.model,
                benchmark_mode=args.benchmark_mode,
                max_context_len=server_max_model_len,
                max_example_context_len=max_example_context_len,
                base_url=args.base_url,
                api_key=args.api_key,
                limit=dataset_limit,
                stream_output=True,
                shuffle=dataset_is_subsampled,
                seed=args.dataset_limit_seed if dataset_is_subsampled else None,
                balanced_context_sample=dataset_is_subsampled,
            )
            print(
                f"  <- full dataset={dataset} "
                f"{'ok' if full_result['ok'] else 'failed'} "
                f"duration={full_result['duration_seconds']:.1f}s",
                flush=True,
            )
            manifest_entries.append(
                {
                    "kind": "full_run",
                    "profile": args.profile,
                    "profile_metadata": profile.metadata,
                    "weight_class": candidate.weight_class,
                    "slug": candidate.slug,
                    "model_name": candidate.model,
                    "benchmark_mode": args.benchmark_mode,
                    "serving_overrides": candidate.serving_overrides,
                    "server_max_model_len": server_max_model_len,
                    "model_max_context_len": model_max_context_len,
                    "max_example_context_len": max_example_context_len,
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
                append_candidate_summary_rows(
                    summary_rows,
                    full_output,
                    profile_name=args.profile,
                    candidate=candidate,
                )
            else:
                had_failure = True
            persist_state(args.manifest, args.summary_csv, manifest_entries, summary_rows)

    print(f"Wrote DGX weight-class outputs to {args.output_dir}", flush=True)
    print(f"Wrote DGX weight-class summary to {args.summary_csv}", flush=True)
    print(f"Wrote DGX weight-class manifest to {args.manifest}", flush=True)
    if args.fail_on_error and had_failure:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
