from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nbformat
from nbformat.v4 import new_markdown_cell
from local_rlm.profiles import (
    build_compose_env,
    compose_file_args,
    default_local_runs_output_dir,
    effective_max_model_len,
    get_default_profile_name,
    get_profile,
    load_logged_sweep_candidates,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR_PATH = REPO_ROOT / "local_rlm" / "benchmarks" / "generate_logged_inspection.py"


@dataclass(frozen=True)
class Candidate:
    slug: str
    model: str
    notes: tuple[str, ...] = ()
    serving_overrides: dict[str, str] | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a logged multi-model local sweep with direct and RLM traces.")
    parser.add_argument("--profile", default=get_default_profile_name())
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Directory for per-model raw JSON, notebooks, and sweep summaries.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="vLLM GPU memory utilization used when recreating the service.",
    )
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=12)
    parser.add_argument(
        "--max-context-len",
        type=int,
        default=None,
        help="Benchmark-side context cap. Use 0 to disable the local cap.",
    )
    parser.add_argument("--rlm-request-timeout", type=int, default=45)
    parser.add_argument("--rlm-generation-cap", type=int, default=384)
    parser.add_argument("--rlm-max-timeout", type=int, default=60)
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        default=[],
        help="Optional slug filter. Can be repeated. Defaults to all candidates.",
    )
    parser.add_argument(
        "--health-timeout",
        type=int,
        default=900,
        help="Seconds to wait for the vLLM service to become healthy after a model switch.",
    )
    args = parser.parse_args()
    profile = get_profile(args.profile)
    if args.output_root is None:
        args.output_root = default_local_runs_output_dir(profile) / "model_sweep_depth1"
    if args.gpu_memory_utilization is None:
        args.gpu_memory_utilization = profile.default_gpu_memory_utilization
    if args.max_context_len is None:
        args.max_context_len = profile.default_max_context_len
    if args.max_context_len is not None and args.max_context_len <= 0:
        args.max_context_len = None
    return args


def run_command(
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    capture_output: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=capture_output,
        check=check,
    )


def load_candidates(profile_name: str) -> tuple[Candidate, ...]:
    profile = get_profile(profile_name)
    payload = load_logged_sweep_candidates(profile)
    return tuple(
        Candidate(
            slug=str(item["slug"]),
            model=str(item["model"]),
            notes=tuple(str(note) for note in item.get("notes", [])),
            serving_overrides={
                str(key): str(value) for key, value in item.get("serving_overrides", {}).items()
            },
        )
        for item in payload
    )


def recreate_vllm(
    candidate: Candidate,
    args: argparse.Namespace,
    base_env: dict[str, str],
    effective_context_len: int | None,
) -> dict[str, str]:
    profile = get_profile(args.profile)
    env_overrides = dict(candidate.serving_overrides or {})
    env_overrides["LAB_VLLM_MODEL"] = candidate.model
    if effective_context_len is not None:
        env_overrides["LAB_VLLM_MAX_MODEL_LEN"] = effective_context_len
    env_overrides["LAB_VLLM_GPU_MEMORY_UTILIZATION"] = args.gpu_memory_utilization
    env = build_compose_env(
        profile,
        base_env=base_env,
        overrides=env_overrides,
    )
    run_command(
        [
            "docker",
            "compose",
            *compose_file_args(profile),
            "up",
            "-d",
            "--force-recreate",
            "vllm",
        ],
        env=env,
        capture_output=False,
    )
    return env


def read_vllm_logs_tail(profile_name: str, env: dict[str, str], lines: int = 200) -> str:
    profile = get_profile(profile_name)
    result = run_command(
        ["docker", "logs", "--tail", str(lines), profile.vllm_container_name],
        env=env,
        capture_output=True,
        check=False,
    )
    return (result.stdout or "") + (result.stderr or "")


def wait_for_vllm(args: argparse.Namespace, env: dict[str, str]) -> None:
    profile = get_profile(args.profile)
    deadline = time.monotonic() + args.health_timeout
    while time.monotonic() < deadline:
        ps_result = run_command(
            [
                "docker",
                "ps",
                "--filter",
                f"name={profile.vllm_container_name}",
                "--format",
                "{{.Status}}",
            ],
            env=env,
            capture_output=True,
            check=False,
        )
        status_text = (ps_result.stdout or "").strip()
        if not status_text:
            raise RuntimeError("vLLM container exited before becoming healthy.")

        probe = run_command(
            [
                "docker",
                "compose",
                *compose_file_args(profile),
                "run",
                "--rm",
                "--no-deps",
                "lab",
                "python",
                "-c",
                (
                    "import requests; "
                    "r = requests.get('http://vllm:8000/health', timeout=10); "
                    "print(r.status_code)"
                ),
            ],
            env=env,
            capture_output=True,
            check=False,
        )
        if probe.returncode == 0 and "200" in (probe.stdout or ""):
            return
        time.sleep(5)
    raise TimeoutError("Timed out waiting for vLLM health check to succeed.")


def build_paths(output_root: Path, slug: str) -> dict[str, Path]:
    return {
        "raw": output_root / f"{slug}_inspection_raw.json",
        "notebook": output_root / f"{slug}_inspection.ipynb",
    }


def prepend_notebook_metadata(notebook_path: Path, heading_lines: list[str]) -> None:
    nb = nbformat.read(notebook_path, as_version=4)
    nb.cells.insert(0, new_markdown_cell("\n".join(heading_lines)))
    nbformat.write(nb, notebook_path)


def write_failure_artifacts(
    *,
    candidate: Candidate,
    paths: dict[str, Path],
    config: dict[str, Any],
    stage: str,
    error_message: str,
    logs_tail: str,
) -> None:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "failed",
        "failure_stage": stage,
        "candidate": {"slug": candidate.slug, "model": candidate.model, "notes": list(candidate.notes)},
        "candidate_serving_overrides": candidate.serving_overrides or {},
        "config": config,
        "error_message": error_message,
        "vllm_logs_tail": logs_tail,
        "records": [],
        "summaries": {},
    }
    paths["raw"].write_text(json.dumps(payload, indent=2), encoding="utf-8")
    nb = nbformat.v4.new_notebook(
        cells=[
            new_markdown_cell(
                "\n".join(
                    [
                        f"# Logged Sweep Failure: `{candidate.slug}`",
                        "",
                        f"Model: `{candidate.model}`",
                        f"Failure stage: `{stage}`",
                        f"Generated at: `{payload['generated_at']}`",
                        "",
                        "## Error",
                        "",
                        f"```text\n{error_message}\n```",
                        "",
                        "## Candidate Notes",
                        "",
                        *[f"- {note}" for note in candidate.notes],
                        "",
                        "## vLLM Log Tail",
                        "",
                        f"```text\n{logs_tail}\n```",
                    ]
                )
            )
        ],
        metadata={"language_info": {"name": "python"}},
    )
    nbformat.write(nb, paths["notebook"])


def run_generator(
    candidate: Candidate,
    args: argparse.Namespace,
    paths: dict[str, Path],
    env: dict[str, str],
    effective_context_len: int | None,
) -> None:
    profile = get_profile(args.profile)
    run_command(
        [
            "docker",
            "compose",
            *compose_file_args(profile),
            "run",
            "--rm",
            "--no-deps",
            "lab",
            "python",
            str(GENERATOR_PATH.relative_to(REPO_ROOT)),
            "--profile",
            args.profile,
            "--model",
            candidate.model,
            "--max-depth",
            str(args.max_depth),
            "--max-iterations",
            str(args.max_iterations),
            "--max-context-len",
            "0" if effective_context_len is None else str(effective_context_len),
            "--rlm-request-timeout",
            str(args.rlm_request_timeout),
            "--rlm-generation-cap",
            str(args.rlm_generation_cap),
            "--rlm-max-timeout",
            str(args.rlm_max_timeout),
            "--raw-output",
            str(paths["raw"].relative_to(REPO_ROOT)),
            "--notebook-output",
            str(paths["notebook"].relative_to(REPO_ROOT)),
        ],
        env=env,
        capture_output=False,
    )


def load_raw(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_success(candidate: Candidate, raw_payload: dict[str, Any]) -> dict[str, Any]:
    summary = {
        "profile": raw_payload.get("config", {}).get("profile"),
        "slug": candidate.slug,
        "model": candidate.model,
        "status": raw_payload.get("status", "ok"),
    }
    for dataset in ("s_niah", "longbench_codeqa"):
        metrics = raw_payload["summaries"].get(dataset, {})
        summary[f"{dataset}_direct"] = f"{metrics.get('direct_exact', 0)}/{metrics.get('direct_scored', 0)}"
        summary[f"{dataset}_rlm"] = f"{metrics.get('rlm_exact', 0)}/{metrics.get('rlm_scored', 0)}"
        summary[f"{dataset}_rlm_errors"] = metrics.get("rlm_errors", 0)
        summary[f"{dataset}_rlm_avg_time"] = metrics.get("rlm_avg_time")
    return summary


def write_summary_files(output_root: Path, rows: list[dict[str, Any]]) -> None:
    summary_json = output_root / "sweep_summary.json"
    summary_csv = output_root / "sweep_summary.csv"
    summary_md = output_root / "sweep_summary.md"

    summary_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Logged Depth-1 Model Sweep",
        "",
        "| Profile | Model | Status | s_niah Direct | s_niah RLM | s_niah RLM Errors | codeqa Direct | codeqa RLM | codeqa RLM Errors |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        md_lines.append(
            "| "
            + " | ".join(
                [
                    row.get("profile", ""),
                    row.get("model", ""),
                    row.get("status", ""),
                    row.get("s_niah_direct", ""),
                    row.get("s_niah_rlm", ""),
                    str(row.get("s_niah_rlm_errors", "")),
                    row.get("longbench_codeqa_direct", ""),
                    row.get("longbench_codeqa_rlm", ""),
                    str(row.get("longbench_codeqa_rlm_errors", "")),
                ]
            )
            + " |"
        )
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def selected_candidates(args: argparse.Namespace) -> list[Candidate]:
    candidates = load_candidates(args.profile)
    if not args.models:
        return list(candidates)
    allowed = set(args.models)
    return [candidate for candidate in candidates if candidate.slug in allowed]


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    base_env = dict(os.environ)
    profile = get_profile(args.profile)
    candidates = selected_candidates(args)
    if not candidates:
        raise SystemExit("No matching candidates selected.")

    summary_rows: list[dict[str, Any]] = []

    for index, candidate in enumerate(candidates, start=1):
        print(f"[{index}/{len(candidates)}] preparing {candidate.slug} -> {candidate.model}", flush=True)
        paths = build_paths(args.output_root, candidate.slug)
        effective_context_len = effective_max_model_len(
            candidate.serving_overrides,
            args.max_context_len,
        )
        config = {
            "profile": args.profile,
            "profile_metadata": profile.metadata,
            "candidate_serving_overrides": candidate.serving_overrides or {},
            "max_depth": args.max_depth,
            "max_iterations": args.max_iterations,
            "max_context_len": effective_context_len,
            "rlm_request_timeout": args.rlm_request_timeout,
            "rlm_generation_cap": args.rlm_generation_cap,
            "rlm_max_timeout": args.rlm_max_timeout,
            "gpu_memory_utilization": args.gpu_memory_utilization,
        }

        try:
            env = recreate_vllm(candidate, args, base_env, effective_context_len)
            wait_for_vllm(args, env)
        except Exception as exc:
            fallback_env = build_compose_env(get_profile(args.profile), base_env=base_env)
            logs_tail = read_vllm_logs_tail(args.profile, fallback_env)
            write_failure_artifacts(
                candidate=candidate,
                paths=paths,
                config=config,
                stage="startup",
                error_message=str(exc),
                logs_tail=logs_tail,
            )
            summary_rows.append(
                {
                    "profile": args.profile,
                    "slug": candidate.slug,
                    "model": candidate.model,
                    "status": "startup_failed",
                    "error_message": str(exc),
                }
            )
            continue

        try:
            run_generator(candidate, args, paths, env, effective_context_len)
            raw_payload = load_raw(paths["raw"])
            prepend_notebook_metadata(
                paths["notebook"],
                [
                    "# Sweep Metadata",
                    "",
                    f"- Profile: `{args.profile}`",
                    f"- Candidate slug: `{candidate.slug}`",
                    f"- Model: `{candidate.model}`",
                    f"- Sweep generated at: `{datetime.now(timezone.utc).isoformat()}`",
                    f"- Recursion depth: `{args.max_depth}`",
                    f"- Benchmark max context len: `{effective_context_len}`",
                    f"- vLLM GPU memory utilization: `{args.gpu_memory_utilization}`",
                    *[
                        f"- Serving override `{key}`: `{value}`"
                        for key, value in sorted((candidate.serving_overrides or {}).items())
                    ],
                    *[f"- Note: {note}" for note in candidate.notes],
                ],
            )
            summary_rows.append(summarize_success(candidate, raw_payload))
        except Exception as exc:
            logs_tail = read_vllm_logs_tail(args.profile, env)
            write_failure_artifacts(
                candidate=candidate,
                paths=paths,
                config=config,
                stage="benchmark_run",
                error_message=str(exc),
                logs_tail=logs_tail,
            )
            summary_rows.append(
                {
                    "profile": args.profile,
                    "slug": candidate.slug,
                    "model": candidate.model,
                    "status": "benchmark_failed",
                    "error_message": str(exc),
                }
            )

    write_summary_files(args.output_root, summary_rows)
    print(f"Wrote sweep summary to {args.output_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
