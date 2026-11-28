from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

import nbformat
from dotenv import load_dotenv
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from rlm import RLM
from rlm.logger import RLMLogger
from rlm.utils.exceptions import (
    BudgetExceededError,
    CancellationError,
    ErrorThresholdExceededError,
    TimeoutExceededError,
    TokenLimitExceededError,
)

from local_rlm.benchmarks import run_local_benchmarks as runner
from local_rlm.profiles import (
    default_local_runs_output_dir,
    get_default_profile_name,
    get_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_ROOT = REPO_ROOT / "Data_analysis"

LONG_BENCH_RUNNABLE_IDS = [
    "66f3ad93821e116aacb2e29f",
    "66fcfb5fbb02136c067c93ae",
    "6708a096bb02136c067d1789",
]


@dataclass
class InspectionConfig:
    profile: str
    base_url: str
    model: str
    max_iterations: int
    max_depth: int
    max_context_len: int | None
    rlm_request_timeout: int
    rlm_generation_cap: int
    rlm_max_timeout: int
    selection: dict[str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a logged local direct-vs-RLM inspection bundle.")
    parser.add_argument("--profile", default=get_default_profile_name())
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-iterations", type=int, default=12)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument(
        "--max-context-len",
        type=int,
        default=None,
        help="Benchmark-side context cap. Use 0 to disable the local cap.",
    )
    parser.add_argument("--rlm-request-timeout", type=int, default=45)
    parser.add_argument("--rlm-generation-cap", type=int, default=384)
    parser.add_argument("--rlm-max-timeout", type=int, default=60)
    parser.add_argument("--raw-output", type=Path, default=None)
    parser.add_argument("--notebook-output", type=Path, default=None)
    args = parser.parse_args()
    profile = get_profile(args.profile)
    output_root = default_local_runs_output_dir(profile)
    if args.base_url is None:
        args.base_url = profile.default_base_url
    if args.model is None:
        args.model = profile.default_model
    if args.max_context_len is None:
        args.max_context_len = profile.default_max_context_len
    if args.max_context_len is not None and args.max_context_len <= 0:
        args.max_context_len = None
    if args.raw_output is None:
        args.raw_output = output_root / "inspection_both_logged_raw.json"
    if args.notebook_output is None:
        args.notebook_output = output_root / "inspection_both_logged.ipynb"
    return args


def flatten_usage_summary(summary: dict[str, Any] | None) -> dict[str, int]:
    if not summary:
        return {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    if "model_usage_summaries" in summary:
        calls = 0
        input_tokens = 0
        output_tokens = 0
        for item in summary["model_usage_summaries"].values():
            calls += int(item.get("total_calls", 0))
            input_tokens += int(item.get("total_input_tokens", 0))
            output_tokens += int(item.get("total_output_tokens", 0))
        return {"calls": calls, "input_tokens": input_tokens, "output_tokens": output_tokens}

    return {
        "calls": int(summary.get("total_calls", 0)),
        "input_tokens": int(summary.get("total_input_tokens", 0)),
        "output_tokens": int(summary.get("total_output_tokens", 0)),
    }


def summarize_trajectory(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if not metadata:
        return {
            "iterations": 0,
            "code_blocks": 0,
            "llm_calls": 0,
            "first_response_previews": [],
            "stderr_samples": [],
        }

    iterations = metadata.get("iterations", [])
    code_blocks = 0
    llm_calls = 0
    first_response_previews: list[str] = []
    stderr_samples: list[str] = []

    for item in iterations:
        response = str(item.get("response", "")).strip()
        if response and len(first_response_previews) < 2:
            first_response_previews.append(" ".join(response.split())[:220])

        blocks = item.get("code_blocks", [])
        code_blocks += len(blocks)
        for block in blocks:
            result = block.get("result", {})
            llm_calls += len(result.get("rlm_calls", []))
            stderr = str(result.get("stderr", "")).strip()
            if stderr and len(stderr_samples) < 3:
                stderr_samples.append(stderr[:300])

    return {
        "iterations": len(iterations),
        "code_blocks": code_blocks,
        "llm_calls": llm_calls,
        "first_response_previews": first_response_previews,
        "stderr_samples": stderr_samples,
    }


def normalize_response_text(response: str | None) -> str | None:
    if response is None:
        return None
    normalized = runner.unwrap_final_answer_text(response)
    return normalized if normalized is not None else response


def build_direct_record(example: runner.BenchmarkExample, args: argparse.Namespace) -> dict[str, Any]:
    budget = None
    if args.base_url:
        budget = runner.prompt_generation_budget(
            prompt=example.prompt,
            reference_answer=example.reference_answer,
            base_url=args.base_url,
            api_key=args.api_key,
            model_name=args.model,
            max_context_len=args.max_context_len,
            serialized_prompt=runner.looks_like_serialized_chat_prompt(example.prompt),
        )

    if budget is not None and not budget["fits"]:
        return {
            "skipped": True,
            "response": None,
            "normalized_response": None,
            "exact_match": None,
            "execution_time": None,
            "usage_summary": None,
            "usage_totals": {"calls": 0, "input_tokens": 0, "output_tokens": 0},
            "budget": budget,
            "error_type": None,
            "error_message": None,
        }

    extra_client_kwargs = {"timeout": args.rlm_request_timeout}
    if budget is not None:
        extra_client_kwargs["max_tokens"] = budget["max_tokens"]

    try:
        result = runner.run_direct_baseline(
            backend="local_vllm",
            model_name=args.model,
            prompt=example.prompt,
            api_key=args.api_key,
            base_url=args.base_url,
            extra_client_kwargs=extra_client_kwargs,
        )
        response = result["response"]
        usage_summary = result["usage_summary"]
        return {
            "skipped": False,
            "response": response,
            "normalized_response": normalize_response_text(response),
            "exact_match": runner.dataset_exact_match(
                example.dataset,
                response,
                example.reference_answer,
            ),
            "execution_time": result["execution_time"],
            "usage_summary": usage_summary,
            "usage_totals": flatten_usage_summary(usage_summary),
            "budget": budget,
            "error_type": None,
            "error_message": None,
        }
    except Exception as exc:
        return {
            "skipped": False,
            "response": None,
            "normalized_response": None,
            "exact_match": None,
            "execution_time": None,
            "usage_summary": None,
            "usage_totals": {"calls": 0, "input_tokens": 0, "output_tokens": 0},
            "budget": budget,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }


def build_rlm_record(example: runner.BenchmarkExample, args: argparse.Namespace) -> dict[str, Any]:
    budget = runner.rlm_prompt_generation_budget(
        dataset=example.dataset,
        prompt=example.prompt,
        root_prompt=example.root_prompt,
        base_url=args.base_url,
        api_key=args.api_key,
        model_name=args.model,
        max_context_len=args.max_context_len,
        max_completion_tokens=args.rlm_generation_cap,
    )

    if not budget["fits"]:
        return {
            "skipped": True,
            "response": None,
            "normalized_response": None,
            "exact_match": None,
            "execution_time": None,
            "usage_summary": None,
            "usage_totals": {"calls": 0, "input_tokens": 0, "output_tokens": 0},
            "budget": budget,
            "metadata": None,
            "trajectory_summary": summarize_trajectory(None),
            "error_type": None,
            "error_message": None,
        }

    logger = RLMLogger()
    backend_kwargs = runner.build_backend_kwargs(
        "local_vllm",
        args.model,
        args.api_key,
        args.base_url,
        extra_kwargs={
            "timeout": args.rlm_request_timeout,
            "max_tokens": args.rlm_generation_cap,
        },
    )

    try:
        rlm = RLM(
            backend="local_vllm",
            backend_kwargs=backend_kwargs,
            environment="local",
            max_iterations=args.max_iterations,
            max_depth=args.max_depth,
            max_timeout=args.rlm_max_timeout,
            custom_system_prompt=runner.build_local_benchmark_system_prompt(example.dataset),
            logger=logger,
            verbose=False,
        )
        result = rlm.completion(example.prompt, root_prompt=example.root_prompt)
        usage_summary = result.usage_summary.to_dict()
        return {
            "skipped": False,
            "response": result.response,
            "normalized_response": normalize_response_text(result.response),
            "exact_match": runner.dataset_exact_match(
                example.dataset,
                result.response,
                example.reference_answer,
            ),
            "execution_time": result.execution_time,
            "usage_summary": usage_summary,
            "usage_totals": flatten_usage_summary(usage_summary),
            "budget": budget,
            "metadata": result.metadata,
            "trajectory_summary": summarize_trajectory(result.metadata),
            "error_type": None,
            "error_message": None,
        }
    except (
        TimeoutExceededError,
        BudgetExceededError,
        TokenLimitExceededError,
        ErrorThresholdExceededError,
        CancellationError,
    ) as exc:
        partial_answer = getattr(exc, "partial_answer", None)
        metadata = logger.get_trajectory()
        response = partial_answer or f"<error:{type(exc).__name__}>"
        return {
            "skipped": False,
            "response": response,
            "normalized_response": normalize_response_text(response),
            "exact_match": None,
            "execution_time": None,
            "usage_summary": None,
            "usage_totals": {"calls": 0, "input_tokens": 0, "output_tokens": 0},
            "budget": budget,
            "metadata": metadata,
            "trajectory_summary": summarize_trajectory(metadata),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
    except Exception as exc:
        metadata = logger.get_trajectory()
        response = f"<error:{type(exc).__name__}>"
        return {
            "skipped": False,
            "response": response,
            "normalized_response": normalize_response_text(response),
            "exact_match": None,
            "execution_time": None,
            "usage_summary": None,
            "usage_totals": {"calls": 0, "input_tokens": 0, "output_tokens": 0},
            "budget": budget,
            "metadata": metadata,
            "trajectory_summary": summarize_trajectory(metadata),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }


def select_examples() -> list[runner.BenchmarkExample]:
    s_niah_examples = runner.load_examples(
        "s_niah",
        runner.default_input_path("s_niah"),
        runner.default_contexts_path("s_niah"),
    )
    selected_s_niah = [item for item in s_niah_examples if item.metadata.get("length_bucket") == "8k"][:8]

    longbench_examples = runner.load_examples(
        "longbench_codeqa",
        runner.default_input_path("longbench_codeqa"),
        runner.default_contexts_path("longbench_codeqa"),
    )
    selected_longbench = [
        item for item in longbench_examples if item.example_id in LONG_BENCH_RUNNABLE_IDS
    ]

    return selected_s_niah + selected_longbench


def summarize_records(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    datasets = sorted({record["dataset"] for record in records})

    for dataset in datasets:
        subset = [record for record in records if record["dataset"] == dataset]
        direct_scored = [record["direct"]["exact_match"] for record in subset if record["direct"]["exact_match"] is not None]
        rlm_scored = [record["rlm"]["exact_match"] for record in subset if record["rlm"]["exact_match"] is not None]
        direct_times = [record["direct"]["execution_time"] for record in subset if record["direct"]["execution_time"] is not None]
        rlm_times = [record["rlm"]["execution_time"] for record in subset if record["rlm"]["execution_time"] is not None]
        direct_input_tokens = [record["direct"]["usage_totals"]["input_tokens"] for record in subset if record["direct"]["usage_totals"]["input_tokens"]]
        direct_output_tokens = [record["direct"]["usage_totals"]["output_tokens"] for record in subset if record["direct"]["usage_totals"]["output_tokens"]]
        rlm_input_tokens = [record["rlm"]["usage_totals"]["input_tokens"] for record in subset if record["rlm"]["usage_totals"]["input_tokens"]]
        rlm_output_tokens = [record["rlm"]["usage_totals"]["output_tokens"] for record in subset if record["rlm"]["usage_totals"]["output_tokens"]]
        rlm_iterations = [record["rlm"]["trajectory_summary"]["iterations"] for record in subset if record["rlm"]["trajectory_summary"]["iterations"]]
        rlm_code_blocks = [record["rlm"]["trajectory_summary"]["code_blocks"] for record in subset if record["rlm"]["trajectory_summary"]["code_blocks"]]
        rlm_llm_calls = [record["rlm"]["trajectory_summary"]["llm_calls"] for record in subset if record["rlm"]["trajectory_summary"]["llm_calls"]]

        summaries[dataset] = {
            "count": len(subset),
            "direct_exact": sum(1 for item in direct_scored if item),
            "direct_scored": len(direct_scored),
            "rlm_exact": sum(1 for item in rlm_scored if item),
            "rlm_scored": len(rlm_scored),
            "rlm_errors": sum(1 for record in subset if record["rlm"]["error_type"] is not None),
            "direct_avg_time": mean(direct_times) if direct_times else None,
            "rlm_avg_time": mean(rlm_times) if rlm_times else None,
            "direct_avg_input_tokens": mean(direct_input_tokens) if direct_input_tokens else 0.0,
            "rlm_avg_input_tokens": mean(rlm_input_tokens) if rlm_input_tokens else 0.0,
            "direct_avg_output_tokens": mean(direct_output_tokens) if direct_output_tokens else 0.0,
            "rlm_avg_output_tokens": mean(rlm_output_tokens) if rlm_output_tokens else 0.0,
            "rlm_avg_iterations": mean(rlm_iterations) if rlm_iterations else 0.0,
            "rlm_avg_code_blocks": mean(rlm_code_blocks) if rlm_code_blocks else 0.0,
            "rlm_avg_llm_calls": mean(rlm_llm_calls) if rlm_llm_calls else 0.0,
        }
    return summaries


def summarize_failure_notes(records: list[dict[str, Any]], limit: int = 4) -> list[str]:
    notes: list[str] = []
    failing = [
        record
        for record in records
        if record["rlm"]["error_type"] is not None or record["rlm"]["exact_match"] is False
    ]
    for record in failing[:limit]:
        rlm = record["rlm"]
        notes.append(
            f"- `{record['dataset']}` `{record['example_id']}` failed in RLM mode. "
            f"Normalized response: `{display_text(rlm.get('normalized_response'), 180)}`. "
            f"Error: `{rlm.get('error_type') or 'none'}`. "
            f"First response previews: {rlm['trajectory_summary'].get('first_response_previews', [])}"
        )
    return notes


def display_text(text: Any, limit: int = 120) -> str:
    value = str(text or "")
    collapsed = " ".join(value.split())
    if len(collapsed) > limit:
        collapsed = collapsed[: limit - 3] + "..."
    return collapsed.replace("|", "\\|")


def make_table(headers: list[str], rows: list[list[Any]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    divider_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_lines = []
    for row in rows:
        body_lines.append("| " + " | ".join(display_text(cell) for cell in row) + " |")
    return "\n".join([header_line, divider_line, *body_lines])


def clip_multiline(text: Any, limit: int = 3_000) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    return value[:limit] + "\n... [truncated]"


def classify_flow(record: dict[str, Any]) -> str:
    rlm = record["rlm"]
    if rlm["exact_match"] is True:
        return "positive"
    if rlm["error_type"] is not None:
        return "error"
    return "negative"


def select_flow_examples(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    positives = [record for record in records if classify_flow(record) == "positive"]
    failures = [record for record in records if classify_flow(record) in {"negative", "error"}]
    failure_by_dataset: list[dict[str, Any]] = []
    seen_failure_datasets: set[str] = set()

    for record in failures:
        dataset = record["dataset"]
        if dataset in seen_failure_datasets:
            continue
        seen_failure_datasets.add(dataset)
        failure_by_dataset.append(record)

    ordered = positives[:3] + failure_by_dataset
    ordered.extend(record for record in failures if record not in ordered)
    ordered = ordered[:6]
    unique_selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    for record in ordered:
        example_id = record["example_id"]
        if example_id in seen:
            continue
        seen.add(example_id)
        unique_selected.append(record)
    return unique_selected


def build_flow_markdown(record: dict[str, Any]) -> str:
    rlm = record["rlm"]
    metadata = rlm.get("metadata") or {}
    iterations = metadata.get("iterations", [])

    lines = [
        f"## Flow: `{record['example_id']}`",
        "",
        f"- Outcome class: `{classify_flow(record)}`",
        f"- Dataset: `{record['dataset']}`",
        f"- Reference answer: `{record['reference_answer']}`",
        f"- Direct normalized response: `{record['direct']['normalized_response']}`",
        f"- Direct exact match: `{record['direct']['exact_match']}`",
        f"- RLM raw response: `{record['rlm']['response']}`",
        f"- RLM normalized response: `{record['rlm']['normalized_response']}`",
        f"- RLM exact match: `{record['rlm']['exact_match']}`",
        f"- RLM error: `{record['rlm']['error_type'] or 'none'}`",
        f"- RLM error message: `{display_text(record['rlm']['error_message'], 220) or 'none'}`",
        f"- RLM execution time: `{record['rlm']['execution_time']}`",
        f"- RLM usage totals: `{record['rlm']['usage_totals']}`",
        f"- RLM trajectory summary: `{record['rlm']['trajectory_summary']}`",
        "",
    ]

    if not iterations:
        lines.append("No logged iterations were captured for this run.")
        return "\n".join(lines)

    for item in iterations:
        lines.extend(
            [
                f"### Iteration {item['iteration']}",
                "",
                "Model response:",
                "```text",
                clip_multiline(item.get("response", ""), limit=4_000),
                "```",
            ]
        )

        for index, block in enumerate(item.get("code_blocks", []), start=1):
            result = block.get("result", {})
            lines.extend(
                [
                    f"Code block {index}:",
                    "```python",
                    clip_multiline(block.get("code", ""), limit=4_000),
                    "```",
                    f"- `llm_calls`: `{len(result.get('llm_calls', []))}`",
                    f"- `rlm_calls`: `{len(result.get('rlm_calls', []))}`",
                ]
            )
            if result.get("stdout"):
                lines.extend(
                    [
                        "stdout:",
                        "```text",
                        clip_multiline(result["stdout"], limit=3_000),
                        "```",
                    ]
                )
            if result.get("stderr"):
                lines.extend(
                    [
                        "stderr:",
                        "```text",
                        clip_multiline(result["stderr"], limit=3_000),
                        "```",
                    ]
                )
        lines.append("")

    return "\n".join(lines)


def display_repo_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def build_notebook(raw_payload: dict[str, Any], raw_output_path: Path) -> nbformat.NotebookNode:
    config = raw_payload["config"]
    summaries = raw_payload["summaries"]
    records = raw_payload["records"]
    generated_at = raw_payload["generated_at"]
    raw_output_display = display_repo_path(raw_output_path)

    summary_rows = []
    for dataset in ("s_niah", "longbench_codeqa"):
        summary = summaries[dataset]
        summary_rows.append(
            [
                dataset,
                summary["count"],
                f"{summary['direct_exact']}/{summary['direct_scored']}",
                f"{summary['rlm_exact']}/{summary['rlm_scored']}",
                summary["rlm_errors"],
                f"{summary['direct_avg_time']:.2f}" if summary["direct_avg_time"] is not None else "n/a",
                f"{summary['rlm_avg_time']:.2f}" if summary["rlm_avg_time"] is not None else "n/a",
                f"{summary['rlm_avg_iterations']:.2f}" if summary["rlm_avg_iterations"] else "0.00",
            ]
        )

    cells = [
        new_markdown_cell(
            "\n".join(
                [
                    "# Logged Local Inspection Run",
                    "",
                    f"Generated at: `{generated_at}`",
                    "",
                    "This notebook summarizes a rerun of the logged local inspection comparing `direct` and `RLM` behavior on two locally relevant benchmarks:",
                    "",
                    f"- `s_niah`: {config['selection']['s_niah']}",
                    f"- `longbench_codeqa`: {config['selection']['longbench_codeqa']}",
                    "",
                    f"Profile: `{config['profile']}`",
                    f"Model: `{config['model']}`",
                    f"Base URL: `{config['base_url']}`",
                    f"Max iterations: `{config['max_iterations']}`",
                    f"Max depth: `{config['max_depth']}`",
                    f"Max context len used for local budgeting: `{config['max_context_len']}`",
                    f"RLM request timeout: `{config['rlm_request_timeout']}`",
                    f"RLM generation cap: `{config['rlm_generation_cap']}`",
                    f"RLM total timeout: `{config['rlm_max_timeout']}`",
                    "",
                    f"Raw results artifact: `{raw_output_display}`",
                ]
            )
        ),
        new_markdown_cell(
            "## High-Level Summary\n\n"
            + make_table(
                [
                    "Dataset",
                    "Examples",
                    "Direct Exact",
                    "RLM Exact",
                    "RLM Errors",
                    "Direct Avg s",
                    "RLM Avg s",
                    "RLM Avg Iterations",
                ],
                summary_rows,
            )
        ),
        new_markdown_cell(
            "\n".join(
                [
                    "## Key Observations",
                    "",
                    "- `direct` remains the stronger baseline on the locally runnable slices.",
                    f"- This rerun used `max_depth={config['max_depth']}` for the RLM path.",
                    "- `s_niah` is still the more promising local RLM task because the task is mostly extraction-oriented.",
                    "- `longbench_codeqa` remains difficult for the local RLM path even when the examples fit the local budget.",
                    "",
                    "### Failure Notes",
                    "",
                    *summarize_failure_notes(records),
                ]
            )
        ),
    ]

    for dataset in ("s_niah", "longbench_codeqa"):
        subset = [record for record in records if record["dataset"] == dataset]
        rows = []
        for record in subset:
            rows.append(
                [
                    record["example_id"],
                    record["reference_answer"],
                    record["direct"]["normalized_response"],
                    record["direct"]["exact_match"],
                    record["rlm"]["normalized_response"],
                    record["rlm"]["exact_match"],
                    record["rlm"]["error_type"] or "",
                    record["rlm"]["trajectory_summary"]["iterations"],
                    record["rlm"]["trajectory_summary"]["llm_calls"],
                ]
            )
        cells.append(
            new_markdown_cell(
                f"## {dataset}\n\n"
                + make_table(
                    [
                        "Example",
                        "Reference",
                        "Direct",
                        "Direct EM",
                        "RLM",
                        "RLM EM",
                        "RLM Error",
                        "RLM Iter",
                        "RLM Subcalls",
                    ],
                    rows,
                )
            )
        )

    flow_examples = select_flow_examples(records)
    if flow_examples:
        cells.append(
            new_markdown_cell(
                "\n".join(
                    [
                        "## Selected Full RLM Flows",
                        "",
                        "The following sections inline several complete logged RLM trajectories.",
                        "They intentionally mix positive and negative examples so the full answer flow is visible without leaving the notebook.",
                    ]
                )
            )
        )
        for record in flow_examples:
            cells.append(new_markdown_cell(build_flow_markdown(record)))

    cells.extend(
        [
            new_code_cell(
                "from pathlib import Path\n"
                "import json\n\n"
                f"raw = json.loads(Path('{raw_output_display}').read_text(encoding='utf-8'))\n"
                "records = raw['records']\n"
                "records[0].keys()\n"
            ),
            new_code_cell(
                "def iter_examples(dataset):\n"
                "    return [r for r in records if r['dataset'] == dataset]\n\n"
                "for item in iter_examples('s_niah')[:2]:\n"
                "    print(item['example_id'])\n"
                "    print('reference:', item['reference_answer'])\n"
                "    print('direct:', item['direct']['normalized_response'], item['direct']['exact_match'])\n"
                "    print('rlm:', item['rlm']['normalized_response'], item['rlm']['exact_match'], item['rlm']['error_type'])\n"
                "    print('trajectory:', item['rlm']['trajectory_summary'])\n"
                "    print()\n"
            ),
            new_code_cell(
                "def print_iteration_trace(example_id):\n"
                "    record = next(r for r in records if r['example_id'] == example_id)\n"
                "    iterations = (record['rlm'].get('metadata') or {}).get('iterations', [])\n"
                "    print('dataset:', record['dataset'])\n"
                "    print('reference:', record['reference_answer'])\n"
                "    print('normalized RLM response:', record['rlm']['normalized_response'])\n"
                "    print('exact match:', record['rlm']['exact_match'])\n"
                "    print('error:', record['rlm']['error_type'], record['rlm']['error_message'])\n"
                "    print()\n"
                "    for item in iterations:\n"
                "        print(f\"iter {item['iteration']}\")\n"
                "        print('response:')\n"
                "        print((item.get('response') or '').strip())\n"
                "        for block in item.get('code_blocks', []):\n"
                "            print('code:')\n"
                "            print(block.get('code') or '')\n"
                "            result = block.get('result', {})\n"
                "            if result.get('stderr'):\n"
                "                print('stderr:')\n"
                "                print(result['stderr'])\n"
                "            if result.get('stdout'):\n"
                "                print('stdout:')\n"
                "                print(result['stdout'])\n"
                "            print('llm_calls:', len(result.get('llm_calls', [])))\n"
                "            print('rlm_calls:', len(result.get('rlm_calls', [])))\n"
                "        print('-' * 60)\n\n"
                "# Example usage:\n"
                "# print_iteration_trace('niah_single_2_8k:0')\n"
            ),
        ]
    )

    return new_notebook(cells=cells, metadata={"language_info": {"name": "python"}})


def main() -> int:
    load_dotenv()
    load_dotenv(ANALYSIS_ROOT / ".env")
    args = parse_args()

    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    args.notebook_output.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    examples = select_examples()

    for index, example in enumerate(examples, start=1):
        print(f"[{index}/{len(examples)}] running {example.dataset} {example.example_id}", flush=True)
        direct = build_direct_record(example, args)
        rlm = build_rlm_record(example, args)
        records.append(
            {
                "dataset": example.dataset,
                "example_id": example.example_id,
                "reference_answer": example.reference_answer,
                "context_len": example.context_len,
                "source_metadata": example.metadata,
                "root_prompt": example.root_prompt,
                "direct": direct,
                "rlm": rlm,
            }
        )

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": asdict(
            InspectionConfig(
                profile=args.profile,
                base_url=args.base_url,
                model=args.model,
                max_iterations=args.max_iterations,
                max_depth=args.max_depth,
                max_context_len=args.max_context_len,
                rlm_request_timeout=args.rlm_request_timeout,
                rlm_generation_cap=args.rlm_generation_cap,
                rlm_max_timeout=args.rlm_max_timeout,
                selection={
                    "s_niah": "first 8 examples from the 8k bucket",
                    "longbench_codeqa": "3 known locally runnable examples",
                },
            )
        ),
        "summaries": summarize_records(records),
        "records": records,
    }

    args.raw_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    nbformat.write(build_notebook(payload, args.raw_output), args.notebook_output)

    print(f"Wrote raw results to {args.raw_output}")
    print(f"Wrote notebook to {args.notebook_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
