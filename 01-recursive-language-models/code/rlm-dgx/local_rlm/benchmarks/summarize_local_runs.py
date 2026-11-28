from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize local benchmark JSONL run files.")
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="One or more JSONL run files produced by local_rlm/benchmarks/run_local_benchmarks.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional CSV path for the summary table.",
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def flatten_usage_summary(summary: dict[str, Any] | None) -> tuple[int, int, int]:
    if not summary:
        return 0, 0, 0

    if "model_usage_summaries" in summary:
        total_calls = 0
        total_input_tokens = 0
        total_output_tokens = 0
        for item in summary["model_usage_summaries"].values():
            total_calls += int(item.get("total_calls", 0))
            total_input_tokens += int(item.get("total_input_tokens", 0))
            total_output_tokens += int(item.get("total_output_tokens", 0))
        return total_calls, total_input_tokens, total_output_tokens

    return (
        int(summary.get("total_calls", 0)),
        int(summary.get("total_input_tokens", 0)),
        int(summary.get("total_output_tokens", 0)),
    )


def infer_metadata(path: Path) -> tuple[str | None, str | None]:
    stem = path.stem
    mode = None
    if "_direct_" in stem:
        mode = "direct"
    elif "_rlm_" in stem:
        mode = "rlm"
    elif "_both_" in stem:
        mode = "both"

    model = None
    parts = stem.split("_")
    for prefix in ("qwen25", "qwen3", "llama33", "deepseek"):
        if prefix in parts:
            model_start = parts.index(prefix)
            break
    else:
        model_start = None

    if model_start is not None:
        model_end = len(parts)
        for marker in ("direct", "rlm", "both", "smoke", "seed0", "limit1"):
            if marker in parts[model_start + 1 :]:
                model_end = min(model_end, parts.index(marker))
        model = "_".join(parts[model_start:model_end])
    return model, mode


def summarize_mode(path: Path, rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    total_rows = sum(1 for row in rows if row.get(mode) is not None)
    runnable_rows = 0
    skipped_rows = 0
    exact_match_rows = 0
    exact_match_denominator = 0
    total_time = 0.0
    prompt_tokens = 0
    output_tokens = 0
    call_count = 0

    for row in rows:
        result = row.get(mode)
        if result is None:
            continue

        if result.get("skipped"):
            skipped_rows += 1
            continue

        runnable_rows += 1

        execution_time = result.get("execution_time")
        if execution_time is not None:
            total_time += float(execution_time)

        exact_match = result.get("exact_match")
        if exact_match is not None:
            exact_match_denominator += 1
            if bool(exact_match):
                exact_match_rows += 1

        usage_calls, usage_prompt_tokens, usage_output_tokens = flatten_usage_summary(
            result.get("usage_summary")
        )
        call_count += usage_calls
        prompt_tokens += usage_prompt_tokens
        output_tokens += usage_output_tokens

    accuracy = None
    if exact_match_denominator:
        accuracy = exact_match_rows / exact_match_denominator

    avg_time = None
    if runnable_rows:
        avg_time = total_time / runnable_rows

    model_slug, _ = infer_metadata(path)
    return {
        "path": str(path),
        "dataset": rows[0]["dataset"] if rows else None,
        "mode": mode,
        "model_slug": model_slug,
        "total_rows": total_rows,
        "runnable_rows": runnable_rows,
        "skipped_rows": skipped_rows,
        "exact_match_rows": exact_match_rows,
        "exact_match_denominator": exact_match_denominator,
        "accuracy": accuracy,
        "avg_execution_time": avg_time,
        "total_calls": call_count,
        "total_input_tokens": prompt_tokens,
        "total_output_tokens": output_tokens,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base_fieldnames = [
        "path",
        "dataset",
        "mode",
        "model_slug",
        "total_rows",
        "runnable_rows",
        "skipped_rows",
        "exact_match_rows",
        "exact_match_denominator",
        "accuracy",
        "avg_execution_time",
        "total_calls",
        "total_input_tokens",
        "total_output_tokens",
    ]
    fieldnames = list(base_fieldnames)
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    summaries: list[dict[str, Any]] = []

    for path in args.inputs:
        rows = iter_jsonl(path)
        for mode in ("direct", "rlm"):
            if rows and mode in rows[0]:
                summaries.append(summarize_mode(path, rows, mode))

    if args.output is not None:
        write_csv(args.output, summaries)

    for row in summaries:
        accuracy = "n/a" if row["accuracy"] is None else f"{row['accuracy']:.3f}"
        avg_time = "n/a" if row["avg_execution_time"] is None else f"{row['avg_execution_time']:.3f}s"
        print(
            f"{row['dataset']} {row['mode']} {row['model_slug'] or 'unknown-model'} "
            f"accuracy={accuracy} runnable={row['runnable_rows']}/{row['total_rows']} "
            f"skipped={row['skipped_rows']} avg_time={avg_time}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
