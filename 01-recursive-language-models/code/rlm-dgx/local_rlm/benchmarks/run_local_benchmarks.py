"""
Run local benchmark experiments against the fetched Data_analysis/raw datasets.

This runner is designed for pure-local inference stacks such as a Dockerized vLLM server.
It supports the benchmark slices that map cleanly to prompt-based local inference
on a single consumer GPU:

- s_niah
- oolong
- oolong_pairs
- longbench_codeqa

Example from the repository root:

    python local_rlm/benchmarks/run_local_benchmarks.py \
        --dataset s_niah \
        --backend local_vllm \
        --base-url http://localhost:8000/v1 \
        --base-model Qwen/Qwen2.5-3B-Instruct \
        --rlm-model Qwen/Qwen2.5-3B-Instruct \
        --output local_rlm/outputs/single_gpu/runs/s_niah_qwen25_3b.jsonl \
        --limit 5
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from rlm import RLM
from rlm.clients import get_client
from rlm.core.types import ModelUsageSummary, QueryMetadata
from rlm.utils.parsing import find_final_answer
from rlm.utils.prompts import RLM_SYSTEM_PROMPT, build_rlm_system_prompt, build_user_prompt

from local_rlm.profiles import get_default_profile_name, get_profile

REPO_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_ROOT = REPO_ROOT / "Data_analysis"
RAW_ROOT = ANALYSIS_ROOT / "raw"
DEFAULT_VLLM_MODEL = os.getenv("VLLM_MODEL")
DEFAULT_VLLM_BASE_URL = os.getenv("VLLM_BASE_URL")
DEFAULT_VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")
LONG_BENCH_CHOICES = ("A", "B", "C", "D")
OOLONG_LABELS = (
    "description and abstract concept",
    "numeric value",
    "human being",
    "location",
    "entity",
    "abbreviation",
)
OOLONG_LABELS_BY_LENGTH = tuple(sorted(OOLONG_LABELS, key=len, reverse=True))
OOLONG_RELATIONS = ("more common than", "less common than", "same frequency as")
PAIR_PATTERN = re.compile(r"\(?\s*(\d+)\s*,\s*(\d+)\s*\)?")
DEFAULT_RLM_MAX_COMPLETION_TOKENS = 384
LOCAL_VLLM_RLM_CONTEXT_SAFETY_MARGIN = int(
    os.getenv("LOCAL_VLLM_RLM_CONTEXT_SAFETY_MARGIN", "4096")
)
LOCAL_BENCHMARK_RLM_PROMPT_SUFFIX = (
    "Local benchmark execution constraints:\n"
    "- You are running on a small local model with a tight context budget.\n"
    "- Minimize iterations and avoid unnecessary sub-LLM calls.\n"
    "- Prefer direct Python inspection of `context` (regex, counting, parsing, string search) before using `llm_query`.\n"
    "- Do not print the entire `context` unless it is very short. Inspect targeted slices or extracted sections instead.\n"
    "- Do not guess. Verify your candidate answer against `context` before finishing.\n"
    "- If you write code, use only fenced ```repl blocks. Never use ```python fences.\n"
    "- Do not narrate your plan at length. Act immediately.\n"
    "- As soon as you know the answer, output exactly one line starting with FINAL(...).\n"
    "- The FINAL(...) contents must be only the benchmark-required answer text, with no explanation."
)

S_NIAH_BUCKET_TOKENS = {
    "8k": 8_192,
    "16k": 16_384,
    "32k": 32_768,
    "64k": 65_536,
    "128k": 131_072,
    "256k": 262_144,
    "512k": 524_288,
    "1M": 1_048_576,
}


@dataclass
class BenchmarkExample:
    example_id: str
    dataset: str
    prompt: str
    root_prompt: str
    reference_answer: str | None
    context_len: int | None
    metadata: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local RLM/direct experiments on fetched data.")
    parser.add_argument(
        "--profile",
        default=get_default_profile_name(),
        help="Hardware profile to use for default model and context settings.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["s_niah", "oolong", "oolong_pairs", "longbench_codeqa", "hhn_mcqa"],
        help="Benchmark slice to run.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional override for the main JSONL input file.",
    )
    parser.add_argument(
        "--contexts",
        type=Path,
        default=None,
        help="Optional override for the contexts JSONL file used by oolong_pairs.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Path to write JSONL results.")
    parser.add_argument(
        "--mode",
        choices=["direct", "rlm", "both", "fallback"],
        default="both",
        help=(
            "Which evaluation modes to run. "
            "'fallback' tries direct first and only runs RLM when direct exceeds the local context budget."
        ),
    )
    parser.add_argument(
        "--backend",
        default="local_vllm",
        help="Backend name understood by rlm.clients.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL for the backend.",
    )
    parser.add_argument(
        "--api-key",
        default=DEFAULT_VLLM_API_KEY,
        help="Backend API key. For local vLLM, the default dummy value is fine.",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="Model used for the direct baseline.",
    )
    parser.add_argument(
        "--rlm-model",
        default=None,
        help="Model used for the RLM root call.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=12,
        help="Maximum RLM iterations.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=2,
        help="Maximum RLM recursion depth. Use 1 for REPL-only runs with no child RLM subcalls.",
    )
    parser.add_argument(
        "--rlm-max-completion-tokens",
        type=int,
        default=DEFAULT_RLM_MAX_COMPLETION_TOKENS,
        help="Maximum tokens allowed per local vLLM response during RLM runs.",
    )
    parser.add_argument(
        "--max-context-len",
        type=int,
        default=None,
        help=(
            "Local context budget used for direct and RLM fit checks. "
            "Rows are only skipped when every requested mode exceeds this threshold. "
            "Use 0 to disable the local cap."
        ),
    )
    parser.add_argument(
        "--max-example-context-len",
        type=int,
        default=None,
        help=(
            "Optional dataset-row context_len cap. Rows with known context_len above this value "
            "are excluded before --limit is applied."
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional number of examples to run.")
    parser.add_argument(
        "--balanced-context-sample",
        action="store_true",
        help=(
            "When --limit is set, sample as evenly as possible across known context_len buckets."
        ),
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle examples before applying --limit.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed.")
    args = parser.parse_args()
    profile = get_profile(args.profile)
    if args.base_url is None:
        args.base_url = DEFAULT_VLLM_BASE_URL or profile.default_base_url
    if args.base_model is None:
        args.base_model = DEFAULT_VLLM_MODEL or profile.default_model
    if args.rlm_model is None:
        args.rlm_model = DEFAULT_VLLM_MODEL or profile.default_model
    if args.max_context_len is None:
        args.max_context_len = profile.default_max_context_len
    if args.max_context_len is not None and args.max_context_len <= 0:
        args.max_context_len = None
    return args


def usage_summary_to_dict(summary: ModelUsageSummary | None) -> dict[str, Any] | None:
    return summary.to_dict() if summary is not None else None


def normalize_text(text: str | None) -> str:
    normalized = str(text or "")
    normalized = re.sub(r"<\|[^|]+?\|>", " ", normalized)
    normalized = re.sub(r"<\|.*$", " ", normalized)
    normalized = " ".join(normalized.strip().lower().split())
    return normalized.strip(" \t\n\r.,:;!?\"'`()[]{}")


def exact_match(prediction: str, reference: str | None) -> bool | None:
    if reference is None or not str(reference).strip():
        return None
    return normalize_text(prediction) == normalize_text(reference)


def unwrap_final_answer_text(text: str | None) -> str | None:
    if text is None:
        return None
    final_answer = find_final_answer(str(text), environment=None)
    return final_answer if final_answer is not None else text


def parse_python_list_literal(text: str | None) -> list[str] | None:
    stripped = str(text or "").strip()
    if not stripped.startswith("[") or not stripped.endswith("]"):
        return None

    try:
        parsed = ast.literal_eval(stripped)
    except (SyntaxError, ValueError):
        return None

    if not isinstance(parsed, list):
        return None
    return [str(item).strip() for item in parsed]


def contains_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", text) is not None


def extract_longbench_choice(text: str | None) -> str | None:
    normalized = str(text or "").upper()
    patterns = (
        r"FINAL ANSWER\s*[:\-]?\s*([ABCD])\b",
        r"CORRECT ANSWER(?: IS)?\s*[:\-]?\s*([ABCD])\b",
        r"ANSWER\s*[:\-]?\s*([ABCD])\b",
        r"^\s*([ABCD])(?:[\s\.\):,-]|$)",
        r"\b([ABCD])\b",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            return match.group(1)
    return None


def extract_oolong_answers(text: str | None) -> set[str] | None:
    stripped = str(text or "").strip()
    if not stripped:
        return None

    items = parse_python_list_literal(stripped) or [stripped]
    answers: set[str] = set()

    for item in items:
        source = str(item).strip()
        if not source:
            continue

        normalized = normalize_text(source)
        relation = next(
            (candidate for candidate in OOLONG_RELATIONS if contains_phrase(normalized, candidate)),
            None,
        )
        if relation is not None:
            answers.add(relation)
            continue

        user_match = re.search(r"user\s*:\s*(\d+)", source, flags=re.IGNORECASE)
        if user_match:
            answers.add(user_match.group(1))
            continue

        value_text = source
        prefix_match = re.search(
            r"(?:label|answer)\s*:\s*(.+)$",
            source,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if prefix_match:
            value_text = prefix_match.group(1)

        normalized_value = normalize_text(value_text)
        found_labels = [
            label for label in OOLONG_LABELS_BY_LENGTH if contains_phrase(normalized_value, label)
        ]
        if found_labels:
            answers.update(found_labels)
            continue

        number_matches = re.findall(r"(?<!\d)-?\d+(?!\d)", normalized_value)
        if number_matches:
            answers.add(number_matches[-1])
            continue

        if normalized_value:
            answers.add(normalized_value)

    return answers or None


def canonicalize_pair_answer(text: str | None) -> str | None:
    raw = str(text or "").strip()
    if not raw:
        return "NONE"

    normalized = normalize_text(raw)
    if normalized in {"none", "no pair", "no pairs", "no valid pair", "no valid pairs"}:
        return "NONE"

    pairs = {
        tuple(sorted((int(left), int(right))))
        for left, right in PAIR_PATTERN.findall(raw)
    }
    if not pairs:
        return normalized or None

    return "\n".join(f"({left}, {right})" for left, right in sorted(pairs))


def dataset_exact_match(
    dataset: str,
    prediction: str | None,
    reference: str | None,
) -> bool | None:
    prediction = unwrap_final_answer_text(prediction)

    if dataset == "longbench_codeqa":
        reference_choice = extract_longbench_choice(reference)
        if reference_choice is None:
            return None
        prediction_choice = extract_longbench_choice(prediction)
        return prediction_choice == reference_choice

    if dataset == "hhn_mcqa":
        reference_choice = extract_longbench_choice(reference)
        if reference_choice is None:
            return None
        prediction_choice = extract_longbench_choice(prediction)
        return prediction_choice == reference_choice

    if dataset == "oolong":
        reference_answers = extract_oolong_answers(reference)
        if reference_answers is None:
            return None
        prediction_answers = extract_oolong_answers(prediction)
        if prediction_answers is None:
            return False
        if len(reference_answers) == 1:
            return prediction_answers == reference_answers
        return prediction_answers.issubset(reference_answers)

    if dataset == "oolong_pairs":
        reference_pairs = canonicalize_pair_answer(reference)
        if reference_pairs is None:
            return None
        prediction_pairs = canonicalize_pair_answer(prediction)
        return prediction_pairs == reference_pairs

    return exact_match(prediction or "", reference)


def new_score_counter() -> dict[str, int]:
    return {"solved": 0, "scored": 0, "skipped": 0, "unscored": 0}


def new_mode_score_counters() -> dict[str, dict[str, int]]:
    return {"direct": new_score_counter(), "rlm": new_score_counter()}


def update_score_counter(counter: dict[str, int], result: dict[str, Any] | None) -> None:
    if result is None:
        return
    if result.get("skipped"):
        counter["skipped"] += 1
        return

    exact = result.get("exact_match")
    if exact is None:
        counter["unscored"] += 1
        return

    counter["scored"] += 1
    if bool(exact):
        counter["solved"] += 1


def format_score_counter(label: str, counter: dict[str, int]) -> str | None:
    attempted = counter["scored"] + counter["skipped"] + counter["unscored"]
    if attempted == 0:
        return None

    summary = f"{label} solved={counter['solved']}/{counter['scored']}"
    if counter["skipped"]:
        summary += f" skipped={counter['skipped']}"
    if counter["unscored"]:
        summary += f" unscored={counter['unscored']}"
    return summary


def format_score_counters(
    counters: dict[str, dict[str, int]],
    selected_counter: dict[str, int] | None = None,
) -> str:
    parts = [
        summary
        for mode in ("direct", "rlm")
        if (summary := format_score_counter(mode, counters[mode])) is not None
    ]
    if selected_counter is not None:
        selected_summary = format_score_counter("selected", selected_counter)
        if selected_summary is not None:
            parts.append(selected_summary)
    return "; ".join(parts) if parts else "no scored attempts yet"


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def build_backend_kwargs(
    backend: str,
    model_name: str,
    api_key: str | None,
    base_url: str | None,
    extra_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"model_name": model_name}

    if backend in {"vllm", "local_vllm"}:
        if not base_url:
            raise RuntimeError("--base-url is required when a local vLLM backend is used.")
        kwargs["base_url"] = base_url
        kwargs["api_key"] = api_key or "EMPTY"
        if extra_kwargs:
            kwargs.update(extra_kwargs)
        return kwargs

    if base_url:
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["api_key"] = api_key
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    return kwargs


def build_local_benchmark_system_prompt(dataset: str) -> str:
    dataset_specific_guidance = {
        "s_niah": (
            "Dataset-specific guidance: this is an extraction task over the existing text in `context`. "
            "Do not assume the literal phrase 'target value' appears in the text. "
            "The answer may be described as a magic number, code, UUID, identifier, or other exact literal. "
            "Start by inspecting targeted lines or patterns from `context`, then verify that your chosen literal occurs verbatim in `context` before FINAL(...)."
        ),
        "oolong": (
            "Dataset-specific guidance: compute the exact answer requested by the question and preserve the exact output format."
        ),
        "oolong_pairs": (
            "Dataset-specific guidance: compute the exact set of valid pairs in Python. "
            "If no pairs qualify, return exactly NONE."
        ),
        "longbench_codeqa": (
            "Dataset-specific guidance: `context` already contains the full benchmark prompt, including repository code plus the multiple-choice question and A/B/C/D options near the end of the string. "
            "Do not conclude the question is missing until you have used Python to locate 'Question:' and the answer choices inside `context`. "
            "Inspect a short head and tail slice, or extract the substring starting at 'Question:'. "
            "The final answer must be a single uppercase letter: A, B, C, or D."
        ),
        "hhn_mcqa": (
            "Dataset-specific guidance: `context` contains HHN university information "
            "plus a multiple-choice question. Use Python to inspect the relevant context, "
            "verify the selected option against the text, and return exactly one uppercase "
            "letter: A, B, C, or D."
        ),
    }
    return (
        RLM_SYSTEM_PROMPT
        + "\n\n"
        + LOCAL_BENCHMARK_RLM_PROMPT_SUFFIX
        + "\n"
        + dataset_specific_guidance[dataset]
    )


def build_root_prompt(dataset: str) -> str:
    prompts = {
        "s_niah": (
            "Extract the exact hidden literal from `context` and return only that exact value. "
            "Do not paraphrase. The answer may be a number, UUID, or other identifier."
        ),
        "oolong": (
            "Solve the OOLONG task in `context` and return only the final answer in the exact format requested."
        ),
        "oolong_pairs": (
            "Solve the OOLONG-Pairs task in `context` and return either the exact sorted pair list or NONE."
        ),
        "longbench_codeqa": (
            "Use Python to locate the 'Question:' block and the A/B/C/D choices inside `context`, then return only the correct letter: A, B, C, or D."
        ),
        "hhn_mcqa": (
            "Use Python to inspect the HHN university context and return only "
            "the correct letter: A, B, C, or D."
        ),
    }
    return prompts[dataset]


def looks_like_serialized_chat_prompt(prompt: str | list[dict[str, Any]]) -> bool:
    return isinstance(prompt, str) and "<|start_header_id|>" in prompt and "<|eot_id|>" in prompt


def local_vllm_api_root(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/v1"):
        return normalized[:-3]
    return normalized


def local_vllm_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def local_vllm_token_count(
    *,
    base_url: str,
    api_key: str | None,
    model_name: str,
    text: str,
) -> int:
    response = requests.post(
        f"{local_vllm_api_root(base_url)}/tokenize",
        headers=local_vllm_headers(api_key or "EMPTY"),
        json={"model": model_name, "prompt": text},
        timeout=300,
    )
    response.raise_for_status()
    data = response.json()
    return int(data["count"])


def serialize_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    text_parts.append(str(item.get("text", "")))
                else:
                    text_parts.append(str(item))
            else:
                text_parts.append(str(item))
        return "\n".join(part for part in text_parts if part)

    if content is None:
        return ""
    return str(content)


def build_initial_rlm_messages(dataset: str, prompt: str, root_prompt: str) -> list[dict[str, str]]:
    message_history = build_rlm_system_prompt(
        system_prompt=build_local_benchmark_system_prompt(dataset),
        query_metadata=QueryMetadata(prompt),
    )
    return message_history + [build_user_prompt(root_prompt=root_prompt, iteration=0)]


def local_vllm_chat_token_count(
    *,
    base_url: str,
    api_key: str | None,
    model_name: str,
    messages: list[dict[str, Any]],
    per_message_overhead: int = 24,
    reply_overhead: int = 8,
) -> dict[str, int]:
    content_tokens = 0
    for message in messages:
        content_tokens += local_vllm_token_count(
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            text=serialize_message_content(message.get("content")),
        )

    overhead_tokens = per_message_overhead * len(messages) + reply_overhead
    return {
        "content_tokens": content_tokens,
        "overhead_tokens": overhead_tokens,
        "prompt_tokens": content_tokens + overhead_tokens,
    }


def prompt_generation_budget(
    *,
    prompt: str,
    reference_answer: str | None,
    base_url: str,
    api_key: str | None,
    model_name: str,
    max_context_len: int | None,
    serialized_prompt: bool,
    safety_margin: int = 8,
    chat_template_overhead: int = 64,
) -> dict[str, Any]:
    prompt_tokens = local_vllm_token_count(
        base_url=base_url,
        api_key=api_key,
        model_name=model_name,
        text=prompt,
    )
    answer_tokens = 1
    if reference_answer:
        answer_tokens = local_vllm_token_count(
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            text=reference_answer,
        )

    max_tokens = answer_tokens + safety_margin
    prompt_overhead = 0 if serialized_prompt else chat_template_overhead
    effective_prompt_tokens = prompt_tokens + prompt_overhead
    fits = True if max_context_len is None else effective_prompt_tokens + max_tokens <= max_context_len
    return {
        "prompt_tokens": prompt_tokens,
        "prompt_overhead_tokens": prompt_overhead,
        "effective_prompt_tokens": effective_prompt_tokens,
        "answer_tokens": answer_tokens,
        "max_tokens": max_tokens,
        "fits": fits,
    }


def rlm_prompt_generation_budget(
    *,
    dataset: str,
    prompt: str,
    root_prompt: str,
    base_url: str,
    api_key: str | None,
    model_name: str,
    max_context_len: int | None,
    max_completion_tokens: int,
) -> dict[str, Any]:
    initial_messages = build_initial_rlm_messages(dataset, prompt, root_prompt)
    prompt_token_counts = local_vllm_chat_token_count(
        base_url=base_url,
        api_key=api_key,
        model_name=model_name,
        messages=initial_messages,
    )
    reserved_tokens = max_completion_tokens + LOCAL_VLLM_RLM_CONTEXT_SAFETY_MARGIN
    fits = (
        True
        if max_context_len is None
        else prompt_token_counts["prompt_tokens"] + reserved_tokens <= max_context_len
    )
    return {
        "message_count": len(initial_messages),
        "prompt_content_tokens": prompt_token_counts["content_tokens"],
        "prompt_overhead_tokens": prompt_token_counts["overhead_tokens"],
        "prompt_tokens": prompt_token_counts["prompt_tokens"],
        "max_tokens": max_completion_tokens,
        "context_safety_margin_tokens": LOCAL_VLLM_RLM_CONTEXT_SAFETY_MARGIN,
        "reserved_context_tokens": reserved_tokens,
        "fits": fits,
    }


def run_direct_baseline(
    backend: str,
    model_name: str,
    prompt: str | list[dict[str, Any]],
    api_key: str | None,
    base_url: str | None,
    extra_client_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    client = get_client(
        backend,
        build_backend_kwargs(
            backend,
            model_name,
            api_key,
            base_url,
            extra_kwargs=extra_client_kwargs,
        ),
    )
    started = time.perf_counter()
    response = client.completion(prompt)
    elapsed = time.perf_counter() - started
    return {
        "response": response,
        "execution_time": elapsed,
        "usage_summary": usage_summary_to_dict(client.get_last_usage()),
    }


def run_rlm(
    dataset: str,
    backend: str,
    model_name: str,
    prompt: str | list[dict[str, Any]],
    root_prompt: str,
    api_key: str | None,
    base_url: str | None,
    max_iterations: int,
    max_depth: int,
    max_completion_tokens: int,
) -> dict[str, Any]:
    if not isinstance(prompt, str):
        raise ValueError("RLM currently requires a string prompt.")
    rlm = RLM(
        backend=backend,
        backend_kwargs=build_backend_kwargs(
            backend,
            model_name,
            api_key,
            base_url,
            extra_kwargs={"max_tokens": max_completion_tokens},
        ),
        environment="local",
        max_iterations=max_iterations,
        max_depth=max_depth,
        custom_system_prompt=build_local_benchmark_system_prompt(dataset),
        verbose=False,
    )
    result = rlm.completion(prompt, root_prompt=root_prompt)
    return {
        "response": result.response,
        "execution_time": result.execution_time,
        "usage_summary": result.usage_summary.to_dict(),
        "metadata": result.metadata,
    }


def default_input_path(dataset: str) -> Path:
    mapping = {
        "s_niah": RAW_ROOT / "s_niah" / "tasks.jsonl",
        "oolong": RAW_ROOT / "oolong" / "trec_coarse_paper_8k_to_1m.jsonl",
        "oolong_pairs": RAW_ROOT / "oolong_pairs" / "pairs.jsonl",
        "longbench_codeqa": RAW_ROOT / "longbench_v2" / "codeqa" / "codeqa.jsonl",
        "hhn_mcqa": RAW_ROOT / "hhn_extension" / "hhn_mcqa.jsonl",
    }
    return mapping[dataset]


def default_contexts_path(dataset: str) -> Path | None:
    if dataset == "oolong_pairs":
        return RAW_ROOT / "oolong_pairs" / "contexts.jsonl"
    return None


def build_s_niah_examples(rows: list[dict[str, Any]]) -> list[BenchmarkExample]:
    examples: list[BenchmarkExample] = []
    for row in rows:
        answers = row.get("answers") or []
        reference = answers[0] if answers else None
        length_bucket = str(row.get("length_bucket", ""))
        context_len = S_NIAH_BUCKET_TOKENS.get(length_bucket)
        examples.append(
            BenchmarkExample(
                example_id=f"{row.get('source_config', 'unknown')}:{row.get('source_index', 'na')}",
                dataset="s_niah",
                prompt=str(row["input"]),
                root_prompt=build_root_prompt("s_niah"),
                reference_answer=reference,
                context_len=context_len,
                metadata={
                    "length_bucket": length_bucket,
                    "task_name": row.get("task_name"),
                    "source_repo": row.get("source_repo"),
                },
            )
        )
    return examples


def build_oolong_examples(rows: list[dict[str, Any]]) -> list[BenchmarkExample]:
    examples: list[BenchmarkExample] = []
    for row in rows:
        prompt = (
            "You are solving an OOLONG benchmark task.\n\n"
            "Compute the exact result silently and return only the final answer in the exact format "
            "requested by the question. Do not add any explanation or extra text.\n\n"
            f"{row['context_window_text']}\n\n"
            f"Question: {row['question']}\n"
            "Return only the final answer."
        )
        examples.append(
            BenchmarkExample(
                example_id=str(row.get("id", row.get("context_window_id", "unknown"))),
                dataset="oolong",
                prompt=prompt,
                root_prompt=build_root_prompt("oolong"),
                reference_answer=str(row.get("answer", "")).strip() or None,
                context_len=int(row["context_len"]) if row.get("context_len") is not None else None,
                metadata={
                    "task_group": row.get("task_group"),
                    "task": row.get("task"),
                    "context_window_id": row.get("context_window_id"),
                },
            )
        )
    return examples


def build_oolong_pairs_examples(
    rows: list[dict[str, Any]],
    contexts: dict[str, dict[str, Any]],
) -> list[BenchmarkExample]:
    examples: list[BenchmarkExample] = []
    for row in rows:
        context_key = str(row["context_key"])
        context_row = contexts[context_key]
        prompt = (
            "You are solving an OOLONG-Pairs benchmark task.\n\n"
            "Compute the exact set of valid pairs silently. Output only the final answer.\n"
            "If at least one pair qualifies, output every valid pair, one per line, with the lower "
            "user ID first and the full list sorted lexicographically. If no pairs qualify, output "
            "exactly NONE.\n\n"
            f"{context_row['context_window_text']}\n\n"
            f"Question: {row['question']}\n"
            "Return only the final answer."
        )
        examples.append(
            BenchmarkExample(
                example_id=f"{context_key}:{row.get('task_number', 'unknown')}",
                dataset="oolong_pairs",
                prompt=prompt,
                root_prompt=build_root_prompt("oolong_pairs"),
                reference_answer=str(row.get("answer", "")),
                context_len=int(row["context_len"]) if row.get("context_len") is not None else None,
                metadata={
                    "task_name": row.get("task_name"),
                    "task_number": row.get("task_number"),
                    "answer_pair_count": row.get("answer_pair_count"),
                    "context_key": context_key,
                },
            )
        )
    return examples


def build_hhn_mcqa_examples(rows: list[dict[str, Any]]) -> list[BenchmarkExample]:
    examples: list[BenchmarkExample] = []
    for row in rows:
        prompt = (
            "You are answering a multiple-choice question about HHN university.\n"
            "Read the context carefully, reason silently, and respond with exactly one "
            "uppercase letter: A, B, C, or D.\n"
            "Do not include any explanation, punctuation, or option text.\n\n"
            f"Context:\n{row['input']}\n\n"
            f"Question: {row['question']}\n"
            f"A. {row.get('choice_A', '')}\n"
            f"B. {row.get('choice_B', '')}\n"
            f"C. {row.get('choice_C', '')}\n"
            f"D. {row.get('choice_D', '')}\n"
            "Final answer (one letter only):"
        )
        examples.append(
            BenchmarkExample(
                example_id=str(row.get("_id", row.get("id", "unknown"))),
                dataset="hhn_mcqa",
                prompt=prompt,
                root_prompt=build_root_prompt("hhn_mcqa"),
                reference_answer=str(row.get("answer", "")).strip() or None,
                context_len=None,
                metadata={
                    "task_family": row.get("task_family"),
                },
            )
        )
    return examples


def build_longbench_examples(rows: list[dict[str, Any]]) -> list[BenchmarkExample]:
    examples: list[BenchmarkExample] = []
    for row in rows:
        prompt = (
            "You are answering a multiple-choice question about a code repository.\n"
            "Read the repository context carefully, reason silently, and respond with exactly one "
            "uppercase letter: A, B, C, or D.\n"
            "Do not include any explanation, punctuation, or option text.\n\n"
            f"Repository context:\n{row['input']}\n\n"
            f"Question: {row['question']}\n"
            f"A. {row['choice_A']}\n"
            f"B. {row['choice_B']}\n"
            f"C. {row['choice_C']}\n"
            f"D. {row['choice_D']}\n"
            "Final answer (one letter only):"
        )
        examples.append(
            BenchmarkExample(
                example_id=str(row.get("_id", "unknown")),
                dataset="longbench_codeqa",
                prompt=prompt,
                root_prompt=build_root_prompt("longbench_codeqa"),
                reference_answer=str(row.get("answer", "")).strip() or None,
                context_len=None,
                metadata={
                    "difficulty": row.get("difficulty"),
                    "length": row.get("length"),
                    "domain": row.get("domain"),
                    "sub_domain": row.get("sub_domain"),
                },
            )
        )
    return examples


def load_examples(dataset: str, input_path: Path, contexts_path: Path | None) -> list[BenchmarkExample]:
    rows = iter_jsonl(input_path)

    if dataset == "s_niah":
        return build_s_niah_examples(rows)
    if dataset == "oolong":
        return build_oolong_examples(rows)
    if dataset == "oolong_pairs":
        if contexts_path is None:
            raise ValueError("contexts_path is required for oolong_pairs.")
        context_rows = iter_jsonl(contexts_path)
        contexts = {str(row["context_key"]): row for row in context_rows}
        return build_oolong_pairs_examples(rows, contexts)
    if dataset == "longbench_codeqa":
        return build_longbench_examples(rows)
    if dataset == "hhn_mcqa":
        return build_hhn_mcqa_examples(rows)
    raise ValueError(f"Unsupported dataset: {dataset}")


def apply_filters(
    examples: list[BenchmarkExample],
    limit: int | None,
    shuffle: bool,
    seed: int,
    balanced_context_sample: bool = False,
) -> list[BenchmarkExample]:
    kept = list(examples)
    if limit is not None and balanced_context_sample:
        return apply_balanced_context_sample(kept, limit=limit, shuffle=shuffle, seed=seed)

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(kept)

    if limit is not None:
        kept = kept[:limit]

    return kept


def apply_balanced_context_sample(
    examples: list[BenchmarkExample],
    *,
    limit: int,
    shuffle: bool,
    seed: int,
) -> list[BenchmarkExample]:
    if limit >= len(examples):
        kept = list(examples)
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(kept)
        return kept

    rng = random.Random(seed)
    buckets: dict[int | None, list[BenchmarkExample]] = {}
    for example in examples:
        buckets.setdefault(example.context_len, []).append(example)

    bucket_keys = sorted(
        buckets,
        key=lambda value: (value is None, -1 if value is None else value),
    )
    if shuffle:
        for bucket_examples in buckets.values():
            rng.shuffle(bucket_examples)
        rng.shuffle(bucket_keys)

    selected: list[BenchmarkExample] = []
    active_keys = [key for key in bucket_keys if buckets[key]]
    while len(selected) < limit and active_keys:
        next_active_keys: list[int | None] = []
        for key in active_keys:
            bucket_examples = buckets[key]
            if len(selected) >= limit:
                next_active_keys.append(key)
                continue
            selected.append(bucket_examples.pop(0))
            if bucket_examples:
                next_active_keys.append(key)
        active_keys = next_active_keys

    return selected


def format_context_bucket_counts(examples: list[BenchmarkExample]) -> str:
    counts = Counter(example.context_len for example in examples)
    parts = []
    for context_len, count in sorted(
        counts.items(),
        key=lambda item: (item[0] is None, -1 if item[0] is None else item[0]),
    ):
        label = "unknown" if context_len is None else str(context_len)
        parts.append(f"{label}={count}")
    return ", ".join(parts)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    import stat
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(path.parent.stat().st_mode | stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    except Exception:
        pass
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            json.dump(record, handle, ensure_ascii=False)
            handle.write("\n")


def filter_examples_by_context_len(
    examples: list[BenchmarkExample],
    max_example_context_len: int | None,
) -> list[BenchmarkExample]:
    if max_example_context_len is None or max_example_context_len <= 0:
        return examples
    return [
        example
        for example in examples
        if example.context_len is None or example.context_len <= max_example_context_len
    ]


def is_context_length_http_error(exc: requests.HTTPError) -> bool:
    response = exc.response
    if response is not None and response.status_code != 400:
        return False
    message = str(exc).lower()
    return "maximum context length" in message or "please reduce the length" in message


def should_record_local_vllm_http_error(backend: str, exc: requests.HTTPError) -> bool:
    if is_context_length_http_error(exc):
        return True
    if backend != "local_vllm":
        return False
    response = exc.response
    return response is not None and response.status_code >= 500


def should_record_local_vllm_request_error(
    backend: str,
    exc: requests.RequestException,
) -> bool:
    if isinstance(exc, requests.HTTPError):
        return should_record_local_vllm_http_error(backend, exc)
    return backend == "local_vllm"


def skipped_context_window_result(exc: requests.HTTPError, skip_reason: str) -> dict[str, Any]:
    return {
        "response": None,
        "execution_time": None,
        "usage_summary": None,
        "exact_match": None,
        "skipped": True,
        "skip_reason": skip_reason,
        "error": str(exc),
    }


def skipped_local_vllm_http_error_result(exc: requests.HTTPError, mode_name: str) -> dict[str, Any]:
    return skipped_context_window_result(
        exc,
        f"local vLLM returned an HTTP error during the {mode_name} request",
    )


def skipped_local_vllm_request_error_result(
    exc: requests.RequestException,
    mode_name: str,
    stage: str,
) -> dict[str, Any]:
    return {
        "response": None,
        "execution_time": None,
        "usage_summary": None,
        "exact_match": None,
        "skipped": True,
        "skip_reason": f"local vLLM was unreachable during the {mode_name} {stage}",
        "error": str(exc),
    }


def main() -> int:
    load_dotenv()
    load_dotenv(ANALYSIS_ROOT / ".env")
    args = parse_args()

    input_path = args.input or default_input_path(args.dataset)
    contexts_path = args.contexts or default_contexts_path(args.dataset)
    examples = load_examples(args.dataset, input_path, contexts_path)
    examples = filter_examples_by_context_len(examples, args.max_example_context_len)
    selected_examples = apply_filters(
        examples=examples,
        limit=args.limit,
        shuffle=args.shuffle,
        seed=args.seed,
        balanced_context_sample=args.balanced_context_sample,
    )

    if not selected_examples:
        raise RuntimeError("No examples remain after filtering. Lower your constraints.")
    if args.limit is not None and args.balanced_context_sample:
        print(
            f"Balanced context sample: {format_context_bucket_counts(selected_examples)}",
            flush=True,
        )

    results: list[dict[str, Any]] = []
    fully_skipped_examples = 0
    score_counters = new_mode_score_counters()
    selected_score_counter = new_score_counter() if args.mode == "fallback" else None
    for index, example in enumerate(selected_examples, start=1):
        record: dict[str, Any] = {
            "example_id": example.example_id,
            "dataset": example.dataset,
            "context_len": example.context_len,
            "reference_answer": example.reference_answer,
            "source_metadata": example.metadata,
        }

        direct_result: dict[str, Any] | None = None
        if args.mode in {"direct", "both", "fallback"}:
            serialized_budget: dict[str, Any] | None = None
            if args.backend == "local_vllm":
                is_serialized_prompt = looks_like_serialized_chat_prompt(example.prompt)
                try:
                    serialized_budget = prompt_generation_budget(
                        prompt=example.prompt,
                        reference_answer=example.reference_answer,
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model_name=args.base_model,
                        max_context_len=args.max_context_len,
                        serialized_prompt=is_serialized_prompt,
                    )
                except requests.RequestException as exc:
                    if not should_record_local_vllm_request_error(args.backend, exc):
                        raise
                    direct_result = skipped_local_vllm_request_error_result(
                        exc,
                        "direct",
                        "token-budget check",
                    )

            if direct_result is not None:
                pass
            elif serialized_budget is not None and not serialized_budget["fits"]:
                direct_result = {
                    "response": None,
                    "execution_time": None,
                    "usage_summary": None,
                    "exact_match": None,
                    "skipped": True,
                    "skip_reason": (
                        "prompt_tokens + reserved_output_tokens exceeded the configured max context length"
                    ),
                }
            else:
                extra_client_kwargs: dict[str, Any] = {}
                if serialized_budget is not None:
                    extra_client_kwargs["max_tokens"] = serialized_budget["max_tokens"]

                try:
                    direct_result = run_direct_baseline(
                        backend=args.backend,
                        model_name=args.base_model,
                        prompt=example.prompt,
                        api_key=args.api_key,
                        base_url=args.base_url,
                        extra_client_kwargs=extra_client_kwargs or None,
                    )
                    direct_result["exact_match"] = dataset_exact_match(
                        example.dataset,
                        direct_result["response"],
                        example.reference_answer,
                    )
                except requests.HTTPError as exc:
                    if not should_record_local_vllm_http_error(args.backend, exc):
                        raise
                    if is_context_length_http_error(exc):
                        direct_result = skipped_context_window_result(
                            exc,
                            "local vLLM rejected the direct prompt because it exceeded the model context window",
                        )
                    else:
                        direct_result = skipped_local_vllm_http_error_result(exc, "direct")

            if serialized_budget is not None:
                direct_result["prompt_tokens"] = serialized_budget["prompt_tokens"]
                direct_result["prompt_overhead_tokens"] = serialized_budget["prompt_overhead_tokens"]
                direct_result["effective_prompt_tokens"] = serialized_budget["effective_prompt_tokens"]
                direct_result["answer_tokens"] = serialized_budget["answer_tokens"]
                direct_result["reserved_output_tokens"] = serialized_budget["max_tokens"]
            record["direct"] = direct_result
            update_score_counter(score_counters["direct"], direct_result)

        should_run_rlm = args.mode in {"rlm", "both"} or (
            args.mode == "fallback" and bool(direct_result and direct_result.get("skipped"))
        )
        if should_run_rlm:
            rlm_budget: dict[str, Any] | None = None
            rlm_result: dict[str, Any] | None = None
            if args.backend == "local_vllm":
                if not isinstance(example.prompt, str):
                    raise ValueError("Local benchmark RLM runs require string prompts.")
                try:
                    rlm_budget = rlm_prompt_generation_budget(
                        dataset=example.dataset,
                        prompt=example.prompt,
                        root_prompt=example.root_prompt,
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model_name=args.rlm_model,
                        max_context_len=args.max_context_len,
                        max_completion_tokens=args.rlm_max_completion_tokens,
                    )
                except requests.RequestException as exc:
                    if not should_record_local_vllm_request_error(args.backend, exc):
                        raise
                    rlm_result = skipped_local_vllm_request_error_result(
                        exc,
                        "RLM",
                        "token-budget check",
                    )

            if rlm_result is not None:
                pass
            elif rlm_budget is not None and not rlm_budget["fits"]:
                rlm_result = {
                    "response": None,
                    "execution_time": None,
                    "usage_summary": None,
                    "exact_match": None,
                    "skipped": True,
                    "skip_reason": (
                        "initial RLM prompt plus reserved completion tokens exceeded the configured max context length"
                    ),
                }
            else:
                try:
                    rlm_result = run_rlm(
                        dataset=example.dataset,
                        backend=args.backend,
                        model_name=args.rlm_model,
                        prompt=example.prompt,
                        root_prompt=example.root_prompt,
                        api_key=args.api_key,
                        base_url=args.base_url,
                        max_iterations=args.max_iterations,
                        max_depth=args.max_depth,
                        max_completion_tokens=args.rlm_max_completion_tokens,
                    )
                    rlm_result["exact_match"] = dataset_exact_match(
                        example.dataset,
                        rlm_result["response"],
                        example.reference_answer,
                    )
                except requests.HTTPError as exc:
                    if not should_record_local_vllm_http_error(args.backend, exc):
                        raise
                    if is_context_length_http_error(exc):
                        rlm_result = skipped_context_window_result(
                            exc,
                            "local vLLM rejected the RLM prompt because it exceeded the model context window",
                        )
                    else:
                        rlm_result = skipped_local_vllm_http_error_result(exc, "RLM")

            if rlm_budget is not None:
                rlm_result["message_count"] = rlm_budget["message_count"]
                rlm_result["prompt_content_tokens"] = rlm_budget["prompt_content_tokens"]
                rlm_result["prompt_overhead_tokens"] = rlm_budget["prompt_overhead_tokens"]
                rlm_result["prompt_tokens"] = rlm_budget["prompt_tokens"]
                rlm_result["reserved_output_tokens"] = rlm_budget["max_tokens"]
                rlm_result["context_safety_margin_tokens"] = rlm_budget[
                    "context_safety_margin_tokens"
                ]
                rlm_result["reserved_context_tokens"] = rlm_budget["reserved_context_tokens"]
            record["rlm"] = rlm_result
            update_score_counter(score_counters["rlm"], rlm_result)

        if args.mode == "fallback":
            if "rlm" in record and not record["rlm"].get("skipped"):
                record["selected_mode"] = "rlm"
            elif "direct" in record and not record["direct"].get("skipped"):
                record["selected_mode"] = "direct"
            else:
                record["selected_mode"] = None
            if selected_score_counter is not None:
                selected_result = (
                    record[record["selected_mode"]]
                    if record["selected_mode"] is not None
                    else {"exact_match": None, "skipped": True}
                )
                update_score_counter(selected_score_counter, selected_result)

        requested_results = [
            record[mode_name]
            for mode_name in ("direct", "rlm")
            if mode_name in record
        ]
        record["all_requested_modes_skipped"] = bool(requested_results) and all(
            result.get("skipped") for result in requested_results
        )
        if record["all_requested_modes_skipped"]:
            fully_skipped_examples += 1

        results.append(record)
        progress_summary = format_score_counters(score_counters, selected_score_counter)
        print(
            f"[{index}/{len(selected_examples)}] finished {example.example_id} "
            f"(context_len={example.context_len}; {progress_summary})",
            flush=True,
        )

    write_jsonl(args.output, results)

    print(f"Wrote results to {args.output}")
    print(f"Ran {len(selected_examples)} examples from {input_path}")
    print(f"Score summary: {format_score_counters(score_counters, selected_score_counter)}")
    if fully_skipped_examples and args.max_context_len is not None:
        print(
            f"Fully skipped {fully_skipped_examples} examples because every requested mode "
            f"exceeded the configured context budget of {args.max_context_len}."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
