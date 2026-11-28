import sys
from collections import Counter

import pytest
import requests

pytest.importorskip("dotenv")

from local_rlm.benchmarks import run_local_direct_sweep as direct_sweep
from local_rlm.benchmarks import run_local_benchmarks as runner


def test_longbench_exact_match_extracts_letter_from_verbose_response() -> None:
    assert (
        runner.dataset_exact_match(
            "longbench_codeqa",
            "The correct answer is:\n\nC. The purpose",
            "C",
        )
        is True
    )
    assert (
        runner.dataset_exact_match(
            "longbench_codeqa",
            "To determine the correct allocation strategy, we need",
            "D",
        )
        is False
    )


def test_oolong_exact_match_handles_python_list_references() -> None:
    assert runner.extract_oolong_answers("['human being']") == {"human being"}
    assert runner.dataset_exact_match("oolong", "human being", "['human being']") is True
    assert runner.dataset_exact_match("oolong", "Answer: 28", "[28]") is True


def test_oolong_exact_match_accepts_any_tied_label_without_wrong_extras() -> None:
    reference = "['location', 'description and abstract concept']"
    assert runner.dataset_exact_match("oolong", "Label: location", reference) is True
    assert (
        runner.dataset_exact_match(
            "oolong",
            "Label: location, description and abstract concept",
            reference,
        )
        is True
    )
    assert runner.dataset_exact_match("oolong", "Label: entity", reference) is False


def test_oolong_pairs_exact_match_canonicalizes_pair_lists() -> None:
    reference = "(13835, 76153)\n(13835, 77482)\n(76153, 77482)"
    prediction = "(76153,77482)\n(13835,77482)\n(13835,76153)"
    assert runner.dataset_exact_match("oolong_pairs", prediction, reference) is True


def test_oolong_pairs_exact_match_scores_empty_reference_as_none() -> None:
    assert runner.dataset_exact_match("oolong_pairs", "NONE", "") is True
    assert runner.dataset_exact_match("oolong_pairs", "no valid pairs", "") is True
    assert runner.dataset_exact_match("oolong_pairs", "(1, 2)", "") is False


def test_s_niah_exact_match_unwraps_final_wrapper() -> None:
    assert runner.dataset_exact_match("s_niah", "FINAL(2166941)", "2166941") is True


def test_score_counters_track_solved_skipped_and_unscored_results() -> None:
    counters = runner.new_mode_score_counters()
    selected_counter = runner.new_score_counter()

    runner.update_score_counter(counters["direct"], {"exact_match": True})
    runner.update_score_counter(counters["direct"], {"exact_match": False})
    runner.update_score_counter(counters["direct"], {"exact_match": None, "skipped": True})
    runner.update_score_counter(counters["rlm"], {"exact_match": None})
    runner.update_score_counter(selected_counter, {"exact_match": True})
    runner.update_score_counter(selected_counter, {"exact_match": None, "skipped": True})

    assert (
        runner.format_score_counters(counters, selected_counter)
        == "direct solved=1/2 skipped=1; rlm solved=0/0 unscored=1; selected solved=1/1 skipped=1"
    )


def test_parse_dataset_limits_accepts_repeated_dataset_caps() -> None:
    assert direct_sweep.parse_dataset_limits(
        ["oolong=50", "oolong_pairs=25"],
        valid_datasets={"oolong", "oolong_pairs"},
    ) == {"oolong": 50, "oolong_pairs": 25}


def test_parse_dataset_limits_rejects_unknown_dataset() -> None:
    with pytest.raises(ValueError, match="Unknown dataset"):
        direct_sweep.parse_dataset_limits(
            ["unknown=50"],
            valid_datasets={"oolong", "oolong_pairs"},
        )


def test_local_benchmark_system_prompt_enforces_local_protocol() -> None:
    prompt = runner.build_local_benchmark_system_prompt("s_niah")
    assert "tight context budget" in prompt
    assert "Never use ```python fences." in prompt
    assert "FINAL(...)" in prompt
    assert "Do not assume the literal phrase 'target value' appears" in prompt


def test_root_prompts_are_short_and_dataset_specific() -> None:
    assert runner.build_root_prompt("longbench_codeqa").endswith("A, B, C, or D.")
    assert "exact sorted pair list or NONE" in runner.build_root_prompt("oolong_pairs")
    assert "UUID" in runner.build_root_prompt("s_niah")


def test_longbench_prompt_mentions_question_block_extraction() -> None:
    system_prompt = runner.build_local_benchmark_system_prompt("longbench_codeqa")
    root_prompt = runner.build_root_prompt("longbench_codeqa")
    assert "Question:" in system_prompt
    assert "A/B/C/D" in root_prompt


def test_parse_args_defaults_enable_recursive_subcalls(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_local_benchmarks.py",
            "--dataset",
            "s_niah",
            "--output",
            "/tmp/out.jsonl",
        ],
    )
    args = runner.parse_args()
    assert args.max_depth == 2
    assert args.rlm_max_completion_tokens == 384


def test_rlm_prompt_generation_budget_accounts_for_initial_chat_messages(monkeypatch) -> None:
    monkeypatch.setattr(runner, "local_vllm_token_count", lambda **_: 10)

    budget = runner.rlm_prompt_generation_budget(
        dataset="s_niah",
        prompt="abc",
        root_prompt=runner.build_root_prompt("s_niah"),
        base_url="http://localhost:8000/v1",
        api_key="EMPTY",
        model_name="Qwen/Qwen2.5-3B-Instruct",
        max_context_len=493,
        max_completion_tokens=384,
    )

    assert budget["message_count"] == 3
    assert budget["prompt_content_tokens"] == 30
    assert budget["prompt_overhead_tokens"] == 80
    assert budget["prompt_tokens"] == 110
    assert budget["fits"] is False


def test_prompt_generation_budget_can_disable_local_context_cap(monkeypatch) -> None:
    monkeypatch.setattr(runner, "local_vllm_token_count", lambda **_: 10)

    budget = runner.prompt_generation_budget(
        prompt="abc",
        reference_answer="answer",
        base_url="http://localhost:8000/v1",
        api_key="EMPTY",
        model_name="Qwen/Qwen2.5-3B-Instruct",
        max_context_len=None,
        serialized_prompt=False,
    )

    assert budget["fits"] is True


def test_local_vllm_server_error_is_recordable() -> None:
    response = requests.Response()
    response.status_code = 500
    response._content = b"engine failed"
    exc = requests.HTTPError("500 error from local vLLM /chat/completions", response=response)

    assert runner.should_record_local_vllm_http_error("local_vllm", exc) is True
    assert runner.should_record_local_vllm_http_error("openai", exc) is False


def test_local_vllm_connection_error_is_recordable() -> None:
    exc = requests.ConnectionError("connection refused")

    assert runner.should_record_local_vllm_request_error("local_vllm", exc) is True
    assert runner.should_record_local_vllm_request_error("openai", exc) is False

    result = runner.skipped_local_vllm_request_error_result(
        exc,
        "direct",
        "token-budget check",
    )
    assert result["skipped"] is True
    assert "token-budget" in result["skip_reason"]


def test_parse_args_accepts_zero_as_no_context_cap(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_local_benchmarks.py",
            "--dataset",
            "s_niah",
            "--output",
            "/tmp/out.jsonl",
            "--max-context-len",
            "0",
        ],
    )

    args = runner.parse_args()

    assert args.max_context_len is None


def test_apply_filters_keeps_examples_with_known_large_context_lengths() -> None:
    examples = [
        runner.BenchmarkExample(
            example_id="large",
            dataset="s_niah",
            prompt="prompt",
            root_prompt=runner.build_root_prompt("s_niah"),
            reference_answer="answer",
            context_len=1_000_000,
            metadata={},
        )
    ]

    selected = runner.apply_filters(
        examples=examples,
        limit=None,
        shuffle=False,
        seed=42,
    )

    assert [example.example_id for example in selected] == ["large"]


def test_apply_filters_balances_limited_sample_across_context_buckets() -> None:
    examples = [
        runner.BenchmarkExample(
            example_id=f"{context_len}:{index}",
            dataset="oolong",
            prompt="prompt",
            root_prompt=runner.build_root_prompt("oolong"),
            reference_answer="answer",
            context_len=context_len,
            metadata={},
        )
        for context_len in (8192, 16384, 32768)
        for index in range(4)
    ]

    selected = runner.apply_filters(
        examples=examples,
        limit=5,
        shuffle=True,
        seed=0,
        balanced_context_sample=True,
    )
    counts = Counter(example.context_len for example in selected)

    assert len(selected) == 5
    assert set(counts) == {8192, 16384, 32768}
    assert max(counts.values()) - min(counts.values()) <= 1


def test_run_rlm_passes_recursive_depth_and_completion_cap(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeUsageSummary:
        def to_dict(self) -> dict[str, object]:
            return {"model_usage_summaries": {}}

    class FakeResult:
        response = "FINAL(2166941)"
        execution_time = 1.0
        usage_summary = FakeUsageSummary()
        metadata = None

    class FakeRLM:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def completion(self, prompt: str, root_prompt: str | None = None) -> FakeResult:
            captured["prompt"] = prompt
            captured["root_prompt"] = root_prompt
            return FakeResult()

    monkeypatch.setattr(runner, "RLM", FakeRLM)

    result = runner.run_rlm(
        dataset="s_niah",
        backend="local_vllm",
        model_name="Qwen/Qwen2.5-3B-Instruct",
        prompt="serialized prompt",
        root_prompt=runner.build_root_prompt("s_niah"),
        api_key="EMPTY",
        base_url="http://localhost:8000/v1",
        max_iterations=12,
        max_depth=2,
        max_completion_tokens=384,
    )

    assert result["response"] == "FINAL(2166941)"
    assert captured["max_depth"] == 2
    assert captured["backend_kwargs"]["max_tokens"] == 384
