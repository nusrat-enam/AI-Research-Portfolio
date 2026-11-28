from pathlib import Path

from local_rlm.benchmarks.summarize_local_runs import summarize_mode


def test_summarize_mode_counts_only_rows_with_present_mode(tmp_path: Path) -> None:
    path = tmp_path / "s_niah_qwen25_72b_both_seed0.jsonl"
    rows = [
        {
            "dataset": "s_niah",
            "direct": {
                "skipped": False,
                "exact_match": True,
                "execution_time": 1.25,
                "usage_summary": {
                    "total_calls": 1,
                    "total_input_tokens": 100,
                    "total_output_tokens": 8,
                },
            },
        },
        {
            "dataset": "s_niah",
            "direct": {
                "skipped": True,
                "usage_summary": None,
            },
            "rlm": {
                "skipped": False,
                "exact_match": True,
                "execution_time": 2.5,
                "usage_summary": {
                    "model_usage_summaries": {
                        "Qwen/Qwen2.5-72B-Instruct": {
                            "total_calls": 2,
                            "total_input_tokens": 250,
                            "total_output_tokens": 16,
                        }
                    }
                },
            },
        },
    ]

    direct_summary = summarize_mode(path, rows, "direct")
    rlm_summary = summarize_mode(path, rows, "rlm")

    assert direct_summary["mode"] == "direct"
    assert direct_summary["total_rows"] == 2
    assert direct_summary["runnable_rows"] == 1
    assert direct_summary["skipped_rows"] == 1
    assert direct_summary["model_slug"] == "qwen25_72b"

    assert rlm_summary["mode"] == "rlm"
    assert rlm_summary["total_rows"] == 1
    assert rlm_summary["runnable_rows"] == 1
    assert rlm_summary["skipped_rows"] == 0
    assert rlm_summary["total_calls"] == 2
