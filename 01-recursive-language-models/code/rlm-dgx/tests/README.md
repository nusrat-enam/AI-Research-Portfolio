# Tests

This directory contains upstream RLM tests plus local integration coverage for
the Applied AI Lab overlay.

The local benchmark tests cover:

- dataset-specific exact-match scoring for `s_niah`, `oolong`, `oolong_pairs`,
  and `longbench_codeqa`
- local context-budget behavior and recursive depth defaults
- DGX/local sweep helpers such as `DATASET=LIMIT` parsing
- balanced `context_len` sampling for limited Oolong-family runs

Typical local check:

```bash
python -m pytest tests/test_local_benchmark_scoring.py -q
```

Some tests import optional local-run dependencies such as `python-dotenv`. In a
minimal environment they may be skipped until the project is installed with the
analysis/local extras.
