# Re-implementing and Extending Recursive Language Models

**A Three-Phase Study on Local Reproduction and a Domain-Specific HHN University Benchmark**
Applied AI Lab, M.Sc. Applied AI, Hochschule Heilbronn · 2026 · group project (2 members); report by Nusrat Enam Fairin

📄 [Full report (PDF)](report/RLM_Report_Fairin.pdf) · 📊 [Final results (CSV)](results/dgx_summary.csv)

## What is an RLM?
A Recursive Language Model (Zhang, Kraska & Khattab, [arXiv:2512.24601](https://arxiv.org/abs/2512.24601)) is a wrapper used at inference time. The prompt is not fed into the model directly. Instead, it is stored as a variable in a Python REPL. The LLM writes code to inspect slices of it, reads the output, and repeats until it returns `FINAL(...)`. Because the model never has to attend over the full input at once, this avoids "context rot".

**Research question:** does the RLM advantage reported with GPT-5 still hold with small open-weight models and a real domain-specific dataset?

## The three phases

| Phase | What was done | Hardware | Models |
|-------|---------------|----------|--------|
| 1 | Structured review of the paper; identified gaps between the paper's setup and what is available locally | — | — |
| 2 | Local re-implementation of the full RLM stack | RTX 4070 Ti SUPER, 16 GB | Qwen2.5-3B/7B, Coder-3B/7B-AWQ |
| 3 | Scaled to a DGX station; built and integrated the new HHN MCQA benchmark | 4× Tesla V100-32GB | Qwen2.5-7B/14B/32B (70B attempted) |

## HHN MCQA: a new benchmark
- **Scraper** (`code/hhn-scraper/`): queries the Scrivito CMS API behind hs-heilbronn.de and collects **325 PDFs from 63 study programmes** in about 2 minutes, using plain HTTP calls with no browser automation.
- **Question pipeline:** `build_document_tree.py` → `build_question_set.py` / `build_cross_document_questions.py` → `rlm_adapter.py`
- **Result:** 295 four-option multiple-choice questions (about 2.0M tokens in total, 6.7K tokens per example on average)

| Task family | N | Type |
|-------------|---|------|
| hhn_browsecomp | 17 | Fact lookup |
| hhn_longbench | 266 | Long-context QA |
| hhn_oolong | 12 | Ordering / sequencing |

## Key results (DGX, HHN MCQA)

| Model | Direct | RLM | RLM slowdown |
|-------|--------|-----|--------------|
| Qwen2.5-7B | 67.1% | 10.2% | 5.3× |
| Qwen2.5-14B | 76.6% | 53.0% | 24× |
| Qwen2.5-32B | **78.3%** | 49.6% | 10.7× |

- **Capability threshold between 7B and 14B parameters:** below it, RLM collapses; above it, RLM becomes competitive.
- **RLM beats direct prompting on ordering tasks at 14B (67% vs. 33%)**, the task type where code-based decomposition helps most, as the paper predicts.
- **The 70B run failed** for four combined reasons: KV-cache overflow, no bfloat16 support on Volta GPUs, kernels optimised for Ampere, and an NCCL crash during tensor parallelism. A quantised 72B model is the suggested next step.

![DGX full evaluation run](results/screenshots/dgx_full_run.jpg)

## Code

```text
code/
├── hhn-scraper/          # HHN document scraper + benchmark question builder
└── rlm-dgx/              # RLM framework + local GPU / DGX evaluation layer
    ├── rlm/              # upstream RLM library (alexzhang13/rlm, MIT licence)
    ├── tests/            # upstream tests
    ├── local_rlm/        # local extension: vLLM client, Docker Compose profiles,
    │   │                 #   benchmark runners, DGX scripts
    │   └── outputs/dgx/hhn_extension/full3/   # final DGX results (JSONL + CSV)
    └── Data_analysis/    # data fetching helpers
```

**Attribution:** `rlm-dgx/rlm/` and the root project files come from the original authors' repository, [alexzhang13/rlm](https://github.com/alexzhang13/rlm) (MIT licence, see `LICENSE`). The Applied AI Lab work is in `local_rlm/`, `Data_analysis/` and `hhn-scraper/`. See [`PROJECT_STRUCTURE.md`](code/rlm-dgx/PROJECT_STRUCTURE.md).

**Running it:** see [`SUBMISSION_README.md`](code/rlm-dgx/SUBMISSION_README.md) for the full DGX evaluation command. A Hugging Face token goes in `Data_analysis/.env`; it is not included in this repository. The benchmark file `hhn_mcqa.jsonl` is not published here, because it is built from university documents. You can regenerate it with the scraper pipeline.

## Limitations
Small dataset (only 12 ordering examples), one institution, and mostly German-language documents. The questions were generated algorithmically.
