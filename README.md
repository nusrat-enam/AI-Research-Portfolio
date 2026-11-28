# AI Research Portfolio — Nusrat Enam Fairin

M.Sc. Applied Artificial Intelligence student at **Hochschule Heilbronn (HHN)**, Germany<br>
B.Sc. Computer Science and Engineering, International Islamic University Chittagong (2023)

📧 nfairin@stud.hs-heilbronn.de

This repository collects my research projects. They cover LLM inference and benchmarking on GPU servers, transformer interpretability, and classical machine learning. Each folder contains the report, the code and the results.

---

## Projects

| # | Project | Area | Key tools |
|---|---------|------|-----------|
| 1 | [Recursive Language Models: Reproduction & HHN Benchmark](01-recursive-language-models/) | LLM agents, long-context reasoning, GPU inference | Python, vLLM, Docker, Qwen2.5 (3B–32B), 4× V100 DGX |
| 2 | [How Redundant Are Attention Heads?](02-attention-head-redundancy/) | Mechanistic interpretability of transformers | PyTorch, TransformerLens, nnsight, GPT-2 Small |
| 3 | [Heart Disease Diagnosis with Fisher Score](03-heart-disease-ml/) | Supervised ML, feature selection | scikit-learn, XGBoost |

### 1. Re-implementing and Extending Recursive Language Models
*Applied AI Lab, HHN — group project (2 members)*

- Re-implemented the Recursive Language Model (RLM) scaffold (arXiv:2512.24601). In this setup the LLM writes and runs Python in a REPL loop to work through long inputs piece by piece.
- Ran it on a 16 GB consumer GPU, then on a **4× Tesla V100 DGX station** with Qwen2.5 7B / 14B / 32B served by **vLLM** in Docker.
- Built **HHN MCQA**, a new benchmark: a scraper collected **325 PDFs from 63 study programmes**, and a pipeline turned them into **295 multiple-choice questions**.
- Finding: an **RLM capability threshold between 7B and 14B parameters**. At 14B, RLM beat direct prompting on ordering tasks (**67% vs. 33%**), while direct prompting won overall (78.3% at 32B).
- Debugged multi-GPU deployment: vLLM/CUDA mismatch on Volta GPUs, bfloat16 incompatibility, KV-cache overflow, and NCCL crashes with 70B models.

### 2. How Redundant Are Attention Heads?
*Mechanistic Interpretability course, HHN — with Rahul Patil*

- Ranked all **144 attention heads of GPT-2 Small** on the Indirect Object Identification task by zero ablation. The most important head (**L0H9**) is missing from the published circuit.
- Found minimal circuits with greedy search: **26 heads** (zero ablation) vs. **18 heads** (mean ablation), with only **0.222 overlap**.
- Measured self-repair (the "Hydra effect"): every one of the top-5 critical heads is over-compensated when removed (mean ratio **1.48**).
- Ran a partial scaling extension on **DeepSeek-R1-Distill-Llama-8B** via nnsight remote inference.

### 3. Performance Measurement in the Diagnosis of Heart Disease Using Fisher Score
*Bachelor research, IIUC — co-authored, unpublished*

- Combined the UCI Heart Disease and Framingham datasets; Fisher Score and Chi-square feature selection; MICE, simple and median imputation.
- Compared seven classifiers (Gradient Boosting, Logistic Regression, SVM, KNN, XGBoost, AdaBoost, Naive Bayes) using accuracy, cross-validation and ROC/AUC.

---

## Skills shown in these projects

- **Deep learning and transformers:** PyTorch, attention mechanisms, ablation studies, circuit analysis, LLM evaluation
- **GPU and infrastructure:** vLLM serving, Docker Compose, multi-GPU tensor parallelism, debugging CUDA and driver compatibility
- **Experimentation:** benchmark design, dataset construction, reproducible sweeps (fixed seeds, JSONL traces, CSV summaries)
- **Programming:** Python, plus JavaScript/TypeScript, Java and SQL

## Current direction

This semester I am taking **Machine Learning** and **Computer Vision**. I want to apply my experience with transformers and GPU-based experiments to **robot learning**: vision-language(-action) models and learning from demonstrations.
