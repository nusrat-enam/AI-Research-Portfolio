# How Redundant Are Attention Heads?

**Minimal Circuit Discovery and Self-Repair in GPT-2 Small on the Indirect Object Identification Task**
Nusrat Enam Fairin & Rahul Patil · Mechanistic Interpretability, M.Sc. Applied AI, Hochschule Heilbronn · 2026

📄 [Final report (PDF)](report/Attention_Head_Redundancy_Fairin_Patil.pdf)

![Top 30 heads by importance](figures/fig3_top30_barchart.png)

## Research question
GPT-2 Small has 144 attention heads. How many of them are actually needed for the Indirect Object Identification (IOI) task? When a critical head is removed, do the other heads compensate?

*IOI example:* "When Mary and John went to the store, John gave a drink to" → the model should predict **Mary**.

## Method
1. **Head importance ranking:** ablate each of the 144 heads alone and measure the drop in logit difference (correct name vs. repeated name).
2. **Minimal circuit discovery:** a dynamic greedy search (Michel et al., 2019) removes heads one by one until performance falls below 80% of baseline. It is run twice, with **zero ablation** and with **mean ablation**.
3. **Circuit comparison:** compare both circuits with each other and with the hand-identified circuit from Wang et al. (2022).
4. **Self-repair (Hydra effect):** for the five most critical heads, measure how much the other heads compensate when that head is removed.
5. **Scaling extension:** run a partial single-head ablation sweep on **DeepSeek-R1-Distill-Llama-8B** via the eDIF remote inference backend (nnsight).

## Key results
| Finding | Result |
|---------|--------|
| Most important head | **L0H9** (importance 0.728), which is *not* in the published Wang et al. circuit |
| Minimal circuit, zero ablation | 26 heads |
| Minimal circuit, mean ablation | 18 heads |
| Overlap between the two circuits (Jaccard) | 0.222 |
| Wang et al. head types recovered | 1 of 7 (zero) vs. 4 of 7 (mean) |
| Compensation ratio of the top-5 critical heads | all > 1.0, mean **1.48** |
| DeepSeek-8B (partial, 233 of 288 heads) | about 95% sparsity, vs. about 80% in GPT-2 Small |

**Takeaways:**
- The "minimal circuit" depends heavily on how you define *removing* a head.
- The network strongly over-compensates when its most important heads are removed.
- An automated, exhaustive search finds heads that hypothesis-driven analysis missed.

## Notebooks
Run them in order. Each one saves its outputs to `outputs/`, which the next notebook loads.

| Notebook | Content |
|----------|---------|
| [01_setup_dataset_baseline_ranking](notebooks/01_setup_dataset_baseline_ranking.ipynb) | IOI/ABC dataset generation and validation, baseline logit difference, ranking of all 144 heads, Figures 1–3 |
| [02_minimal_circuit_discovery](notebooks/02_minimal_circuit_discovery.ipynb) | Greedy circuit search (zero and mean ablation), circuits at 70/80/90%, Figures 4–6 |
| [03_circuit_comparison_hydra](notebooks/03_circuit_comparison_hydra.ipynb) | Circuit comparison and Hydra compensation analysis, Figures 7–9 |
| [04_edif_extension](notebooks/04_edif_extension.ipynb) | Single-head ablation on DeepSeek-R1-Distill via nnsight / eDIF remote inference (needs `EDIF_API_KEY`) |

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```
GPT-2 Small runs on a laptop. A GPU is recommended for notebooks 2 and 3 (about 20 minutes on an RTX 2060).

## Tools
PyTorch, TransformerLens, nnsight, NumPy, pandas, Matplotlib
