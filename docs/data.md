# Data card

Week 1 reports on a synthetic table. RouterBench is described so it can be downloaded locally. It is not in the git history, and the figures below are not computed from it.

## Synthetic router table

| | |
| --- | --- |
| Source | `router_eval.data.generate_synthetic` |
| What it is | Synthetic potential outcomes. One row per query, a 0/1 quality and a cost for each of three models (`small`, `mid`, `large`). |
| License | Generated in this repository. No upstream dataset. |
| Size in the report | 5,000 queries, 3 models, seed 0. Features: difficulty, log prompt length, and a task indicator (`qa`, `math`, `code`). |
| Reward | `quality - 1 · cost`. Costs start at 0.05, 0.20, and 0.55 and scale with prompt length. Not dollars. |

The generator is a stand-in for the RouterBench shape: a full outcome matrix, then a logging policy that keeps one cell per row. It is not a sample of RouterBench and it does not copy prompts or model responses.

Diagnostics below are for that seed-0 table and for one log drawn from it (the first replication in `reports/ope_bias_variance.md`). They are the quantities the estimators depend on.

- Overlap: minimum behavior propensity, and the distribution of the propensity on the action that was logged. A floor near zero means some target actions are barely identified.
- Importance weights: median, 95th, 99th, and max of π_e(a\|x) / π_b(a\|x) on that log, and the fraction above the Switch-DR threshold τ = 5.
- Outcomes: mean quality and mean cost of each model on the full table, before hiding anything. The log's action share is how often the behavior policy actually called each model.

![Logged propensity](../reports/figures/propensity_overlap.png)

The red line is the smallest behavior propensity on the table, across queries and models. The bars are the propensity of the action the logger took.

![Quality and cost by model](../reports/figures/outcome_by_model.png)

Numbers for seed 0, 5,000 queries, and the first log (behavior-policy draw with seed 1):

| | small | mid | large |
| --- | ---: | ---: | ---: |
| Mean quality | 0.432 | 0.679 | 0.844 |
| Mean cost | 0.050 | 0.201 | 0.553 |
| Share of logged actions | 0.597 | 0.090 | 0.313 |

The smallest behavior propensity on the table is 0.0076. On the logged actions, the median propensity is 0.58 and the minimum is 0.036. Importance weights have mean 0.99, median 0.38, 95th percentile 7.02, 99th percentile 9.86, and maximum 20.9. 7.4% exceed τ = 5. The mean near 1 is the overlap check: under a correct logging policy the average weight is 1. The long right tail is why IPS has more spread than DR in the report.

Logging-policy value 0.378. Target-policy value 0.448. Details and the estimator table are in [the report](../reports/ope_bias_variance.md). Regenerate with `uv run python scripts/build_report.py`.

## RouterBench

| | |
| --- | --- |
| Source | [withmartian/routerbench](https://huggingface.co/datasets/withmartian/routerbench) on Hugging Face. Paper: Hu et al., 2024, [arXiv:2403.12031](https://arxiv.org/abs/2403.12031). Code repo: [withmartian/routerbench](https://github.com/withmartian/routerbench). |
| Files | `routerbench_0shot.pkl` (about 100 MB), `routerbench_5shot.pkl`, `routerbench_raw.pkl`. The dataset card says over 30,000 prompts and responses from 11 LLMs. The paper says 405,467 inference outcomes. |
| Columns the loader accepts | Long: `sample_id`, `model_name`, `performance` or `is_correct`, `cost` or `total_cost`, optional `prompt` and `eval_name`. Wide: `sample_id`, a quality column named `{model}` (or `{model}\|performance`), and `{model}\|total_cost` or `{model}\|cost`. Appendix A.3 of the paper also lists `model_response` and `true_label`. The loader does not keep response text. |
| Features the loader builds | Log prompt length, when a prompt is present, and a one-hot of `eval_name`. Embeddings are ignored. |
| Size on disk | Not downloaded in this environment. `scripts/download_routerbench.py` writes `data/routerbench/`, which is gitignored. |

### License

Checked 2026-12-05. The Hugging Face dataset card README has task tags and a description, and it has **no `license` field**. The GitHub repository is MIT. That license covers the code, not these pickle files. The prompts come from other benchmarks (MMLU, GSM8K, HellaSwag, Winogrande, ARC, MBPP, MT-Bench, and a RAG set in the paper), which have their own terms, and the files also contain model responses and cost estimates.

The license of the compiled dataset is unclear. This repository does not redistribute it. Download a local copy if you have the right to, and keep it out of git:

```bash
uv run python scripts/download_routerbench.py --which 0shot
```

The pickle format can execute code on load. Load only a file you downloaded from that dataset.

Overlap, per-model quality, and cost on the real file are not reported here, because the file is not in the repo. Running the same diagnostics on a local download is week 2.
