# llm-router-eval

Estimate how a new routing policy would perform using only logs from an old policy, without running it live.

An LLM router picks which model answers a query, trading quality against cost. Teams usually score a new router by running it online or by calling every candidate model on a benchmark. This library estimates that router's value from a log in which only the model the old router chose was observed.

## Question

A behavior router logs the query, the model it chose, that model's quality and cost, and the probability it assigned to the choice. The outcomes of the models it did not call are missing. Can inverse propensity scoring (IPS), self-normalized IPS (SNIPS), the direct method (DM), doubly robust estimation (DR), and Switch-DR recover the value of a different router?

RouterBench (Hu et al., 2024) already stores an outcome for every model on every query, so the target router's value is known if you are allowed to look. The check is: draw a logging policy, hide the other models, run the estimators, and compare them with that full-table value. A second module estimates the gain from choosing a large model instead of a small one (a conditional average treatment effect) and turns the estimate into a cost-aware rule. Week 1 fits a T-learner on a linear effect. The router bake-off is later.

## Why this matters for AI engineering

Changing a router — a new model, a new price, a tighter threshold — is a product decision, and the expensive part is serving the models the current router does not already call. A log with propensities is enough to estimate the reward of a router you have not shipped, which is the check you want before a live ramp. The estimate is only as good as the overlap. If the new router leans on a model the old one almost never called, the importance weights blow up and the number is noise. The point of the library is to make that calculation explicit and to show, on data where the answer is known, when it can be trusted.

## Method

Each query has potential outcomes: a quality score and a cost for every model. The reward is

```text
r = quality - λ · cost
```

with λ = 1 in the reported run. Quality on the synthetic table is 0 or 1. Cost is a model's base price times a per-query length factor (0.05, 0.20, and 0.55 before that factor). These are not API dollars.

The logging policy π_b and the target policy π_e are both functions of query difficulty. π_b escalates hard queries toward the large model and rarely calls the mid model. π_e prefers the mid model on hard queries. Both are soft, so every model has positive probability. The log keeps one action per query. The estimators see the feature vector, the chosen model, its reward, and π_b of that choice. They also see π_e, which you can compute without serving anything. They do not see the other models' rewards.

The full-table value, which is the ground truth, is

```text
V(π_e) = mean over queries of Σ_models π_e(model | query) · r(query, model)
```

| Estimator | Formula | What has to be right |
| --- | --- | --- |
| IPS | mean of w · r | logged propensities |
| SNIPS | sum(w · r) / sum(w) | logged propensities; normalized, so biased at finite n |
| DM | mean of Σ_a π_e(a\|x) q(x, a) | the outcome model q ≈ E[r \| x, a] |
| DR | mean of q(x, π_e) + w · (r − q(x, a)) | propensities or the outcome model |
| Switch-DR | DR, but the w term is dropped when w > τ | same, with a bias/variance knob |

w = π_e(a\|x) / π_b(a\|x). The formulas match the Open Bandit Pipeline estimators `InverseProbabilityWeighting`, `SelfNormalizedInverseProbabilityWeighting`, `DirectMethod`, `DoublyRobust`, and `SwitchDoublyRobust`. The implementation is NumPy. The two-row test was also run through Open Bandit Pipeline: IPS 0.5, SNIPS 1/3, DM 0.5, DR 0, and Switch-DR at τ = 1.5 equals 0.8.

The reported run draws one synthetic table of 5,000 queries and 200 logs. DM and DR are shown with a constant q (the mean logged reward, which ignores the model), a linear q fit on the log, and, for DR only, the generator's conditional mean. The constant-q pair is the doubly robust check: DM moves, DR should not. The oracle row is a ceiling, not a method you can run from a censored log. τ = 5.

Measured bias and RMSE are in [reports/ope_bias_variance.md](reports/ope_bias_variance.md).

![Estimator error](reports/figures/estimator_error.png)

On the seed-0 table the logging policy is worth 0.378 and the target router is worth 0.448. Over 200 redraws of the log, IPS averages 0.448 (RMSE 0.018). DM with a constant outcome model averages 0.378, bias −0.070, which is the gap between the two policies. DR with that same model averages 0.448 (bias +0.0004, RMSE 0.016). A linear outcome model brings DR's RMSE to 0.014, in line with the oracle-q row. Switch-DR at τ = 5 has RMSE 0.014 and a bias of −0.002; 7.4% of the weights in the displayed log exceed 5, and dropping them does not beat linear DR on this table.

## Assumptions

- **Overlap (positivity).** π_b(a \| x) > 0 whenever π_e(a \| x) > 0. Otherwise the weight is undefined and that action's reward is not identified from the log. The synthetic policies are soft by construction. The data card reports the minimum propensity and the weight tail.
- **No unobserved confounding given the logged propensities.** The behavior router chose the model from the logged context x and recorded π_b(a \| x). Under that condition the target policy's value is a function of the log. It fails when the live router used a signal that is not in the log (a hidden user state, a retry, a judge score) and that signal also affects the reward. Knowing the propensity is what buys this. A propensity model fit from an incomplete context does not.
- **The target policy is a function of the logged context.** Computing π_e(a \| x) does not require the missing rewards.
- **Queries are iid, and one query's model choice does not change another's outcome.**
- **For the large-versus-small effect,** the same overlap and conditional independence apply to that binary choice. Week 1 only checks a T-learner on a linear synthetic effect.

## Roadmap

| Week | Work |
| --- | --- |
| 1 | Synthetic table, logging simulator, IPS / SNIPS / DM / DR / Switch-DR, unbiasedness tests, bias/variance report |
| 2 | Same protocol on a locally downloaded RouterBench slice, compared with the full table |
| 3 | Propensity estimation when the log stores the action and not π_b; overlap and weight clipping |
| 4 | T-learner and X-learner for large versus small, checked against known potential outcomes |
| 5 | DR-learner and a cost-aware router; regret against the oracle router and the logging policy |
| 6 | Choosing the Switch-DR threshold, and interval estimates |
| 7 | Write-up against RouterBench, RouteLLM, and Triage |
| 8 | Sensitivity: propensity error, support mismatch, and the choice of λ |

## Status

| Piece | Status |
| --- | --- |
| Synthetic generator and RouterBench loader | Done. Loader covered with fixtures. The public pickle is not in the repo and has not been scored. |
| Logging simulator with known propensities | Done |
| IPS, SNIPS, DM, DR, Switch-DR | Done, with hand-derived and Monte Carlo tests |
| Bias/variance report | Done, synthetic table |
| RouterBench OPE against the full table | Not run |
| T-learner and cost threshold | Prototype on a linear synthetic effect |
| X-learner, DR-learner, router bake-off | Not started |

## Run

Python 3.12 and [uv](https://docs.astral.sh/uv/). No model API calls.

```bash
uv sync
uv run router-eval
uv run pytest
uv run python scripts/build_report.py
uv run python scripts/download_routerbench.py   # optional, gitignored
```

Pass a local file to `router_eval.data.load_routerbench`. Long form needs `sample_id`, `model_name`, `performance` (or `is_correct`), and `cost` (or `total_cost`). Wide form needs a quality column per model and `{model}|total_cost`.

## Prior work

- **RouterBench** (Hu, Bieker, Li, Jiang, Keigwin, Ranganath, Keutzer, Upadhyay, 2024, [arXiv:2403.12031](https://arxiv.org/abs/2403.12031)) evaluates routers on a full outcome table, so every counterfactual is observed. This repo uses that design as the oracle for off-policy checks. It does not reimplement their AIQ metric or their routers.
- **Open Bandit Pipeline** (Saito, Aihara, Matsutani, Narita; [zr-obp](https://github.com/st-tech/zr-obp)) is the reference library for IPS, SNIPS, DM, DR, and Switch-DR. The estimators here follow those definitions and are checked with a hand-derived example.
- **Triage** (Basavaraj R M and Aryan Bharat Kumar, [arXiv:2611.01174](https://arxiv.org/abs/2611.01174)) already logs one RouterBench arm under a behavior policy and compares IPS, self-normalized IPS, and DR with the full table for a triage policy. They report DR RMSE about half of IPS on that slice. This repo is a small library for the same style of check, plus Switch-DR and a treatment-effect router, not a serving system.
- **RouteLLM** (Ong et al., 2025, [arXiv:2406.18665](https://arxiv.org/abs/2406.18665)) learns a router from preference data and evaluates it as a trained model. It does not estimate a new policy from logged propensities.

## Data and license

Code is MIT. Data sources, the RouterBench license gap, and the overlap diagnostics are in [docs/data.md](docs/data.md). Claims are in [docs/hypotheses.md](docs/hypotheses.md).
