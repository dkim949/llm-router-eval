"""Write the bias/variance report and the diagnostic figures."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from router_eval.cli import LABELS
from router_eval.experiment import ESTIMATOR_NAMES, run_study, summarize


def _pyplot():
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    return plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    study = run_study(n=args.n, reps=args.reps, seed=args.seed)
    rows = summarize(study)
    figures = args.root / "reports" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    _plot_errors(study, figures / "estimator_error.png")
    _plot_overlap(study, figures / "propensity_overlap.png")
    _plot_outcomes(study, figures / "outcome_by_model.png")
    report = _render(study, rows)
    path = args.root / "reports" / "ope_bias_variance.md"
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {path}")


def _plot_errors(study, path: Path) -> None:
    plt = _pyplot()
    error = [study.estimates[name] - study.truth for name in ESTIMATOR_NAMES]
    labels = [LABELS[name] for name in ESTIMATOR_NAMES]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.boxplot(error, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1), labels, rotation=20, ha="right")
    ax.set_ylabel("Estimate minus full-table value")
    ax.set_title("Estimator error on one synthetic benchmark, many logs")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_overlap(study, path: Path) -> None:
    plt = _pyplot()
    # Same draw as replication 0: seed + 1. The histogram then matches the
    # weight quantiles stored on the study.
    from router_eval.data import generate_synthetic
    from router_eval.logging import sample_log, synthetic_behavior_probs

    outcomes = generate_synthetic(study.n, seed=study.seed)
    behavior = synthetic_behavior_probs(outcomes.features)
    reward_all = outcomes.reward(study.cost_weight)
    _, _, propensity = sample_log(
        reward_all, behavior, np.random.default_rng(study.seed + 1)
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(propensity, bins=40, color="#4C78A8", edgecolor="white")
    ax.axvline(
        study.min_propensity,
        color="#E45756",
        linewidth=1.2,
        label="minimum propensity",
    )
    ax.set_xlabel("Logged propensity pi_b(a | x)")
    ax.set_ylabel("Queries")
    ax.set_title("Overlap: propensity of the action the logging policy took")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_outcomes(study, path: Path) -> None:
    plt = _pyplot()
    x = np.arange(len(study.model_names))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    axes[0].bar(x, study.mean_quality, color="#4C78A8")
    axes[0].set_xticks(x, study.model_names)
    axes[0].set_ylabel("Mean quality")
    axes[0].set_ylim(0, 1)
    axes[1].bar(x, study.mean_cost, color="#F58518")
    axes[1].set_xticks(x, study.model_names)
    axes[1].set_ylabel("Mean cost")
    fig.suptitle("Potential outcomes on the synthetic table")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _render(study, rows: list[dict]) -> str:
    by_name = {row["estimator"]: row for row in rows}
    lines = [
        "# Off-policy estimates against a known router value",
        "",
        "One synthetic benchmark plays the role of RouterBench: every model has a",
        "quality and a cost on every query. A logging policy keeps one action per",
        "query. IPS, SNIPS, DM, DR, and Switch-DR see only that action, its reward,",
        "and the logged propensity. The truth is the target policy's value on the",
        "full table. The table is fixed. Each replication redraws the log.",
        "",
        f"- Queries: {study.n}. Replications: {study.reps}. Seed: {study.seed}.",
        f"- Reward: quality − {study.cost_weight:g} × cost.",
        f"- Logging-policy value: {study.logging_value:.4f}.",
        f"- Target-policy value: {study.truth:.4f}.",
        f"- Switch threshold τ = {study.switch_tau:g}.",
        "",
        "| Estimator | Mean | Bias | Std | RMSE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ESTIMATOR_NAMES:
        row = by_name[name]
        lines.append(
            f"| {LABELS[name]} | {row['mean']:.4f} | {row['bias']:+.4f} | "
            f"{row['std']:.4f} | {row['rmse']:.4f} |"
        )
    ips = by_name["ips"]
    dr_bad = by_name["dr_constant"]
    dm_bad = by_name["dm_constant"]
    dr_lin = by_name["dr_linear"]
    switch = by_name["switch_dr"]
    lines.extend(
        [
            "",
            "![Estimator error](figures/estimator_error.png)",
            "",
            "IPS bias is "
            f"{ips['bias']:+.4f} (RMSE {ips['rmse']:.4f}). "
            "With a constant outcome model that ignores which model ran, DM bias is "
            f"{dm_bad['bias']:+.4f} and DR bias is {dr_bad['bias']:+.4f}. "
            "The propensities are correct, so the DR correction removes that bias. "
            f"A linear q changes DR's RMSE to {dr_lin['rmse']:.4f}. "
            f"Switch-DR (τ = {study.switch_tau:g}) has bias {switch['bias']:+.4f} "
            f"and RMSE {switch['rmse']:.4f}. "
            "SNIPS is consistent rather than unbiased; at this sample size its "
            f"bias is {by_name['snips']['bias']:+.4f}.",
            "",
            "Overlap on the logged actions in the first replication: "
            f"minimum behavior propensity {study.min_propensity:.4f}, "
            f"mean importance weight {study.mean_weight:.3f}, "
            f"weight median {study.weight_quantiles['p50']:.2f}, "
            f"95th percentile {study.weight_quantiles['p95']:.2f}, "
            f"99th percentile {study.weight_quantiles['p99']:.2f}, "
            f"max {study.weight_quantiles['max']:.2f}. "
            f"{study.frac_weight_above_tau:.1%} of weights exceed τ.",
            "",
            "The oracle-q row uses the conditional mean reward from the generator.",
            "It is a ceiling for this reward definition, not a method you can run",
            "from a log that hid the other models.",
            "",
            "Regenerate with `uv run python scripts/build_report.py`.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
