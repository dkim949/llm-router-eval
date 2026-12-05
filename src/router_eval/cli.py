"""Print a small off-policy check on the synthetic router log."""

from __future__ import annotations

from router_eval.experiment import run_study, summarize

LABELS = {
    "ips": "IPS",
    "snips": "SNIPS",
    "dm_constant": "DM constant q",
    "dm_linear": "DM linear q",
    "dr_constant": "DR constant q",
    "dr_linear": "DR linear q",
    "dr_oracle": "DR oracle q",
    "switch_dr": "Switch-DR",
}


def main() -> None:
    study = run_study(n=2000, reps=40, seed=0)
    print(
        f"Synthetic log n={study.n}, replications={study.reps}, "
        f"reward = quality - {study.cost_weight:g} * cost"
    )
    print(f"Logging policy value {study.logging_value:.4f}")
    print(f"Target policy value  {study.truth:.4f}")
    for row in summarize(study):
        name = LABELS[str(row["estimator"])]
        print(
            f"{name:<16} mean {row['mean']:.4f}  "
            f"bias {row['bias']:+.4f}  rmse {row['rmse']:.4f}"
        )


if __name__ == "__main__":
    main()
