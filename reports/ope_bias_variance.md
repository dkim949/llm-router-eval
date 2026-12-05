# Off-policy estimates against a known router value

One synthetic benchmark plays the role of RouterBench: every model has a
quality and a cost on every query. A logging policy keeps one action per
query. IPS, SNIPS, DM, DR, and Switch-DR see only that action, its reward,
and the logged propensity. The truth is the target policy's value on the
full table. The table is fixed. Each replication redraws the log.

- Queries: 5000. Replications: 200. Seed: 0.
- Reward: quality − 1 × cost.
- Logging-policy value: 0.3775.
- Target-policy value: 0.4475.
- Switch threshold τ = 5.

| Estimator | Mean | Bias | Std | RMSE |
| --- | ---: | ---: | ---: | ---: |
| IPS | 0.4475 | -0.0000 | 0.0182 | 0.0182 |
| SNIPS | 0.4481 | +0.0006 | 0.0164 | 0.0164 |
| DM constant q | 0.3776 | -0.0700 | 0.0043 | 0.0701 |
| DM linear q | 0.4496 | +0.0021 | 0.0142 | 0.0143 |
| DR constant q | 0.4479 | +0.0004 | 0.0161 | 0.0161 |
| DR linear q | 0.4472 | -0.0003 | 0.0140 | 0.0139 |
| DR oracle q | 0.4473 | -0.0003 | 0.0140 | 0.0140 |
| Switch-DR | 0.4457 | -0.0018 | 0.0142 | 0.0143 |

![Estimator error](figures/estimator_error.png)

IPS bias is -0.0000 (RMSE 0.0182). With a constant outcome model that ignores which model ran, DM bias is -0.0700 and DR bias is +0.0004. The propensities are correct, so the DR correction removes that bias. A linear q changes DR's RMSE to 0.0139. Switch-DR (τ = 5) has bias -0.0018 and RMSE 0.0143. SNIPS is consistent rather than unbiased; at this sample size its bias is +0.0006.

Overlap on the logged actions in the first replication: minimum behavior propensity 0.0076, mean importance weight 0.992, weight median 0.38, 95th percentile 7.02, 99th percentile 9.86, max 20.90. 7.4% of weights exceed τ.

The oracle-q row uses the conditional mean reward from the generator.
It is a ceiling for this reward definition, not a method you can run
from a log that hid the other models.

Regenerate with `uv run python scripts/build_report.py`.
