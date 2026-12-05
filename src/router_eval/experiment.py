"""One fixed query table, many simulated logs, five estimators against the truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from router_eval.data import DEFAULT_COST_WEIGHT, generate_synthetic
from router_eval.estimators import (
    SWITCH_TAU,
    dm,
    dr,
    fit_linear_q,
    ips,
    snips,
    switch_dr,
)
from router_eval.logging import (
    sample_log,
    synthetic_behavior_probs,
    synthetic_target_probs,
)

ESTIMATOR_NAMES = (
    "ips",
    "snips",
    "dm_constant",
    "dm_linear",
    "dr_constant",
    "dr_linear",
    "dr_oracle",
    "switch_dr",
)


@dataclass(frozen=True)
class ReplicationStudy:
    truth: float
    logging_value: float
    estimates: dict[str, np.ndarray]
    model_names: tuple[str, ...]
    mean_quality: np.ndarray
    mean_cost: np.ndarray
    action_share: np.ndarray
    min_propensity: float
    weight_quantiles: dict[str, float]
    frac_weight_above_tau: float
    mean_weight: float
    n: int
    reps: int
    seed: int
    cost_weight: float
    switch_tau: float


def run_study(
    n: int = 5000,
    reps: int = 200,
    seed: int = 0,
    cost_weight: float = DEFAULT_COST_WEIGHT,
    switch_tau: float = SWITCH_TAU,
) -> ReplicationStudy:
    """Hide counterfactuals with a known behavior policy and score a fixed target.

    The query table is drawn once. Each replication redraws only the logged
    action. The ground truth is the target policy's value on the full table,

        V = mean_i sum_a pi_e(a | x_i) r_i(a),

    which is what RouterBench would give if every model had been run.
    """
    outcomes = generate_synthetic(n, seed=seed)
    reward_all = outcomes.reward(cost_weight)
    behavior = synthetic_behavior_probs(outcomes.features)
    target = synthetic_target_probs(outcomes.features)
    truth = float(np.mean(np.sum(target * reward_all, axis=1)))
    logging_value = float(np.mean(np.sum(behavior * reward_all, axis=1)))
    if outcomes.quality_mean is None:
        raise RuntimeError("synthetic table is missing conditional quality means")
    q_oracle = outcomes.quality_mean - cost_weight * outcomes.cost
    n_actions = outcomes.n_models

    buckets = {name: [] for name in ESTIMATOR_NAMES}
    diag_action = None
    diag_propensity = None
    for rep in range(reps):
        rng = np.random.default_rng(seed + 1 + rep)
        action, reward, propensity = sample_log(reward_all, behavior, rng)
        q_constant = np.full((n, n_actions), float(np.mean(reward)))
        q_linear = fit_linear_q(outcomes.features, action, reward, n_actions)
        buckets["ips"].append(ips(reward, action, propensity, target))
        buckets["snips"].append(snips(reward, action, propensity, target))
        buckets["dm_constant"].append(dm(q_constant, target))
        buckets["dm_linear"].append(dm(q_linear, target))
        buckets["dr_constant"].append(
            dr(reward, action, propensity, target, q_constant)
        )
        buckets["dr_linear"].append(dr(reward, action, propensity, target, q_linear))
        buckets["dr_oracle"].append(dr(reward, action, propensity, target, q_oracle))
        buckets["switch_dr"].append(
            switch_dr(reward, action, propensity, target, q_linear, tau=switch_tau)
        )
        if rep == 0:
            diag_action = action
            diag_propensity = propensity

    assert diag_action is not None and diag_propensity is not None
    weights = target[np.arange(n), diag_action] / diag_propensity
    quantiles = {
        "p50": float(np.quantile(weights, 0.50)),
        "p95": float(np.quantile(weights, 0.95)),
        "p99": float(np.quantile(weights, 0.99)),
        "max": float(np.max(weights)),
    }
    shares = np.bincount(diag_action, minlength=n_actions) / n
    return ReplicationStudy(
        truth=truth,
        logging_value=logging_value,
        estimates={
            name: np.asarray(values, dtype=float) for name, values in buckets.items()
        },
        model_names=outcomes.model_names,
        mean_quality=outcomes.quality.mean(axis=0),
        mean_cost=outcomes.cost.mean(axis=0),
        action_share=shares.astype(float),
        min_propensity=float(behavior.min()),
        weight_quantiles=quantiles,
        frac_weight_above_tau=float(np.mean(weights > switch_tau)),
        mean_weight=float(np.mean(weights)),
        n=n,
        reps=reps,
        seed=seed,
        cost_weight=cost_weight,
        switch_tau=switch_tau,
    )


def summarize(study: ReplicationStudy) -> list[dict[str, float | str]]:
    rows = []
    for name in ESTIMATOR_NAMES:
        values = study.estimates[name]
        error = values - study.truth
        rows.append(
            {
                "estimator": name,
                "mean": float(values.mean()),
                "bias": float(error.mean()),
                "std": float(values.std(ddof=1)),
                "rmse": float(np.sqrt(np.mean(error**2))),
            }
        )
    return rows
