"""T-learner for the quality gap between a large model and a small model.

Week 1 checks the mechanic on a known linear effect. X-learner and DR-learner
are later. The router that uses the estimate is a threshold on extra cost.
"""

from __future__ import annotations

import numpy as np


def t_learner_cate(
    features: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
) -> np.ndarray:
    """Difference of two least-squares fits: mu_1(x) - mu_0(x).

    `treatment` is 1 for the large model and 0 for the small model.
    """
    features = np.asarray(features, dtype=float)
    treatment = np.asarray(treatment, dtype=int)
    outcome = np.asarray(outcome, dtype=float)
    if features.ndim == 1:
        features = features[:, None]
    design = np.column_stack([np.ones(len(outcome)), features])
    fitted = []
    for arm in (0, 1):
        mask = treatment == arm
        if int(mask.sum()) < design.shape[1]:
            raise ValueError(f"arm {arm} does not have enough rows to fit")
        coef, *_ = np.linalg.lstsq(design[mask], outcome[mask], rcond=None)
        fitted.append(design @ coef)
    mu0, mu1 = fitted
    return mu1 - mu0


def route_large_if_gain_exceeds_cost(
    cate: np.ndarray,
    cost_gap: np.ndarray,
    cost_weight: float,
) -> np.ndarray:
    """Choose the large model when the predicted quality gain exceeds the extra cost.

    Returns 1 for large and 0 for small. `cate` is in quality units.
    The comparison is cate(x) > cost_weight * (cost_large - cost_small).
    """
    gain = np.asarray(cate, dtype=float)
    extra = np.asarray(cost_gap, dtype=float)
    return (gain > cost_weight * extra).astype(int)
