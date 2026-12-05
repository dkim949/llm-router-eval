"""T-learner recovers a linear effect. The router is a cost threshold."""

from __future__ import annotations

import numpy as np

from router_eval.cate import route_large_if_gain_exceeds_cost, t_learner_cate


def test_t_learner_recovers_a_linear_cate():
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=(n, 1))
    treatment = rng.binomial(1, 0.5, size=n)
    true_cate = 0.5 + 2.0 * x[:, 0]
    outcome = 1.0 + x[:, 0] + treatment * true_cate + rng.normal(scale=0.1, size=n)
    estimated = t_learner_cate(x, treatment, outcome)
    correlation = np.corrcoef(estimated, true_cate)[0, 1]
    assert correlation > 0.95
    slope = np.polyfit(x[:, 0], estimated, 1)[0]
    assert abs(slope - 2.0) < 0.15


def test_cost_aware_router_is_a_threshold():
    cate = np.array([0.0, 0.2, 0.5])
    cost_gap = np.array([0.1, 0.1, 0.1])
    choice = route_large_if_gain_exceeds_cost(cate, cost_gap, cost_weight=1.0)
    assert list(choice) == [0, 1, 1]
