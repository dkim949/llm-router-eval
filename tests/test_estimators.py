"""Hand-derived values and a Monte Carlo check against a known policy value.

The arithmetic matches Open Bandit Pipeline's definitions:

- InverseProbabilityWeighting: mean(w * r)
- SelfNormalizedInverseProbabilityWeighting: sum(w * r) / sum(w)
- DirectMethod: mean(sum_a pi_e(a|x) q(x, a))
- DoublyRobust: mean(q(x, pi_e) + w * (r - q(x, a)))
- SwitchDoublyRobust: drop the second term when w > tau
"""

from __future__ import annotations

import numpy as np
import pytest

from router_eval.estimators import dm, dr, ips, snips, switch_dr


def _hand_example():
    reward = np.array([1.0, 0.0])
    action = np.array([0, 1])
    propensity = np.array([0.5, 0.25])
    target = np.array([[0.5, 0.5], [0.5, 0.5]])
    q_hat = np.array([[0.4, 0.6], [0.2, 0.8]])
    return reward, action, propensity, target, q_hat


def test_hand_derived_ips_snips_dm_dr_switch():
    reward, action, propensity, target, q_hat = _hand_example()
    # w = [0.5/0.5, 0.5/0.25] = [1, 2]
    assert ips(reward, action, propensity, target) == pytest.approx(0.5)
    assert snips(reward, action, propensity, target) == pytest.approx(1 / 3)
    # q(x, pi) = [0.5, 0.5]
    assert dm(q_hat, target) == pytest.approx(0.5)
    # DR terms: 0.5 + 1*(1-0.4) and 0.5 + 2*(0-0.8) -> mean 0
    assert dr(reward, action, propensity, target, q_hat) == pytest.approx(0.0)
    # tau = 1.5 keeps the first weight and drops the second
    # mean(0.5 + 0.6, 0.5 + 0) = 0.8
    got = switch_dr(reward, action, propensity, target, q_hat, tau=1.5)
    assert got == pytest.approx(0.8)


def test_switch_with_infinite_tau_matches_dr():
    reward, action, propensity, target, q_hat = _hand_example()
    assert switch_dr(reward, action, propensity, target, q_hat, tau=np.inf) == dr(
        reward, action, propensity, target, q_hat
    )


def test_zero_propensity_is_rejected():
    reward = np.array([1.0])
    action = np.array([0])
    propensity = np.array([0.0])
    target = np.array([[0.5, 0.5]])
    try:
        ips(reward, action, propensity, target)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("expected a positivity error")


def test_ips_and_dr_unbiased_when_propensities_are_known():
    """Fixed potential outcomes. Only the logged action is resampled.

    mu = [0, 1], pi_b = [0.8, 0.2], pi_e = [0.2, 0.8], so V = 0.8.
    A constant q ignores the action. DM then estimates about 0.2.
    DR with that same q stays on 0.8 because the propensity is correct.
    An oracle q makes DM exact.
    """
    rng = np.random.default_rng(0)
    n = 4000
    reps = 80
    reward_all = np.tile(np.array([0.0, 1.0]), (n, 1))
    behavior = np.tile(np.array([0.8, 0.2]), (n, 1))
    target = np.tile(np.array([0.2, 0.8]), (n, 1))
    truth = 0.8
    q_oracle = reward_all.copy()
    ips_est = []
    dr_est = []
    dm_est = []
    dm_oracle = []
    for _ in range(reps):
        action = rng.choice(2, size=n, p=[0.8, 0.2])
        reward = reward_all[np.arange(n), action]
        propensity = behavior[np.arange(n), action]
        q_bad = np.full((n, 2), float(reward.mean()))
        ips_est.append(ips(reward, action, propensity, target))
        dr_est.append(dr(reward, action, propensity, target, q_bad))
        dm_est.append(dm(q_bad, target))
        dm_oracle.append(dm(q_oracle, target))
    assert abs(float(np.mean(ips_est)) - truth) < 0.03
    assert abs(float(np.mean(dr_est)) - truth) < 0.03
    assert abs(float(np.mean(dm_est)) - truth) > 0.4
    assert np.allclose(dm_oracle, truth)
