"""Logging policies keep known propensities and hide the other models' rewards."""

from __future__ import annotations

import numpy as np

from router_eval.data import generate_synthetic
from router_eval.logging import (
    sample_log,
    synthetic_behavior_probs,
    synthetic_target_probs,
)


def test_sampler_returns_the_chosen_models_reward():
    reward_all = np.array([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]])
    behavior = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    action, reward, propensity = sample_log(
        reward_all, behavior, np.random.default_rng(0)
    )
    assert list(action) == [1, 0]
    assert list(reward) == [20.0, 1.0]
    assert list(propensity) == [1.0, 1.0]


def test_synthetic_policies_overlap_and_sum_to_one():
    outcomes = generate_synthetic(500, seed=2)
    behavior = synthetic_behavior_probs(outcomes.features)
    target = synthetic_target_probs(outcomes.features)
    assert behavior.shape == (500, 3)
    assert np.allclose(behavior.sum(axis=1), 1.0)
    assert np.allclose(target.sum(axis=1), 1.0)
    assert behavior.min() > 0.01
    assert target.min() > 0.0


def test_logged_reward_matches_the_potential_outcome():
    outcomes = generate_synthetic(300, seed=3)
    reward_all = outcomes.reward(1.0)
    behavior = synthetic_behavior_probs(outcomes.features)
    action, reward, propensity = sample_log(
        reward_all, behavior, np.random.default_rng(4)
    )
    rows = np.arange(len(action))
    assert np.allclose(reward, reward_all[rows, action])
    assert np.allclose(propensity, behavior[rows, action])
