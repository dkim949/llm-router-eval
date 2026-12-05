"""Logging-policy simulator.

The behavior policy and the target policy are functions of the query features.
Their probabilities are known, which is the overlap / logged-propensity case.
Sampling hides every model's outcome except the one the behavior policy chose.
"""

from __future__ import annotations

import numpy as np

# Difficulty is feature column 0 in `generate_synthetic`.
# The behavior router escalates: hard queries move from `small` to `large`,
# and `mid` stays unlikely. The target router is a different rule that prefers
# `mid` on hard queries. Both have full support, so every importance weight is finite.
BEHAVIOR_BASE = np.array([1.0, -0.8, 0.2])
BEHAVIOR_SLOPE = np.array([-0.55, 0.0, 0.65])
TARGET_BASE = np.array([0.2, 0.6, -0.4])
TARGET_SLOPE = np.array([-0.15, 0.45, -0.1])
TARGET_TEMPERATURE = 0.35


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def synthetic_behavior_probs(features: np.ndarray) -> np.ndarray:
    """pi_b(a | x). Rows sum to 1 and every entry is positive."""
    difficulty = np.asarray(features, dtype=float)[:, 0]
    logits = BEHAVIOR_BASE[None, :] + difficulty[:, None] * BEHAVIOR_SLOPE[None, :]
    return softmax(logits)


def synthetic_target_probs(features: np.ndarray) -> np.ndarray:
    """pi_e(a | x) for the router we want to evaluate without deploying it."""
    difficulty = np.asarray(features, dtype=float)[:, 0]
    scores = TARGET_BASE[None, :] + difficulty[:, None] * TARGET_SLOPE[None, :]
    return softmax(scores / TARGET_TEMPERATURE)


def sample_log(
    reward_all: np.ndarray,
    behavior_probs: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw one action per query and keep only that action's reward.

    Returns action indices, observed rewards, and pi_b(a_i | x_i).
    """
    reward_all = np.asarray(reward_all, dtype=float)
    behavior_probs = np.asarray(behavior_probs, dtype=float)
    n, n_actions = reward_all.shape
    if behavior_probs.shape != (n, n_actions):
        raise ValueError("behavior_probs must match reward_all")
    if np.any(behavior_probs < 0):
        raise ValueError("probabilities must be non-negative")
    cdf = np.cumsum(behavior_probs, axis=1)
    draw = rng.random(n)
    action = (draw[:, None] > cdf).sum(axis=1)
    action = np.minimum(action, n_actions - 1).astype(int)
    rows = np.arange(n)
    return action, reward_all[rows, action], behavior_probs[rows, action]
