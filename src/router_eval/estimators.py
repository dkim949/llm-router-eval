"""Off-policy evaluation of an LLM router from logged decisions.

Estimators are the Horvitz–Thompson / inverse-propensity family used by the
Open Bandit Pipeline (Saito et al.), written out in NumPy:

- IPS:     mean(w * r)
- SNIPS:   sum(w * r) / sum(w)
- DM:      mean(sum_a pi_e(a|x) q(x, a))
- DR:      mean(q(x, pi_e) + w * (r - q(x, a)))
- Switch:  same as DR, with the correction dropped when w > tau

w = pi_e(a|x) / pi_b(a|x). q is an estimate of E[r | x, a].
"""

from __future__ import annotations

import numpy as np

SWITCH_TAU = 5.0


def importance_weight(
    target_probs: np.ndarray,
    action: np.ndarray,
    propensity: np.ndarray,
) -> np.ndarray:
    """w_i = pi_e(a_i | x_i) / pi_b(a_i | x_i) for the logged action."""
    reward_n = propensity.shape[0]
    chosen = np.asarray(target_probs, dtype=float)[np.arange(reward_n), action]
    pi_b = np.asarray(propensity, dtype=float)
    if np.any(pi_b <= 0):
        raise ValueError("logging propensities must be positive (overlap)")
    return chosen / pi_b


def ips(
    reward: np.ndarray,
    action: np.ndarray,
    propensity: np.ndarray,
    target_probs: np.ndarray,
) -> float:
    """Inverse propensity scoring. Unbiased when pi_b is correct and positive."""
    reward, action, propensity, target_probs = _logged(
        reward, action, propensity, target_probs
    )
    weight = importance_weight(target_probs, action, propensity)
    return float(np.mean(weight * reward))


def snips(
    reward: np.ndarray,
    action: np.ndarray,
    propensity: np.ndarray,
    target_probs: np.ndarray,
) -> float:
    """Self-normalized IPS. Consistent, and biased at finite n."""
    reward, action, propensity, target_probs = _logged(
        reward, action, propensity, target_probs
    )
    weight = importance_weight(target_probs, action, propensity)
    return float(np.sum(weight * reward) / np.sum(weight))


def dm(q_hat: np.ndarray, target_probs: np.ndarray) -> float:
    """Direct method. Accurate when q_hat matches E[r | x, a]."""
    q_hat = np.asarray(q_hat, dtype=float)
    target_probs = np.asarray(target_probs, dtype=float)
    _match_q(q_hat, target_probs)
    return float(np.mean(np.sum(target_probs * q_hat, axis=1)))


def dr(
    reward: np.ndarray,
    action: np.ndarray,
    propensity: np.ndarray,
    target_probs: np.ndarray,
    q_hat: np.ndarray,
) -> float:
    """Doubly robust. Unbiased if the propensities are right or if q_hat is right."""
    reward, action, propensity, target_probs = _logged(
        reward, action, propensity, target_probs
    )
    q_hat = np.asarray(q_hat, dtype=float)
    _match_q(q_hat, target_probs)
    weight = importance_weight(target_probs, action, propensity)
    q_pi = np.sum(target_probs * q_hat, axis=1)
    q_factual = q_hat[np.arange(len(action)), action]
    return float(np.mean(q_pi + weight * (reward - q_factual)))


def switch_dr(
    reward: np.ndarray,
    action: np.ndarray,
    propensity: np.ndarray,
    target_probs: np.ndarray,
    q_hat: np.ndarray,
    tau: float = SWITCH_TAU,
) -> float:
    """Switch-DR. Use the DR correction only when the importance weight is <= tau.

    When the weight is larger, that row contributes the direct-method term only.
    This is the Open Bandit Pipeline SwitchDoublyRobust estimator (Wang, Agarwal,
    Dudík). A finite tau lowers variance and gives up unbiasedness.
    """
    if tau < 0:
        raise ValueError("tau must be non-negative")
    reward, action, propensity, target_probs = _logged(
        reward, action, propensity, target_probs
    )
    q_hat = np.asarray(q_hat, dtype=float)
    _match_q(q_hat, target_probs)
    weight = importance_weight(target_probs, action, propensity)
    q_pi = np.sum(target_probs * q_hat, axis=1)
    q_factual = q_hat[np.arange(len(action)), action]
    correction = np.where(weight <= tau, weight, 0.0)
    return float(np.mean(q_pi + correction * (reward - q_factual)))


def fit_linear_q(
    features: np.ndarray,
    action: np.ndarray,
    reward: np.ndarray,
    n_actions: int,
) -> np.ndarray:
    """Fit E[r | x, a] with a separate linear model on the rows that took action a.

    Actions with too few logged rows fall back to the mean logged reward.
    The fit uses the same rows that the estimator scores. That is convenient
    and is not cross-fit, so a DR estimate that uses this q is not exactly unbiased.
    """
    features = np.asarray(features, dtype=float)
    action = np.asarray(action, dtype=int)
    reward = np.asarray(reward, dtype=float)
    if features.ndim == 1:
        features = features[:, None]
    n = len(reward)
    design = np.column_stack([np.ones(n), features])
    q_hat = np.empty((n, n_actions), dtype=float)
    fallback = float(np.mean(reward))
    min_rows = design.shape[1] + 1
    for arm in range(n_actions):
        mask = action == arm
        if int(mask.sum()) < min_rows:
            q_hat[:, arm] = fallback
            continue
        coef, *_ = np.linalg.lstsq(design[mask], reward[mask], rcond=None)
        q_hat[:, arm] = design @ coef
    return q_hat


def _logged(
    reward: np.ndarray,
    action: np.ndarray,
    propensity: np.ndarray,
    target_probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    reward = np.asarray(reward, dtype=float)
    action = np.asarray(action, dtype=int)
    propensity = np.asarray(propensity, dtype=float)
    target_probs = np.asarray(target_probs, dtype=float)
    n = reward.shape[0]
    if action.shape != (n,) or propensity.shape != (n,):
        raise ValueError("reward, action, and propensity must share length n")
    if target_probs.ndim != 2 or target_probs.shape[0] != n:
        raise ValueError("target_probs must have shape (n, n_actions)")
    if np.any(action < 0) or np.any(action >= target_probs.shape[1]):
        raise ValueError("action index out of range")
    return reward, action, propensity, target_probs


def _match_q(q_hat: np.ndarray, target_probs: np.ndarray) -> None:
    if q_hat.shape != target_probs.shape:
        raise ValueError("q_hat and target_probs must have the same shape")
