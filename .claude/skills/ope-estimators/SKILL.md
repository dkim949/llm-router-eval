---
name: ope-estimators
description: Add or change an off-policy estimator for logged router data. Use when editing IPS, SNIPS, DM, DR, or Switch-DR, or when checking a new estimator against a known policy value.
---

# OPE estimators

1. Read `src/router_eval/estimators.py`. Keep the formula in that file, in NumPy.
2. Add a hand-computed case to `tests/test_estimators.py` before changing the formula. The weights, the direct-method term, and the DR correction should be written out as numbers.
3. If the estimator is supposed to be unbiased when propensities are known, resample only the logged action on a fixed reward table and check that the mean estimate sits on the full-table value.
4. Do not fit the check by calling Open Bandit Pipeline from the implementation. A test may compare against it; the library itself stays NumPy.
5. Run `uv run pytest` and `uv run ruff check .`.
