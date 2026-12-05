"""The synthetic study is unbiased for IPS and for DR with a bad outcome model."""

from __future__ import annotations

from router_eval.experiment import run_study


def test_synthetic_study_ips_and_dr_track_the_full_table():
    study = run_study(n=2000, reps=40, seed=1)
    for name in ("ips", "dr_constant", "dr_oracle"):
        bias = float(study.estimates[name].mean() - study.truth)
        assert abs(bias) < 0.05, f"{name} bias {bias}"
    assert study.min_propensity > 0.0
    assert study.logging_value != study.truth
