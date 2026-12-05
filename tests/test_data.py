"""Synthetic table and the RouterBench loader. No dataset file is committed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from router_eval.data import generate_synthetic, load_routerbench


def test_synthetic_table_is_deterministic_and_shaped_like_routerbench():
    first = generate_synthetic(40, seed=7)
    second = generate_synthetic(40, seed=7)
    assert first.model_names == ("small", "mid", "large")
    assert first.quality.shape == (40, 3)
    assert first.cost.shape == (40, 3)
    assert set(np.unique(first.quality)).issubset({0.0, 1.0})
    assert np.all(first.cost > 0)
    assert first.quality_mean is not None
    assert np.all((first.quality_mean > 0) & (first.quality_mean < 1))
    assert np.array_equal(first.quality, second.quality)
    reward = first.reward(1.0)
    assert np.allclose(reward, first.quality - first.cost)


def test_missing_routerbench_file_points_at_the_download_script():
    try:
        load_routerbench(Path("/tmp/does-not-exist-routerbench.pkl"))
    except FileNotFoundError as exc:
        assert "download_routerbench.py" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")


def test_long_form_loader(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "sample_id": ["q1", "q1", "q2", "q2"],
            "model_name": ["large", "small", "large", "small"],
            "performance": [1.0, 0.0, 1.0, 1.0],
            "cost": [0.5, 0.1, 0.5, 0.1],
            "eval_name": ["math", "math", "qa", "qa"],
            "prompt": ["abcd", "abcd", "ab", "ab"],
        }
    )
    path = tmp_path / "long.csv"
    frame.to_csv(path, index=False)
    loaded = load_routerbench(path)
    assert loaded.model_names == ("large", "small")
    # pivot sorts sample ids: q1 then q2
    assert list(loaded.sample_id) == ["q1", "q2"]
    assert loaded.quality[0, 0] == 1.0
    assert loaded.quality[0, 1] == 0.0
    assert np.allclose(loaded.cost[:, 1], [0.1, 0.1])


def test_wide_form_loader(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "sample_id": ["q1", "q2"],
            "eval_name": ["math", "qa"],
            "prompt": ["hello", "hi"],
            "small": [1, 0],
            "small|total_cost": [0.05, 0.05],
            "large": [1, 1],
            "large|total_cost": [0.80, 0.80],
        }
    )
    path = tmp_path / "wide.csv"
    frame.to_csv(path, index=False)
    loaded = load_routerbench(path)
    assert loaded.model_names == ("small", "large")
    assert loaded.quality.shape == (2, 2)
    assert loaded.quality[1, 0] == 0.0
    assert loaded.cost[0, 1] == 0.80
    assert loaded.features.shape[0] == 2
