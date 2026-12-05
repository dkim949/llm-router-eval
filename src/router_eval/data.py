"""Potential outcomes for a router: every model's quality and cost on every query.

The synthetic generator mimics the RouterBench table (one row per query, a
performance score and a cost for each model) without copying that dataset.
`load_routerbench` reads a local long or wide file. It does not download data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_COST_WEIGHT = 1.0
MODEL_NAMES = ("small", "mid", "large")
# Base price before multiplying by a per-query length factor. Not API dollars.
MODEL_COST = np.array([0.05, 0.20, 0.55])
# Logit shift: larger models are more accurate, and the gap depends on the task.
MODEL_STRENGTH = np.array([-0.2, 0.6, 1.3])
TASK_NAMES = ("qa", "math", "code")
TASK_BONUS = np.array(
    [
        [0.4, 0.5, 0.6],
        [-0.6, 0.1, 1.0],
        [-0.3, 0.5, 0.7],
    ]
)


@dataclass(frozen=True)
class PotentialOutcomes:
    """Full counterfactual table. Estimators see a log, not this matrix."""

    sample_id: np.ndarray
    eval_name: np.ndarray
    features: np.ndarray
    model_names: tuple[str, ...]
    quality: np.ndarray
    cost: np.ndarray
    quality_mean: np.ndarray | None = None

    def reward(self, cost_weight: float = DEFAULT_COST_WEIGHT) -> np.ndarray:
        """r(x, a) = quality(x, a) - cost_weight * cost(x, a). Shape (n, n_models)."""
        return self.quality - cost_weight * self.cost

    @property
    def n_queries(self) -> int:
        return int(self.quality.shape[0])

    @property
    def n_models(self) -> int:
        return int(self.quality.shape[1])


def generate_synthetic(
    n: int,
    seed: int,
    cost_weight: float = DEFAULT_COST_WEIGHT,
) -> PotentialOutcomes:
    """Draw a RouterBench-shaped table from a known outcome model.

    Features are [difficulty, log prompt length, task one-hot]. Quality is a
    Bernoulli trial whose probability rises with model strength and falls with
    difficulty. Cost is the model's base price times prompt length. `cost_weight`
    is recorded by callers when they form the reward; it does not change the table.
    """
    del cost_weight  # reward is applied later so the table stays in quality/cost units
    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    task = rng.integers(0, len(TASK_NAMES), size=n)
    difficulty = rng.normal(0.0, 1.0, size=n)
    prompt_len = rng.uniform(0.6, 1.4, size=n)
    task_one_hot = np.eye(len(TASK_NAMES))[task]
    features = np.column_stack([difficulty, np.log(prompt_len), task_one_hot])
    logits = MODEL_STRENGTH[None, :] + TASK_BONUS[task] - 1.15 * difficulty[:, None]
    quality_mean = 1.0 / (1.0 + np.exp(-logits))
    quality = rng.binomial(1, quality_mean).astype(float)
    cost = MODEL_COST[None, :] * prompt_len[:, None]
    return PotentialOutcomes(
        sample_id=np.array([f"syn-{i}" for i in range(n)]),
        eval_name=np.array(TASK_NAMES)[task],
        features=features,
        model_names=MODEL_NAMES,
        quality=quality,
        cost=cost,
        quality_mean=quality_mean,
    )


def load_routerbench(path: str | Path) -> PotentialOutcomes:
    """Load a local RouterBench export. Refuses to invent a path or fetch the file.

    Long form needs sample_id, model_name, and a performance column
    (`performance` or `is_correct`) plus a cost column (`cost` or `total_cost`).
    Wide form needs `{model}` (quality) and `{model}|total_cost` or `{model}|cost`.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is not in the repo. Run scripts/download_routerbench.py "
            "and pass that local path. RouterBench is not redistributed here."
        )
    frame = _read_table(path)
    if _is_wide(frame.columns):
        return _from_wide(frame)
    return _from_long(frame)


def _read_table(path: Path):
    import pandas as pd

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(path)  # noqa: S301 — local file the user downloaded
    raise ValueError(f"unsupported file type {suffix}. Use .csv, .pkl, or .pickle")


def _is_wide(columns) -> bool:
    return any(
        str(col).endswith("|total_cost") or str(col).endswith("|cost")
        for col in columns
    )


def _from_long(frame) -> PotentialOutcomes:
    quality_col = _first_present(frame.columns, ("performance", "is_correct"))
    cost_col = _first_present(frame.columns, ("cost", "total_cost"))
    for col in ("sample_id", "model_name", quality_col, cost_col):
        if col not in frame.columns:
            raise ValueError(f"long-form RouterBench file is missing {col}")
    quality = frame.pivot_table(
        index="sample_id", columns="model_name", values=quality_col, aggfunc="mean"
    )
    cost = frame.pivot_table(
        index="sample_id", columns="model_name", values=cost_col, aggfunc="mean"
    )
    quality, cost = quality.align(cost, join="inner", axis=0)
    quality, cost = quality.align(cost, join="inner", axis=1)
    keep = quality.notna().all(axis=1) & cost.notna().all(axis=1)
    quality = quality.loc[keep]
    cost = cost.loc[keep]
    meta = _meta_by_sample(frame).loc[quality.index]
    return _pack(quality, cost, meta)


def _from_wide(frame) -> PotentialOutcomes:
    import pandas as pd

    if "sample_id" not in frame.columns:
        raise ValueError("wide-form RouterBench file is missing sample_id")
    cost_cols = [
        col
        for col in frame.columns
        if str(col).endswith("|total_cost") or str(col).endswith("|cost")
    ]
    models: list[str] = []
    quality_cols: list[str] = []
    chosen_cost_cols: list[str] = []
    for col in cost_cols:
        name = str(col).split("|", 1)[0]
        if name == "oracle":
            continue
        quality_col = _wide_quality_column(frame.columns, name)
        if quality_col is None:
            continue
        models.append(name)
        quality_cols.append(quality_col)
        chosen_cost_cols.append(str(col))
    if not models:
        raise ValueError("wide file has cost columns but no matching quality columns")
    packed = pd.DataFrame({"sample_id": frame["sample_id"].to_numpy()})
    for name, quality_col, cost_col in zip(
        models, quality_cols, chosen_cost_cols, strict=True
    ):
        packed[name] = pd.to_numeric(frame[quality_col], errors="coerce").to_numpy()
        packed[f"{name}__cost"] = pd.to_numeric(
            frame[cost_col], errors="coerce"
        ).to_numpy()
    packed = packed.groupby("sample_id", sort=True).mean(numeric_only=True)
    quality = packed[models]
    cost = packed[[f"{name}__cost" for name in models]]
    cost.columns = models
    keep = quality.notna().all(axis=1) & cost.notna().all(axis=1)
    quality = quality.loc[keep]
    cost = cost.loc[keep]
    meta = _meta_by_sample(frame).reindex(quality.index)
    return _pack(quality, cost, meta)


def _wide_quality_column(columns, model: str) -> str | None:
    columns = set(map(str, columns))
    for candidate in (model, f"{model}|performance", f"{model}|is_correct"):
        if candidate in columns:
            return candidate
    return None


def _meta_by_sample(frame):
    import pandas as pd

    columns = {}
    if "prompt" in frame.columns:
        columns["prompt"] = "first"
    if "eval_name" in frame.columns:
        columns["eval_name"] = "first"
    if not columns:
        index = pd.Index(frame["sample_id"].unique(), name="sample_id")
        return pd.DataFrame(index=index)
    return frame.groupby("sample_id", sort=True).agg(columns)


def _pack(quality, cost, meta) -> PotentialOutcomes:
    models = tuple(str(name) for name in quality.columns)
    sample_id = quality.index.to_numpy()
    n = len(sample_id)
    if "eval_name" in meta.columns:
        eval_name = meta["eval_name"].astype(str).to_numpy()
    else:
        eval_name = np.array(["unknown"] * n)
    features = _features(meta, eval_name)
    return PotentialOutcomes(
        sample_id=np.asarray(sample_id).astype(str),
        eval_name=eval_name,
        features=features,
        model_names=models,
        quality=quality.to_numpy(dtype=float),
        cost=cost.to_numpy(dtype=float),
        quality_mean=None,
    )


def _features(meta, eval_name: np.ndarray) -> np.ndarray:
    n = len(eval_name)
    if "prompt" in getattr(meta, "columns", []):
        length = meta["prompt"].astype(str).str.len().to_numpy(dtype=float)
        base = np.log1p(length)
    else:
        base = np.ones(n)
    levels = sorted(set(eval_name.tolist()))
    one_hot = np.column_stack([(eval_name == level).astype(float) for level in levels])
    return np.column_stack([base, one_hot])


def _first_present(columns, options: tuple[str, ...]) -> str:
    for name in options:
        if name in columns:
            return name
    raise ValueError(f"none of {options} found in columns")
