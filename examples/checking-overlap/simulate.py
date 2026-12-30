"""Simulate the runs used in this example. Every model is equally good.

Run from this directory with ``uv run python simulate.py``; it rewrites the
CSV files in ``data/``, which are also committed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
RUNS = 20


def sample_runs(cells: pd.DataFrame, logit, runs: int, rng) -> pd.DataFrame:
    """One row per run: ``runs`` scored attempts at each row of ``cells``."""
    n_correct = rng.binomial(runs, 1 / (1 + np.exp(-np.asarray(logit))))
    rows = cells.loc[cells.index.repeat(runs)].reset_index(drop=True)
    attempt = np.tile(np.arange(runs), len(cells))
    rows["score"] = (attempt < np.repeat(n_correct, runs)).astype(int)
    return rows


def split_tasks(rng) -> pd.DataFrame:
    """Models a and b ran ten tasks; c and d ran ten others, a logit harder."""
    difficulty = np.r_[rng.normal(0, 0.5, 10), rng.normal(-1, 0.5, 10)]
    cells = pd.DataFrame(
        [
            (f"model-{m}", f"task-{t:02d}", t)
            for m in "abcd"
            for t in (range(10) if m in "ab" else range(10, 20))
        ],
        columns=["model", "task", "t"],
    )
    logit = 0.5 + difficulty[cells["t"]]
    return sample_runs(cells.drop(columns="t"), logit, RUNS, rng)


def three_factors(scaffold, rng) -> pd.DataFrame:
    """Three models x three tasks. Only the scaffold matters: +0.5 per step."""
    cells = pd.DataFrame(
        [(m, t, scaffold(m, t)) for m in range(3) for t in range(3)],
        columns=["m", "t", "s"],
    )
    logit = -0.5 + 0.5 * cells["s"]
    named = pd.DataFrame(
        {
            "model": "model-" + cells["m"].map(dict(enumerate("abc"))),
            "task": "task-" + cells["t"].astype(str),
            "scaffold": "scaffold-" + cells["s"].astype(str),
        }
    )
    return sample_runs(named, logit, 5 * RUNS, rng)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    split = split_tasks(np.random.default_rng(0))
    split.to_csv(DATA / "split-tasks.csv", index=False)

    # The same runs plus a single one: model-a tries one of the other tasks.
    link = pd.DataFrame({"model": ["model-a"], "task": ["task-10"], "score": [1]})
    pd.concat([split, link]).to_csv(DATA / "one-link.csv", index=False)

    # The scaffold number is model number + task number ...
    three_factors(lambda m, t: m + t, np.random.default_rng(1)).to_csv(
        DATA / "three-factors.csv", index=False
    )
    # ... or wraps round, so that every model meets every scaffold once.
    three_factors(lambda m, t: (m + t) % 3, np.random.default_rng(1)).to_csv(
        DATA / "latin-square.csv", index=False
    )
