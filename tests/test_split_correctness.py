"""The train/test split keeps each row's values together.

``extract_features`` and ``extract_observed_feature`` split the table
separately. If they disagreed about which rows are held out, or in which
order, the model would be fitted to predictors and outcomes from different
rows without any error. Here every row's outcome is its own row number, so
each extracted value can be traced back to the row it came from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hibayes.analysis_state import AnalysisState
from hibayes.process import extract_features, extract_observed_feature


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = 200
    return pd.DataFrame(
        {
            "group": rng.choice(["delta", "alpha", "charlie", "bravo"], rows),
            "difficulty": 5 + 2 * rng.standard_normal(rows),
            "held_out": rng.random(rows) < 0.3,
            # The outcome identifies the row.
            "row": np.arange(rows, dtype=float),
        }
    )


@pytest.fixture(scope="module", params=["features first", "outcome first"])
def state(table, request) -> AnalysisState:
    steps = [
        extract_features(
            categorical_features=["group"],
            continuous_features=["difficulty"],
            standardise=True,
            test="held_out",
        ),
        extract_observed_feature(feature_name="row", test="held_out"),
    ]
    if request.param == "outcome first":
        steps.reverse()
    state = AnalysisState(data=table.copy())
    for step in steps:
        state = step(state)
    return state


def rows_of(features) -> np.ndarray:
    return np.asarray(features["obs"]).astype(int)


def test_every_row_is_in_exactly_one_part(table, state):
    train, test = rows_of(state.features), rows_of(state.test_features)
    assert sorted(np.concatenate([train, test])) == list(range(len(table)))
    assert not table.loc[train, "held_out"].any()
    assert table.loc[test, "held_out"].all()


@pytest.mark.parametrize("part", ["features", "test_features"])
def test_each_value_belongs_to_its_row(table, state, part):
    features = getattr(state, part)
    rows = rows_of(features)
    labels = np.asarray(state.coords["group"])[np.asarray(features["group_index"])]
    assert (labels == table.loc[rows, "group"].values).all()

    # Standardised with the training rows' mean and spread, for both parts.
    training = table.loc[~table["held_out"], "difficulty"]
    expected = (table.loc[rows, "difficulty"] - training.mean()) / training.std()
    np.testing.assert_allclose(features["difficulty"], expected, rtol=1e-4, atol=1e-4)


def test_training_predictor_is_standardised_and_held_out_is_not_refitted(state):
    train = np.asarray(state.features["difficulty"])
    np.testing.assert_allclose(train.mean(), 0, atol=1e-5)
    np.testing.assert_allclose(train.std(ddof=1), 1, rtol=1e-4)
    # The held-out rows use the training statistics, so they are not exactly
    # standard themselves.
    held_out = np.asarray(state.test_features["difficulty"])
    assert abs(held_out.mean()) > 1e-3
