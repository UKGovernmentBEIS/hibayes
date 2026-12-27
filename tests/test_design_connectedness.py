"""Tests for the pre-fit design connectedness check."""

from __future__ import annotations

import warnings
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from hibayes.analysis_state import AnalysisState
from hibayes.process import ProcessConfig, audit_design_connectedness
from hibayes.process.design import audit_codes, audit_pair


# ---------------------------------------------------------------- graph and report


def test_connected_grid():
    report = audit_codes(
        np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2]), "model", "task"
    )
    assert report.is_connected and report.n_components == 1
    assert report.n_cells_observed == 4
    assert report.coverage == pytest.approx(4 / 6)


def test_two_components_and_sizes():
    # models 0 and 1 only ran tasks 0 and 1; models 2 and 3 only ran tasks 2 and 3
    rows = np.array([0, 1, 0, 1, 2, 3, 2, 3])
    cols = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    report = audit_codes(rows, cols, "model", "task")
    assert not report.is_connected and report.n_components == 2
    assert sorted(report.component_sizes) == [(2, 2), (2, 2)]
    message = report.message()
    assert "cannot separate cross-component differences" in message
    assert "pooling assumptions and priors" in message
    assert "alone" not in message


def test_one_shared_task_connects():
    rows = np.array([0, 1, 1, 2])
    cols = np.array([0, 0, 1, 1])  # model 1 links task 0 and task 1
    assert audit_codes(rows, cols, "model", "task").is_connected


def test_unobserved_levels_in_declared_grid():
    report = audit_codes(
        np.array([0, 0]), np.array([0, 1]), "model", "task", n_rows=3, n_cols=2
    )
    assert report.n_components == 1
    assert report.row_component["1"] == -1 and report.row_component["2"] == -1
    assert report.coverage == pytest.approx(2 / 6)  # declared grid is the denominator


def test_duplicate_observations_count_once():
    report = audit_codes(
        np.array([0, 0, 0, 1]), np.array([0, 0, 0, 0]), "model", "task"
    )
    assert report.n_cells_observed == 2 and report.coverage == pytest.approx(1.0)


def test_unsigned_codes_with_inferred_dimensions():
    report = audit_codes(
        np.array([0, 1], dtype=np.uint8),
        np.array([0, 1], dtype=np.uint32),
        "model",
        "task",
    )
    assert (report.n_rows, report.n_cols, report.n_components) == (2, 2, 2)


def test_bad_codes_raise():
    with pytest.raises(ValueError, match="out of range"):
        audit_codes(
            np.array([0, 3]), np.array([0, 0]), "model", "task", n_rows=2, n_cols=1
        )
    with pytest.raises(ValueError, match="no observations"):
        audit_codes(np.array([], dtype=int), np.array([], dtype=int), "model", "task")
    with pytest.raises(ValueError, match="2 row codes but 3 column codes"):
        audit_codes(np.array([0, 1]), np.array([0, 1, 1]), "model", "task")
    with pytest.raises(ValueError, match="1 labels for 2 levels"):
        audit_codes(
            np.array([0, 1]),
            np.array([0, 0]),
            "model",
            "task",
            row_levels=["a"],
            n_rows=2,
        )
    with pytest.raises(ValueError, match="not unique"):
        audit_codes(
            np.array([0, 1]), np.array([0, 0]), "model", "task", row_levels=[1, "1"]
        )
    with pytest.raises(ValueError, match="integers"):
        audit_codes(np.array([0.0, 1.0]), np.array([0, 0]), "model", "task")


def test_integer_and_string_levels_stay_apart():
    """Integer 1 and string "1" are different levels, as in extract_features."""
    data = pd.DataFrame(
        {"model": pd.Series([1, "1"], dtype=object), "task": ["t1", "t2"]}
    )
    report = audit_pair(data, "model", "task")
    assert report.n_rows == 2 and report.n_components == 2
    assert report.coverage == pytest.approx(0.5)
    assert len(report.row_component) == 2  # labels disambiguated, both levels listed


def test_pairwise_missing_rows_and_unused_categories():
    data = pd.DataFrame(
        {
            "model": pd.Categorical(["a", "a", "b", None], categories=["a", "b", "c"]),
            "task": ["t1", "t2", None, "t1"],
        }
    )
    report = audit_pair(data, "model", "task")
    assert report.n_excluded_rows == 2
    assert (report.n_rows, report.n_cols) == (
        1,
        2,
    )  # "b" only in a left-out row, "c" unused
    assert set(report.row_component) == {"a"}
    assert "2 row(s) with a missing value left out" in report.message()
    with pytest.raises(ValueError, match="no rows with both values"):
        audit_pair(pd.DataFrame({"model": [None], "task": ["t1"]}), "model", "task")


def test_every_pair_connected_but_linear_scaffold_trend_aliased():
    """The check is pairwise: it can pass when three factors are confounded.

    Three models x three tasks, every combination run once, with scaffold
    index = model index + task index. Each pair of factors is connected, but
    the linear scaffold trend gives the same predictions as linear model and
    task trends, so the additive design matrix is rank deficient.
    """
    rows = [(m, t, m + t) for m in range(3) for t in range(3)]
    data = pd.DataFrame(
        {
            "model": [f"m{m}" for m, _, _ in rows],
            "task": [f"t{t}" for _, t, _ in rows],
            "scaffold": [f"s{s}" for _, _, s in rows],
        }
    )
    for pair in [("model", "task"), ("model", "scaffold"), ("task", "scaffold")]:
        assert audit_pair(data, *pair).is_connected

    design = pd.get_dummies(data, drop_first=True).astype(float)
    design.insert(0, "intercept", 1.0)
    assert design.shape == (9, 9)
    assert np.linalg.matrix_rank(design.to_numpy()) == 8

    alias = pd.Series(
        {
            "intercept": 0,
            "model_m1": 1,
            "model_m2": 2,
            "task_t1": 1,
            "task_t2": 2,
            "scaffold_s1": -1,
            "scaffold_s2": -2,
            "scaffold_s3": -3,
            "scaffold_s4": -4,
        }
    )
    assert np.allclose(design[alias.index].to_numpy() @ alias.to_numpy(), 0.0)


# ---------------------------------------------------------------- processor


def _disconnected() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": ["a", "a", "b", "c", "c"],
            "task": ["t1", "t2", "t1", "t9", "t9"],
            "score": [1, 0, 1, 1, 0],
        }
    )


def test_processor_warns_without_display_and_keeps_data():
    data = _disconnected()
    with pytest.warns(UserWarning, match="model x task"):
        state = audit_design_connectedness()(AnalysisState(data=data))
    pd.testing.assert_frame_equal(state.processed_data, data)
    table = state.communicate["design_connectedness"]
    assert table.loc[0, "components"] == 2
    assert not table.loc[0, "connected"]
    assert table.loc[0, "rows_left_out"] == 0
    members = state.communicate["design_components_model_x_task"]
    assert set(members.columns) == {"factor", "level", "component"}


def test_processor_warns_through_display_logger():
    display = MagicMock()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no Python warning when a display is given
        audit_design_connectedness()(AnalysisState(data=_disconnected()), display)
    display.logger.warning.assert_called_once()
    assert "model x task" in display.logger.warning.call_args.args[0]


def test_processor_no_warning_on_connected_design():
    data = pd.DataFrame({"model": ["a", "a", "b"], "task": ["t1", "t2", "t2"]})
    display = MagicMock()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        state = audit_design_connectedness(on_disconnected="raise")(
            AnalysisState(data=data)
        )
        audit_design_connectedness()(AnalysisState(data=data), display)
    display.logger.warning.assert_not_called()
    assert bool(state.communicate["design_connectedness"].loc[0, "connected"])
    assert "design_components_model_x_task" not in state.communicate


def test_processor_raise_stops_and_keeps_tables_in_memory():
    state = AnalysisState(data=_disconnected())
    with pytest.raises(ValueError, match="disconnected"):
        audit_design_connectedness(on_disconnected="raise")(state)
    assert "design_connectedness" in state.communicate
    assert "design_components_model_x_task" in state.communicate


def test_held_out_rows_do_not_connect_the_training_design():
    data = pd.DataFrame(
        {"model": ["A", "B", "A"], "task": ["1", "2", "2"], "held_out": [0, 0, 1]}
    )
    # all rows: the held-out row links the two groups
    audit_design_connectedness(on_disconnected="raise")(AnalysisState(data=data.copy()))
    # training rows only: disconnected
    with pytest.raises(ValueError, match="disconnected"):
        audit_design_connectedness(on_disconnected="raise", test="held_out")(
            AnalysisState(data=data.copy())
        )
    with pytest.raises(ValueError, match="test column 'split' not found"):
        audit_design_connectedness(test="split")(AnalysisState(data=data.copy()))


def test_processor_rejects_bad_arguments():
    with pytest.raises(ValueError, match="on_disconnected"):
        audit_design_connectedness(on_disconnected="drop")
    with pytest.raises(ValueError, match="non-empty"):
        audit_design_connectedness(pairs=[])
    for bad in (["ab"], [None], [["model", "task", "scaffold"]], [["model", 1]]):
        with pytest.raises(ValueError, match="two columns"):
            audit_design_connectedness(pairs=bad)
    with pytest.raises(ValueError, match="two different columns"):
        audit_design_connectedness(pairs=[["model", "model"]])
    with pytest.raises(ValueError, match="not in data"):
        audit_design_connectedness(pairs=[["model", "agent"]])(
            AnalysisState(data=_disconnected())
        )


def test_bad_later_pair_leaves_no_partial_tables():
    state = AnalysisState(data=_disconnected())
    with pytest.raises(ValueError, match="not in data"):
        audit_design_connectedness(pairs=[["model", "task"], ["model", "agent"]])(state)
    assert not (state.communicate or {})


def test_processor_loads_from_config():
    config = ProcessConfig.from_dict(
        {
            "processors": [
                {
                    "audit_design_connectedness": {
                        "pairs": [["model", "task"]],
                        "on_disconnected": "raise",
                    }
                }
            ]
        }
    )
    (processor,) = config.enabled_processors
    with pytest.raises(ValueError, match="disconnected"):
        processor(AnalysisState(data=_disconnected()))
