"""Tests for the combine option of merge_scout_results."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hibayes.analysis_state import AnalysisState
from hibayes.process import groupby, merge_scout_results


@pytest.fixture
def merge(monkeypatch):
    """Run the processor on given Scout results; inspect-scout is optional."""

    def run(results: dict, data: dict | None = None, **kwargs) -> AnalysisState:
        scan = SimpleNamespace(scanners={"judge": pd.DataFrame(results)})
        fake_scout = SimpleNamespace(scan_results_df=lambda path: scan)
        monkeypatch.setitem(sys.modules, "inspect_scout", fake_scout)
        data = data or {"transcript_id": ["a", "b", "c"], "score": [1, 0, 0]}
        processor = merge_scout_results(
            scout_scan_path="scan", scanner_name="judge", **kwargs
        )
        return processor(AnalysisState(data=pd.DataFrame(data)))

    return run


IDS = ["a", "a", "a", "b", "b", "c"]
FLAGS = [True, False, False, False, False, True]


@pytest.mark.parametrize(
    "combine, expected",
    [
        ("any", [True, False, True]),
        ("all", [False, False, True]),
        ("mean", [1 / 3, 0, 1]),
        ("max", [1, 0, 1]),
        ("count", [3, 2, 1]),
    ],
)
def test_true_false_results_become_one_per_sample(merge, combine, expected):
    state = merge({"transcript_id": IDS, "value": FLAGS}, combine=combine)
    assert state.processed_data["score"].tolist() == [1, 0, 0]
    assert state.processed_data["judge_value"].tolist() == pytest.approx(expected)


@pytest.mark.parametrize("combine, expected", [("mean", [2, 4.5]), ("max", [3, 5])])
def test_numbers(merge, combine, expected):
    data = {"transcript_id": ["a", "b"], "score": [1, 0]}
    results = {"transcript_id": ["a", "a", "b", "b"], "value": [1, 3, 4, 5]}
    state = merge(results, data, combine=combine)
    assert state.processed_data["judge_value"].tolist() == expected


def test_samples_are_counted_once(merge):
    data = {"transcript_id": ["a", "b"], "model": ["m", "m"], "score": [1, 0]}
    results = {"transcript_id": ["a", "a", "a", "b"], "value": [True] * 4}
    state = groupby(groupby_columns=["model"])(merge(results, data, combine="any"))
    assert state.processed_data["n_correct"].tolist() == [1]
    assert state.processed_data["n_total"].tolist() == [2]


@pytest.mark.parametrize(
    "combine, expected", [("any", [False, True]), ("all", [False, True])]
)
def test_values_stored_as_text_are_read_by_type(merge, combine, expected):
    """Scout stores values as text when a scan has results of several types."""
    data = {"transcript_id": ["a", "b"], "score": [1, 0]}
    results = {
        "transcript_id": ["a", "a", "b", "b"],
        "value": ["false", "false", "true", None],
        "value_type": ["boolean", "boolean", "boolean", "null"],
    }
    state = merge(results, data, combine=combine)
    assert state.processed_data["judge_value"].tolist() == expected


@pytest.mark.parametrize("combine", ["any", "all", "mean", "max"])
def test_sample_without_any_value_is_missing(merge, combine):
    results = {"transcript_id": ["a", "b", "b"], "value": [True, None, None]}
    value = merge(results, combine=combine).processed_data["judge_value"]
    assert value.isna().tolist() == [False, True, True]


def test_count_ignores_results_without_a_value(merge):
    results = {"transcript_id": ["a", "a", "b"], "value": ["x", None, None]}
    value = merge(results, combine="count").processed_data["judge_value"]
    assert value.tolist()[:2] == [1, 0]
    assert np.isnan(value.iloc[2])  # not in the scan at all


def test_other_columns_are_kept_only_where_results_agree(merge):
    results = {
        "transcript_id": ["a", "a", "b", "b", "c", "c"],
        "value": [True] * 6,
        "explanation": ["same", "same", "one", "two", "one", None],
    }
    state = merge(results, combine="any")
    explanation = state.processed_data["judge_explanation"]
    assert explanation.iloc[0] == "same"
    assert explanation.isna().tolist() == [False, True, True]


@pytest.mark.parametrize("missing", [None, np.nan])
def test_missing_join_values_match_nothing(merge, missing):
    data = {"transcript_id": np.array(["a", None], dtype=object), "score": [1, 0]}
    ids = np.array(["a", None, missing], dtype=object)
    state = merge({"transcript_id": ids, "value": [True] * 3}, data, combine="any")
    assert state.processed_data["score"].tolist() == [1, 0]
    assert state.processed_data["judge_value"].isna().tolist() == [False, True]


def test_different_join_column_names(merge):
    data = {"id": ["a", "b"], "score": [1, 0]}
    metadata = ['{"item": "a"}', '{"item": "a"}', '{"item": "b"}']
    results = {"transcript_metadata": metadata, "value": [1, 2, 3]}
    state = merge(results, data, combine="max", join_on_left="id", join_on_right="item")
    assert list(state.processed_data.columns) == ["id", "score", "judge_value"]
    assert state.processed_data["judge_value"].tolist() == [2, 3]


@pytest.mark.parametrize(
    "combine, value", [("any", 1), ("all", "yes"), ("mean", "yes"), ("max", [1])]
)
def test_values_of_the_wrong_type_raise(merge, combine, value):
    with pytest.raises(ValueError, match=f"combine='{combine}' needs .*'judge'"):
        merge({"transcript_id": ["a"], "value": [value]}, combine=combine)


def test_unknown_method_raises(merge):
    with pytest.raises(ValueError, match="unknown combine method 'median'"):
        merge({"transcript_id": ["a"], "value": [1]}, combine="median")


def test_value_must_be_kept(merge):
    with pytest.raises(ValueError, match="must be in columns_to_keep"):
        merge(
            {"transcript_id": ["a"], "value": [1]},
            combine="max",
            columns_to_keep=["explanation"],
        )
