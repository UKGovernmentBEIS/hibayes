"""Regression tests for review findings in hibayes.process."""

import numpy as np
import pandas as pd
import pytest

from hibayes.analysis_state import AnalysisState
from hibayes.process import (
    drop_rows_with_missing_features,
    extract_features,
    extract_observed_feature,
    groupby,
    map_columns,
)
from hibayes.process.process_config import ProcessConfig
from hibayes.registry import registry_info


@pytest.fixture
def data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": ["a", "a", "b", "b", "c", "c"],
            "task": ["t1", "t2"] * 3,
            "score": [1, 0, 1, 1, 0, 0],
        }
    )


def test_observed_feature_rejects_integers_outside_int32():
    state = AnalysisState(data=pd.DataFrame({"score": [3_000_000_000, 1, 2]}))
    with pytest.raises(ValueError, match="outside the range of int32"):
        extract_observed_feature()(state)


def test_continuous_feature_rejects_integers_outside_int32():
    state = AnalysisState(data=pd.DataFrame({"tokens": [2**40, 1, 2]}))
    with pytest.raises(ValueError, match="'tokens'.*outside the range of int32"):
        extract_features(continuous_features=["tokens"])(state)


def test_integers_inside_int32_are_unchanged():
    values = [2**31 - 1, -(2**31), 0]
    state = AnalysisState(data=pd.DataFrame({"score": values}))
    state = extract_observed_feature()(state)
    assert np.asarray(state.features["obs"]).tolist() == values


def test_observed_feature_rejects_missing_values():
    state = AnalysisState(data=pd.DataFrame({"score": [1.0, np.nan, 0.0]}))
    with pytest.raises(ValueError, match="'score' has 1 missing value"):
        extract_observed_feature()(state)


def test_observed_feature_splits_on_integer_test_column(data):
    data["is_test"] = [0, 0, 0, 0, 1, 1]
    state = AnalysisState(data=data)
    state = extract_features(categorical_features=["model"], test="is_test")(state)
    state = extract_observed_feature(test="is_test")(state)

    assert np.asarray(state.features["obs"]).tolist() == [1, 0, 1, 1]
    assert np.asarray(state.test_features["obs"]).tolist() == [0, 0]
    assert len(state.features["model_index"]) == 4
    assert len(state.test_features["model_index"]) == 2


def test_observed_feature_missing_test_column_names_the_column(data):
    state = AnalysisState(data=data)
    with pytest.raises(ValueError, match="test column 'is_test' not found"):
        extract_observed_feature(test="is_test")(state)


def test_extractors_with_different_test_split_raise(data):
    data["is_test"] = [False] * 4 + [True] * 2
    state = AnalysisState(data=data)
    state = extract_observed_feature(test="is_test")(state)
    # a mistyped test column leaves these features unsplit
    with pytest.raises(ValueError, match="'obs' .*test split: is_test"):
        extract_features(categorical_features=["model"], test="typo")(state)


def test_features_extracted_before_groupby_raise(data):
    state = AnalysisState(data=data)
    state = extract_observed_feature()(state)
    state = groupby(groupby_columns=["model"])(state)
    with pytest.raises(ValueError, match=r"'obs' \(6 rows"):
        extract_features(
            categorical_features=["model"], continuous_features=["n_total"]
        )(state)


def test_features_extracted_before_dropping_rows_raise(data):
    data.loc[1, "model"] = None
    state = AnalysisState(data=data)
    state = extract_features(categorical_features=["task"])(state)
    state = drop_rows_with_missing_features(feature_names=["model"])(state)
    with pytest.raises(ValueError, match=r"'task_index' \(6 rows"):
        extract_observed_feature()(state)


def test_reextracting_after_row_change_is_allowed(data):
    data.loc[1, "model"] = None
    state = AnalysisState(data=data)
    state = extract_observed_feature()(state)
    state = drop_rows_with_missing_features(feature_names=["model"])(state)
    # the stale feature is replaced, so nothing is out of step
    state = extract_observed_feature()(state)
    state = extract_features(categorical_features=["model"])(state)
    assert len(state.features["obs"]) == len(state.features["model_index"]) == 5


def test_features_already_on_the_state_do_not_block_extraction(data):
    # e.g. a state loaded from disk, processed again with different rows
    state = AnalysisState(data=data)
    state.features = {"obs": np.zeros(99), "model_index": np.zeros(99)}
    state = extract_observed_feature()(state)
    state = extract_features(categorical_features=["model"])(state)
    assert len(state.features["obs"]) == len(state.features["model_index"]) == 6


def test_groupby_rejects_missing_group_keys(data):
    data.loc[1, "model"] = None
    state = AnalysisState(data=data)
    with pytest.raises(ValueError, match=r"groupby: columns \['model'\] have missing"):
        groupby(groupby_columns=["model", "task"])(state)


def test_groupby_dropna_kwarg_is_respected(data):
    data.loc[1, "model"] = None
    state = AnalysisState(data=data.copy())
    state = groupby(groupby_columns=["model"], dropna=False)(state)
    assert state.processed_data["n_total"].sum() == 6

    state = AnalysisState(data=data.copy())
    state = groupby(groupby_columns=["model"], dropna=True)(state)
    assert state.processed_data["n_total"].sum() == 5


def test_groupby_rejects_fractional_scores(data):
    data["score"] = [1.0, 0.5, 1.0, 1.0, 0.0, 0.0]
    state = AnalysisState(data=data)
    with pytest.raises(ValueError, match="non-integer counts"):
        groupby(groupby_columns=["model"])(state)


def test_groupby_accepts_float_zero_one_scores(data):
    data["score"] = data["score"].astype(float)
    state = AnalysisState(data=data)
    state = groupby(groupby_columns=["model"])(state)
    assert state.processed_data["n_correct"].tolist() == [1.0, 2.0, 0.0]
    assert state.processed_data["n_total"].tolist() == [2, 2, 2]


def test_category_order_rejects_duplicates():
    state = AnalysisState(
        data=pd.DataFrame({"model": [1, 2, 10, 2], "score": [1, 0, 1, 1]})
    )
    with pytest.raises(ValueError, match="more than once"):
        extract_features(
            categorical_features=["model"], category_order={"model": [2, 2, 1, 10]}
        )(state)


def test_map_columns_rejects_duplicate_column_names(data):
    data["score2"] = 0.5
    state = AnalysisState(data=data)
    with pytest.raises(ValueError, match="more than one column called"):
        map_columns(column_mapping={"score2": "score"})(state)


def test_map_columns_can_swap_names(data):
    state = AnalysisState(data=data)
    state = map_columns(column_mapping={"model": "task", "task": "model"})(state)
    assert state.processed_data["model"].tolist() == ["t1", "t2"] * 3


def test_processor_builder_accepts_positional_arguments(data):
    processor = groupby(["model"])
    assert registry_info(processor).name == "groupby"
    state = processor(AnalysisState(data=data))
    assert state.processed_data["n_total"].tolist() == [2, 2, 2]


@pytest.mark.parametrize(
    "processors", [[{"groupby": None}], {"groupby": None}], ids=["list", "mapping"]
)
def test_config_processor_without_kwargs(processors):
    config = ProcessConfig.from_dict({"processors": processors})
    assert [registry_info(p).name for p in config.enabled_processors] == ["groupby"]


def test_config_rejects_processors_that_are_not_a_list_or_mapping():
    with pytest.raises(ValueError, match=r"use 'processors: \[extract_features\]'"):
        ProcessConfig.from_dict({"processors": "extract_features"})
