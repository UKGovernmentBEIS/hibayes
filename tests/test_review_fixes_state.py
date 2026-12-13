"""Regression tests for review findings in analysis_state.py (saving, loading,
model names, summaries, best-model selection)."""

from __future__ import annotations

import json

import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hibayes.analysis_state import MANIFEST_NAME, AnalysisState, ModelAnalysisState
from hibayes.model import ModelConfig


def _dummy_model(features):
    pass


def _other_model(features):
    pass


def _idata(draws: int = 20, seed: int = 0) -> az.InferenceData:
    rng = np.random.default_rng(seed)
    return az.InferenceData(
        posterior=xr.Dataset(
            {"theta": (["chain", "draw"], rng.normal(size=(2, draws)))}
        )
    )


def _model_state(tag=None, model=_dummy_model, draws: int = 20, **kwargs):
    return ModelAnalysisState(
        model=model,
        model_config=ModelConfig(tag=tag),
        inference_data=_idata(draws),
        is_fitted=True,
        **kwargs,
    )


def _state(*models: ModelAnalysisState) -> AnalysisState:
    state = AnalysisState(data=pd.DataFrame({"score": [0.1, 0.2]}))
    for model in models:
        state.add_model(model)
    return state


# --- model names -----------------------------------------------------------


def test_tag_zero_is_a_tag():
    assert _model_state(tag=0).model_name == "_dummy_model_0"
    assert _model_state(tag=None).model_name == "_dummy_model"
    assert _model_state(tag="").model_name == "_dummy_model"


def test_add_model_with_existing_name_replaces_it():
    first, second = _model_state(draws=10), _model_state(draws=15)
    state = _state(first, _model_state(tag="v1"), second)

    assert [m.model_name for m in state.models] == ["_dummy_model", "_dummy_model_v1"]
    assert state.get_model("_dummy_model") is second


def test_add_model_twice_keeps_one_entry():
    model = _model_state()
    state = _state(model, model)
    assert state.models == [model]


def test_memory_and_disk_agree_after_same_name_added(tmp_path):
    state = _state(_model_state(draws=10), _model_state(draws=15))
    state.save(tmp_path)
    loaded = AnalysisState.load(tmp_path)

    assert [m.inference_data.posterior.sizes["draw"] for m in state.models] == [15]
    assert [m.inference_data.posterior.sizes["draw"] for m in loaded.models] == [15]


# --- manifest: what a reused output directory holds ------------------------


def test_load_ignores_models_and_tables_left_by_an_earlier_run(tmp_path):
    earlier = _state(_model_state(tag="old"), _model_state(tag="kept"))
    earlier.add_table(pd.DataFrame({"a": [1]}), "old_table")
    earlier.save(tmp_path)

    later = _state(_model_state(tag="kept"), _model_state(tag="new"))
    later.add_table(pd.DataFrame({"a": [2]}), "new_table")
    later.save(tmp_path)

    loaded = AnalysisState.load(tmp_path)
    assert [m.model_name for m in loaded.models] == [
        "_dummy_model_kept",
        "_dummy_model_new",
    ]
    assert sorted(loaded.communicate) == ["new_table"]
    # nothing was deleted
    assert (tmp_path / "models" / "_dummy_model_old").is_dir()
    assert (tmp_path / "communicate" / "old_table.csv").exists()


def test_load_keeps_the_order_models_were_added_in(tmp_path):
    tags = ["z", "a", "m"]
    _state(*[_model_state(tag=tag) for tag in tags]).save(tmp_path)
    loaded = AnalysisState.load(tmp_path)
    assert [m.model_config.tag for m in loaded.models] == tags


def test_load_without_a_manifest_loads_everything(tmp_path):
    """A state saved before there was a manifest."""
    state = _state(_model_state(tag="a"), _model_state(tag="b"))
    state.add_table(pd.DataFrame({"a": [1]}), "tbl")
    state.save(tmp_path)
    (tmp_path / MANIFEST_NAME).unlink()

    loaded = AnalysisState.load(tmp_path)
    assert sorted(m.model_name for m in loaded.models) == [
        "_dummy_model_a",
        "_dummy_model_b",
    ]
    assert list(loaded.communicate) == ["tbl"]


def test_unreadable_manifest_loads_everything(tmp_path):
    _state(_model_state(tag="a")).save(tmp_path)
    (tmp_path / MANIFEST_NAME).write_text("{not json")
    assert len(AnalysisState.load(tmp_path).models) == 1


def test_manifest_lists_models_and_tables(tmp_path):
    state = _state(_model_state(tag="a"))
    state.add_table(pd.DataFrame({"a": [1]}), "tbl")
    state.save(tmp_path)
    manifest = json.loads((tmp_path / MANIFEST_NAME).read_text())
    assert manifest["models"] == ["_dummy_model_a"]
    assert manifest["tables"] == ["tbl"]


def test_incremental_save_of_loaded_state_keeps_its_models(tmp_path):
    _state(_model_state(tag="a"), _model_state(tag="b")).save(tmp_path)
    loaded = AnalysisState.load(tmp_path)
    loaded.save(tmp_path, incremental=True)
    assert len(AnalysisState.load(tmp_path).models) == 2


# --- communicate tables ----------------------------------------------------


def test_table_round_trips_with_its_index(tmp_path):
    table = pd.DataFrame({"a": [1, 2]}, index=["r1", "r2"])
    state = _state()
    state.add_table(table, "tbl")
    state.save(tmp_path)

    once = AnalysisState.load(tmp_path)
    assert list(once.communicate["tbl"].columns) == ["a"]
    assert list(once.communicate["tbl"].index) == ["r1", "r2"]

    once.save(tmp_path, incremental=True)
    twice = AnalysisState.load(tmp_path)
    assert list(twice.communicate["tbl"].columns) == ["a"]


def test_table_produced_again_on_loaded_state_replaces_it(tmp_path):
    state = _state()
    state.add_table(pd.DataFrame({"a": [1]}), "tbl")
    state.add_table(pd.DataFrame({"a": [2]}), "tbl")  # same run: tbl_1
    state.save(tmp_path)
    assert sorted(state.communicate) == ["tbl", "tbl_1"]

    loaded = AnalysisState.load(tmp_path)
    loaded.add_table(pd.DataFrame({"a": [10]}), "tbl")
    loaded.add_table(pd.DataFrame({"a": [20]}), "tbl")
    loaded.save(tmp_path, incremental=True)

    assert sorted(loaded.communicate) == ["tbl", "tbl_1"]
    assert sorted(p.name for p in (tmp_path / "communicate").iterdir()) == [
        "tbl.csv",
        "tbl_1.csv",
    ]
    again = AnalysisState.load(tmp_path)
    assert again.communicate["tbl"]["a"].tolist() == [10]
    assert again.communicate["tbl_1"]["a"].tolist() == [20]


def test_same_name_twice_in_one_run_still_gets_a_counter():
    state = _state()
    state.add_table(pd.DataFrame({"a": [1]}), "tbl")
    state.add_table(pd.DataFrame({"a": [2]}), "tbl")
    state.add_table(pd.DataFrame({"a": [3]}), "tbl")
    assert list(state.communicate) == ["tbl", "tbl_1", "tbl_2"]


# --- json encoding ---------------------------------------------------------


def test_array_and_numpy_scalar_diagnostics_round_trip(tmp_path):
    model = _model_state()
    model.add_diagnostic("r_hat", np.array([1.0, 1.01]))
    model.add_diagnostic("np32", np.float32(1.5))
    model.add_diagnostic("count", np.int64(3))
    model.add_diagnostic("note", "text")
    model.save(tmp_path)

    loaded = ModelAnalysisState.load(tmp_path).diagnostics
    assert loaded["r_hat"] == [1.0, 1.01]
    assert loaded["np32"] == 1.5 and isinstance(loaded["np32"], float)
    assert loaded["count"] == 3 and isinstance(loaded["count"], int)
    assert loaded["note"] == "text"


def test_numpy_coords_round_trip(tmp_path):
    model = _model_state(coords={"item": list(np.arange(3))}, dims={"theta": ["item"]})
    model.save(tmp_path)
    assert ModelAnalysisState.load(tmp_path).coords == {"item": [0, 1, 2]}


# --- get_summary -----------------------------------------------------------


def test_get_summary_var_names_match_whole_variable_names():
    rng = np.random.default_rng(0)
    idata = az.InferenceData(
        posterior=xr.Dataset(
            {
                "accuracy": (["chain", "draw", "g"], rng.normal(size=(2, 30, 2))),
                "accuracy_difference": (["chain", "draw"], rng.normal(size=(2, 30))),
                "mu": (["chain", "draw"], rng.normal(size=(2, 30))),
            }
        )
    )
    model = ModelAnalysisState(
        model=_dummy_model, model_config=ModelConfig(), inference_data=idata
    )
    assert list(model.get_summary(var_names=["accuracy"]).index) == [
        "accuracy[0]",
        "accuracy[1]",
    ]
    assert list(model.get_summary(var_names=["mu"]).index) == ["mu"]
    assert list(model.get_summary(var_names=["accuracy_difference"]).index) == [
        "accuracy_difference"
    ]


# --- prior features --------------------------------------------------------


def test_prior_features_only_drop_the_observable():
    features = {"obs": np.ones(2), "observer_index": np.zeros(2), "n_total": 2}
    model = _model_state(features=features, test_features=dict(features))
    state = AnalysisState(
        data=pd.DataFrame(), features=features, test_features=dict(features)
    )
    for prior in (
        model.prior_features,
        model.prior_test_features,
        state.prior_features,
        state.prior_test_features,
    ):
        assert prior["obs"] is None
        assert set(prior) == {"obs", "observer_index", "n_total"}
        assert prior["observer_index"] is features["observer_index"]


# --- get_best_model --------------------------------------------------------


def _elpd_result(elpd: float, scale: str) -> pd.Series:
    """Shaped like the az.waic result: the elpd as reported on ``scale``."""
    factor = {"log": 1.0, "negative_log": -1.0, "deviance": -2.0}[scale]
    return pd.Series({"elpd_waic": elpd * factor, "se": 1.0, "scale": scale})


@pytest.mark.parametrize("scale", ["log", "negative_log", "deviance"])
@pytest.mark.parametrize("stored", ["as_reported", "log"])
def test_best_model_has_highest_elpd_whatever_scale_was_stored(scale, stored):
    """elpd -10 beats -50, whether `elpd_waic` holds the value on the checker's
    scale (older checkers) or on the log scale (newer ones)."""
    models = []
    for tag, elpd in (("good", -10.0), ("bad", -50.0)):
        result = _elpd_result(elpd, scale)
        value = result["elpd_waic"] if stored == "as_reported" else elpd
        models.append(
            _model_state(tag=tag, diagnostics={"waic": result, "elpd_waic": value})
        )
    assert _state(*models).get_best_model().model_config.tag == "good"


def test_best_model_after_reload_of_deviance_scale_state(tmp_path):
    models = [
        _model_state(
            tag=tag,
            diagnostics={
                "waic": _elpd_result(elpd, "deviance"),
                "elpd_waic": elpd * -2.0,
            },
        )
        for tag, elpd in (("good", -10.0), ("bad", -50.0))
    ]
    _state(*models).save(tmp_path)
    assert AnalysisState.load(tmp_path).get_best_model().model_config.tag == "good"


def test_best_model_without_stored_result_uses_the_value_and_minimum():
    state = _state(
        _model_state(tag="a", diagnostics={"elpd_waic": -10.0, "rmse": 3.0}),
        _model_state(tag="b", diagnostics={"elpd_waic": -50.0, "rmse": 1.0}),
    )
    assert state.get_best_model().model_config.tag == "a"
    assert state.get_best_model("rmse", minimum=True).model_config.tag == "b"
    assert state.get_best_model("rmse").model_config.tag == "a"
