"""Regression tests for issues #90, #91, #92, #93, #94 and #96."""

from __future__ import annotations

from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")

import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import pytest
import xarray as xr

from hibayes.analysis_state import AnalysisState, ModelAnalysisState
from hibayes.check.checkers import posterior_predictive_plot, r_hat
from hibayes.communicate.tables.tables import summary_table
from hibayes.load.utils import check_mixed_types
from hibayes.model import ModelConfig


def _idata(names, rng, chains=2, draws=100):
    return az.InferenceData(
        posterior=xr.Dataset(
            {n: (["chain", "draw"], rng.normal(size=(chains, draws))) for n in names}
        )
    )


# --------------------------------------------------------------------------- #90
def _model_a(features):
    pass


def _model_b(features):
    pass


class TestSummaryTablePerModelDefault:
    def test_each_model_gets_its_own_variables(self):
        rng = np.random.default_rng(0)
        state = AnalysisState(data=pd.DataFrame({"x": [1]}))
        state.add_model(
            ModelAnalysisState(
                model=_model_a,
                model_config=ModelConfig(),
                inference_data=_idata(["overall_mean", "sigma_group"], rng),
                is_fitted=True,
            )
        )
        state.add_model(
            ModelAnalysisState(
                model=_model_b,
                model_config=ModelConfig(),
                inference_data=_idata(["intercept", "first_cutpoint"], rng),
                is_fitted=True,
            )
        )

        comm = summary_table(best_model=False)
        state, _ = comm(state)
        assert sorted(state.communicate["model__model_a_summary"].index) == [
            "overall_mean",
            "sigma_group",
        ]
        assert sorted(state.communicate["model__model_b_summary"].index) == [
            "first_cutpoint",
            "intercept",
        ]

        # Calling the same communicator instance again must not reuse a default.
        state, _ = comm(state)
        assert len(state.communicate["model__model_b_summary"]) == 2


# --------------------------------------------------------------------------- #91
def _effects_state(effects: np.ndarray) -> ModelAnalysisState:
    return ModelAnalysisState(
        model=_model_a,
        model_config=ModelConfig(),
        inference_data=az.InferenceData(
            posterior=xr.Dataset({"effects": (["chain", "draw", "level"], effects)})
        ),
        is_fitted=True,
    )


class TestRHatConstantParameter:
    def test_constant_reference_level_is_ignored(self):
        rng = np.random.default_rng(0)
        effects = rng.normal(size=(4, 500, 3))
        effects[..., 0] = 0.0  # dummy-coded reference level
        _, result = r_hat(threshold=1.05)(_effects_state(effects))
        assert result == "pass"

    def test_unconverged_parameter_still_fails(self):
        rng = np.random.default_rng(0)
        effects = rng.normal(size=(4, 500, 3))
        effects[..., 0] = 0.0
        effects[:, :, 1] += np.arange(4)[:, None] * 5  # chains disagree
        _, result = r_hat(threshold=1.05)(_effects_state(effects))
        assert result == "fail"

    def test_nan_on_varying_parameter_still_fails(self):
        rng = np.random.default_rng(0)
        # A single short chain: ArviZ can report NaN R-hat for a varying param.
        state = _effects_state(rng.normal(size=(1, 3, 2)))
        r_hats = state.get_summary().r_hat
        if not r_hats.isna().any():
            pytest.skip("ArviZ did not produce a NaN R-hat for this input")
        _, result = r_hat(threshold=1.05)(state)
        assert result == "fail"

    def test_tiny_but_nonzero_spread_is_not_treated_as_constant(self):
        rng = np.random.default_rng(0)
        effects = rng.normal(size=(1, 3, 2))
        effects[..., 0] = 1e-9 * rng.normal(size=(1, 3))
        state = _effects_state(effects)
        r_hats = state.get_summary().r_hat
        if not r_hats.isna().any():
            pytest.skip("ArviZ did not produce a NaN R-hat for this input")
        _, result = r_hat(threshold=1.05)(state)
        assert result == "fail"


# --------------------------------------------------------------------------- #92
class TestCheckMixedTypesMessage:
    def test_message_names_column_and_types(self):
        df = pd.DataFrame({"difficulty": [1, "hard"], "score": [1.0, 0.0]})
        with pytest.raises(TypeError) as excinfo:
            check_mixed_types(df)
        msg = str(excinfo.value)
        assert "- difficulty: [int, str]\n" in msg
        assert "score" not in msg
        assert msg.endswith(
            "If you have added custom extractors, please check that the types are consistent.\n"
        )

    def test_consistent_types_pass(self):
        check_mixed_types(pd.DataFrame({"a": [1, 2], "b": ["x", None]}))


# --------------------------------------------------------------------------- #93
def _normal_model(features):
    mu = numpyro.sample("mu", dist.Normal(0, 1))
    obs = features.get("obs")
    n = 6 if obs is None else len(obs)
    numpyro.sample("obs", dist.Normal(mu, 1).expand([n]), obs=obs)


class TestPosteriorPredictiveHistReuse:
    def _state(self):
        rng = np.random.default_rng(0)
        obs = rng.normal(size=6)
        return ModelAnalysisState(
            model=_normal_model,
            model_config=ModelConfig(),
            inference_data=az.from_dict(
                posterior={"mu": rng.normal(size=(1, 20))},
                observed_data={"obs": obs},
            ),
            features={"obs": obs},
            is_fitted=True,
        )

    def test_hist_after_kde_reuses_stored_samples(self):
        state = self._state()
        state, r1 = posterior_predictive_plot(
            kind="kde", num_samples=20, interactive=False
        )(state)
        assert "posterior_predictive" in state.inference_data.groups()
        state, r2 = posterior_predictive_plot(
            kind="hist", num_samples=20, interactive=False
        )(state)
        assert (r1, r2) == ("NA", "NA")

    def test_hist_on_fresh_fit(self):
        state, result = posterior_predictive_plot(
            kind="hist", num_samples=20, interactive=False
        )(self._state())
        assert result == "NA"


# --------------------------------------------------------------------------- #94
def _make_state(values) -> AnalysisState:
    features = {"obs": np.array(values)}
    state = AnalysisState(data=pd.DataFrame({"x": values}), features=features)
    state.add_model(
        ModelAnalysisState(
            model=_model_a, model_config=ModelConfig(), features=features
        )
    )
    return state


class TestIncrementalSaveDoesNotTrustOtherRuns:
    def test_second_run_into_same_out_overwrites(self, tmp_path: Path):
        out = tmp_path / "out"
        _make_state([1, 2]).save(out)
        _make_state([3, 4]).save(out, incremental=True)

        loaded = AnalysisState.load(out)
        assert loaded.data["x"].tolist() == [3, 4]
        assert loaded.features["obs"].tolist() == [3, 4]
        assert loaded.models[0].features["obs"].tolist() == [3, 4]

    def test_repeated_saves_of_same_state_skip_unchanged_files(self, tmp_path: Path):
        out = tmp_path / "out"
        state = _make_state([1, 2])
        state.save(out)
        features_pkl = out / "models" / "_model_a" / "features.pkl"
        data_parquet = out / "data.parquet"
        mtimes = (features_pkl.stat().st_mtime_ns, data_parquet.stat().st_mtime_ns)

        state.save(out, incremental=True)
        assert (
            features_pkl.stat().st_mtime_ns,
            data_parquet.stat().st_mtime_ns,
        ) == mtimes

    def test_loaded_state_saved_back_in_place_is_incremental(self, tmp_path: Path):
        out = tmp_path / "out"
        _make_state([1, 2]).save(out)
        data_parquet = out / "data.parquet"
        mtime = data_parquet.stat().st_mtime_ns

        AnalysisState.load(out).save(out, incremental=True)
        assert data_parquet.stat().st_mtime_ns == mtime

    def test_saving_to_new_dir_writes_everything(self, tmp_path: Path):
        state = _make_state([1, 2])
        state.save(tmp_path / "a")
        state.save(tmp_path / "b", incremental=True)
        assert (tmp_path / "b" / "data.parquet").exists()
        assert (tmp_path / "b" / "models" / "_model_a" / "features.pkl").exists()
        assert (tmp_path / "b" / "models" / "_model_a" / "model.pkl").exists()


# --------------------------------------------------------------------------- #96
class TestModelTagPathTraversal:
    @pytest.mark.parametrize("tag", ["../../../../sibling", "a/b", "a\\b"])
    def test_tag_with_separator_rejected(self, tag):
        with pytest.raises(ValueError, match="must not contain"):
            ModelConfig(tag=tag)

    def test_tag_rejected_from_dict(self):
        with pytest.raises(ValueError, match="must not contain"):
            ModelConfig.from_dict({"tag": "../escape"})

    def test_plain_tags_still_work(self, tmp_path: Path):
        state = AnalysisState(data=pd.DataFrame({"score": [0.5]}))
        state.add_model(
            ModelAnalysisState(model=_model_a, model_config=ModelConfig(tag="v1.."))
        )
        state.save(tmp_path / "results")
        written = [p for p in tmp_path.rglob("*") if p.is_file()]
        assert written
        assert all((tmp_path / "results") in p.parents for p in written), written
