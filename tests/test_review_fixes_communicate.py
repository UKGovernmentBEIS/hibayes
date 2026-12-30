"""Regression tests for communicator defects found in review.

- model_comparison_plot: keyword arguments are routed to az.compare or
  az.plot_compare by name, the builder's kwargs are not mutated, a missing
  display is tolerated and the result is a valid literal.
- forest_plot / trace_plot / pair_plot: a model with none of the requested
  variables is skipped; trace_plot skips unfitted models.
- transform=True: the inverse link is only applied to variables on the
  linear-predictor scale.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import arviz as az
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hibayes.analysis_state import AnalysisState, ModelAnalysisState
from hibayes.communicate.plots.plots import (
    _apply_link,
    _on_linear_predictor_scale,
    forest_plot,
    model_comparison_plot,
    pair_plot,
    trace_plot,
)
from hibayes.model import ModelConfig
from hibayes.model.utils import logit_to_prob


def _dummy_model(features):
    pass


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _state(models: list[ModelAnalysisState]) -> AnalysisState:
    state = AnalysisState(data=pd.DataFrame({"score": [0.1, 0.2]}))
    for model in models:
        state.add_model(model)
    return state


def _model(
    tag: str,
    variables: dict[str, np.ndarray],
    log_lik_loc: float | None = None,
    is_fitted: bool = True,
) -> ModelAnalysisState:
    rng = np.random.default_rng(0)
    groups = {
        "posterior": xr.Dataset(
            {
                name: (["chain", "draw"] + [f"{name}_dim"] * (values.ndim - 2), values)
                for name, values in variables.items()
            }
        )
    }
    if log_lik_loc is not None:
        groups["log_likelihood"] = xr.Dataset(
            {
                "obs": (
                    ["chain", "draw", "obs_dim_0"],
                    rng.normal(log_lik_loc, 0.1, size=(2, 100, 30)),
                )
            }
        )
    return ModelAnalysisState(
        model=_dummy_model,
        model_config=ModelConfig(tag=tag),
        inference_data=az.InferenceData(**groups),
        is_fitted=is_fitted,
    )


def _draws(seed: int = 0, loc: float = 0.0) -> np.ndarray:
    return np.random.default_rng(seed).normal(loc, 1.0, size=(2, 100))


# ---------------------------------------------------------------------------
# model_comparison_plot
# ---------------------------------------------------------------------------


def _two_fits() -> AnalysisState:
    return _state(
        [
            _model("good", {"theta": _draws()}, log_lik_loc=-0.5),
            _model("bad", {"theta": _draws()}, log_lik_loc=-2.0),
        ]
    )


class TestModelComparisonPlot:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"ic": "waic"},
            {"ic": "waic", "scale": "deviance"},
            {"method": "BB-pseudo-BMA"},
            {"figsize": (5, 3)},
            {"ic": "loo", "figsize": (5, 3), "plot_ic_diff": False},
        ],
    )
    def test_kwargs_reach_the_function_that_accepts_them(self, kwargs):
        state, outcome = model_comparison_plot(**kwargs)(_two_fits(), None)
        assert outcome == "pass"
        assert "model_comparison" in state.communicate

    def test_figsize_reaches_the_plot(self):
        state, _ = model_comparison_plot(figsize=(5, 3))(_two_fits(), None)
        fig = state.communicate_item("model_comparison")
        assert tuple(fig.get_size_inches()) == (5, 3)

    def test_unknown_kwarg_rejected_when_built(self):
        with pytest.raises(TypeError, match="not_an_argument"):
            model_comparison_plot(not_an_argument=1)

    def test_ic_is_used_on_every_call(self, monkeypatch):
        """The builder's kwargs used to lose ``ic`` after the first call."""
        seen = []
        real_compare = az.compare

        def spy(compare_dict, *args, **kwargs):
            seen.append(kwargs.get("ic"))
            return real_compare(compare_dict, *args, **kwargs)

        monkeypatch.setattr(az, "compare", spy)
        communicator = model_comparison_plot(ic="waic")
        communicator(_two_fits(), None)
        communicator(_two_fits(), None)
        assert seen == ["waic", "waic"]

    @pytest.mark.parametrize("n_models", [0, 1])
    def test_too_few_models_without_display(self, n_models):
        models = [_model("only", {"theta": _draws()}, log_lik_loc=-1.0)][:n_models]
        state, outcome = model_comparison_plot()(_state(models), None)
        assert outcome == "error"  # a valid CommunicateResult, and no crash
        assert not state.communicate

    def test_too_few_models_warns_through_display(self):
        display = MagicMock()
        model_comparison_plot()(_state([]), display)
        display.logger.warning.assert_called_once()


# ---------------------------------------------------------------------------
# variables missing from a model / unfitted models
# ---------------------------------------------------------------------------


class TestModelsWithoutRequestedVars:
    @pytest.mark.parametrize("communicator", [forest_plot, trace_plot, pair_plot])
    def test_model_with_none_of_the_vars_is_skipped(self, communicator):
        variables = {"alpha": _draws(1), "beta": _draws(2)}
        state = _state([_model("has", variables), _model("lacks", {"theta": _draws()})])
        display = MagicMock()

        state, outcome = communicator(vars=["alpha", "beta"], best_model=False)(
            state, display
        )

        assert outcome == "pass"
        names = list(state.communicate)
        assert len(names) == 1
        assert "dummy_model_has" in names[0]
        warnings = [c.args[0] for c in display.logger.warning.call_args_list]
        assert any("skipping model _dummy_model_lacks" in w for w in warnings)

    @pytest.mark.parametrize("communicator", [forest_plot, trace_plot, pair_plot])
    def test_unfitted_model_is_skipped(self, communicator):
        unfitted = ModelAnalysisState(
            model=_dummy_model, model_config=ModelConfig(tag="unfitted")
        )
        variables = {"alpha": _draws(1), "beta": _draws(2)}
        state = _state([_model("fitted", variables), unfitted])

        state, outcome = communicator(best_model=False)(state, None)

        assert outcome == "pass"
        assert len(state.communicate) == 1


# ---------------------------------------------------------------------------
# transform=True
# ---------------------------------------------------------------------------


class TestTransformOnlyLinearPredictorScale:
    @pytest.mark.parametrize(
        "name",
        [
            "overall_mean",
            "mu_overall",
            "group_effects",
            "intercept",
            "baseline",
            "difference",
            "model_effects",
            "size_coef",
            "concentration_coef",
            "concentration_effects",
        ],
    )
    def test_linear_predictor_names(self, name):
        assert _on_linear_predictor_scale(name)

    @pytest.mark.parametrize(
        "name",
        [
            "sigma_group",
            "sigma_overall",
            "item_sigma",
            "z_group",
            "z_overall",
            "item_z",
            "cutpoints",
            "first_cutpoint",
            "cutpoint_diffs",
            "concentration",
            "accuracy",
            "accuracy_difference",
            "mean_accuracy_difference",
        ],
    )
    def test_names_never_transformed(self, name):
        assert not _on_linear_predictor_scale(name)

    def test_apply_link_transforms_only_eligible_variables(self):
        variables = {
            "overall_mean": _draws(1),
            "sigma_group": np.abs(_draws(2)),
            "accuracy": np.random.default_rng(3).uniform(size=(2, 100)),
        }
        model = _model("m", variables)
        original = model.inference_data.posterior.copy(deep=True)

        data, skipped = _apply_link(model.inference_data, logit_to_prob, None)

        assert sorted(skipped) == ["accuracy", "sigma_group"]
        np.testing.assert_allclose(
            data.posterior["overall_mean"].values,
            logit_to_prob(variables["overall_mean"]),
        )
        for name in ("sigma_group", "accuracy"):
            np.testing.assert_array_equal(data.posterior[name].values, variables[name])
        # the stored inference data is untouched
        xr.testing.assert_identical(model.inference_data.posterior, original)

    def test_forest_plot_leaves_probabilities_alone(self):
        """accuracy draws spanning (0.05, 0.95) used to be squashed to (0.51, 0.72)."""
        accuracy = np.random.default_rng(0).uniform(0.05, 0.95, size=(2, 500))
        state = _state([_model("m", {"accuracy": accuracy})])
        display = MagicMock()

        state, _ = forest_plot(vars=["accuracy"], transform=True)(state, display)

        fig = next(iter(state.communicate.values()))
        low, high = fig.axes[0].get_xlim()
        assert low < 0.3 and high > 0.75
        warnings = [c.args[0] for c in display.logger.warning.call_args_list]
        assert any(
            "transform=True was not applied to ['accuracy']" in w for w in warnings
        )

    def test_forest_plot_leaves_concentration_alone(self):
        """group_beta_binomial's Gamma concentration must not be passed through sigmoid."""
        concentration = np.random.default_rng(0).gamma(2.0, 5.0, size=(2, 500)) + 2.0
        state = _state([_model("m", {"concentration": concentration})])
        display = MagicMock()

        state, _ = forest_plot(vars=["concentration"], transform=True)(state, display)

        fig = next(iter(state.communicate.values()))
        _, high = fig.axes[0].get_xlim()
        assert high > 2.0
        warnings = [c.args[0] for c in display.logger.warning.call_args_list]
        assert any(
            "transform=True was not applied to ['concentration']" in w for w in warnings
        )

    def test_forest_plot_still_transforms_linear_predictors(self):
        state = _state([_model("m", {"overall_mean": _draws(loc=5.0)})])
        state, _ = forest_plot(vars=["overall_mean"], transform=True)(state, None)
        fig = next(iter(state.communicate.values()))
        low, high = fig.axes[0].get_xlim()
        assert 0.0 < low and high <= 1.05  # probabilities near sigmoid(5)

    def test_trace_plot_with_transform_runs_on_mixed_variables(self):
        variables = {"overall_mean": _draws(1), "sigma_group": np.abs(_draws(2))}
        state = _state([_model("m", variables)])
        state, outcome = trace_plot(transform=True)(state, None)
        assert outcome == "pass"
        assert len(state.communicate) == 1


# ---------------------------------------------------------------------------
# summary_table variable selection
# ---------------------------------------------------------------------------


def test_summary_table_var_does_not_match_longer_names():
    """vars=["accuracy"] used to pull in accuracy_difference as well."""
    from hibayes.communicate.tables.tables import summary_table

    rng = np.random.default_rng(0)
    variables = {
        "accuracy": rng.uniform(size=(2, 100, 2)),
        "accuracy_difference": rng.normal(size=(2, 100)),
    }
    state = _state([_model("m", variables)])

    state, outcome = summary_table(vars=["accuracy"])(state, None)

    assert outcome == "pass"
    table = next(iter(state.communicate.values()))
    assert list(table.index) == ["accuracy[0]", "accuracy[1]"]
