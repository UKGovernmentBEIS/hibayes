"""Regression tests for checker defects found in review.

- waic / loo: the ``elpd_*`` diagnostics used for model selection are always
  on the log scale, whatever ``scale`` the result is reported on.
- r_hat: values are compared unrounded; ESS failures name the threshold.
- prior_predictive_plot: ``kind="hist"`` works, and a histogram fallback for
  one variable does not change the kind used for the next.
- posterior_predictive_plot(kind="hist"): densities on shared bins, and
  ``plot_proportion`` is honoured.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import arviz as az
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from hibayes.analysis_state import ModelAnalysisState
from hibayes.check.checkers import (
    ess_bulk,
    loo,
    posterior_predictive_plot,
    prior_predictive_plot,
    r_hat,
    waic,
)
from hibayes.model import ModelConfig
from hibayes.ui import ModellingDisplay


def _dummy_model(features):
    pass


class FakeDisplay(ModellingDisplay):
    """Real display (passes the Display protocol check) with prompting stubbed."""

    def __init__(self):
        super().__init__()
        self.logger = MagicMock()
        self.plots: list = []

    def can_prompt(self) -> bool:
        return True

    def prompt_user(self, question="Would you like to proceed?", options=None):
        return True

    def add_plot(self, *args, **kwargs):
        self.plots.append((args, kwargs))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# waic / loo scale
# ---------------------------------------------------------------------------


def _log_lik_state(tag: str, loc: float, seed: int = 0) -> ModelAnalysisState:
    rng = np.random.default_rng(seed)
    idata = az.InferenceData(
        posterior=xr.Dataset({"theta": (["chain", "draw"], rng.normal(size=(2, 200)))}),
        log_likelihood=xr.Dataset(
            {
                "obs": (
                    ["chain", "draw", "obs_dim_0"],
                    rng.normal(loc, 0.1, size=(2, 200, 30)),
                )
            }
        ),
    )
    return ModelAnalysisState(
        model=_dummy_model,
        model_config=ModelConfig(tag=tag),
        inference_data=idata,
        is_fitted=True,
    )


class TestElpdAlwaysOnLogScale:
    @pytest.mark.parametrize("scale", ["log", "negative_log", "deviance"])
    def test_waic_elpd_is_log_scale_whatever_the_reporting_scale(self, scale):
        reference = _log_lik_state("m", -1.0)
        waic(scale="log")(reference)
        state = _log_lik_state("m", -1.0)
        waic(scale=scale)(state)

        assert state.diagnostic("elpd_waic") == pytest.approx(
            reference.diagnostic("elpd_waic")
        )
        assert state.diagnostic("se_elpd_waic") == pytest.approx(
            reference.diagnostic("se_elpd_waic")
        )
        # the full result keeps the scale that was asked for
        assert state.diagnostic("waic")["scale"] == scale

    @pytest.mark.parametrize("scale", ["log", "negative_log", "deviance"])
    def test_loo_elpd_is_log_scale_whatever_the_reporting_scale(self, scale):
        reference = _log_lik_state("m", -1.0)
        loo(scale="log")(reference)
        state = _log_lik_state("m", -1.0)
        loo(scale=scale)(state)

        assert state.diagnostic("elpd_loo") == pytest.approx(
            reference.diagnostic("elpd_loo")
        )
        assert state.diagnostic("se_elpd_loo") == pytest.approx(
            reference.diagnostic("se_elpd_loo")
        )
        assert state.diagnostic("loo")["scale"] == scale

    @pytest.mark.parametrize("scale", ["log", "negative_log", "deviance"])
    def test_better_model_has_higher_elpd_waic_on_every_scale(self, scale):
        """Model selection takes the highest elpd_waic: it must be the better fit."""
        good, bad = _log_lik_state("good", -0.5), _log_lik_state("bad", -2.0)
        for model in (good, bad):
            waic(scale=scale)(model)
        assert good.diagnostic("elpd_waic") > bad.diagnostic("elpd_waic")

    def test_waic_elpd_is_negative_for_log_densities_below_zero(self):
        state = _log_lik_state("m", -1.0)
        waic(scale="deviance")(state)
        assert state.diagnostic("elpd_waic") < 0


# ---------------------------------------------------------------------------
# r_hat / ESS thresholds
# ---------------------------------------------------------------------------


def _posterior_state(chains: int, draws: int = 500) -> ModelAnalysisState:
    rng = np.random.default_rng(0)
    idata = az.InferenceData(
        posterior=xr.Dataset(
            {"theta": (["chain", "draw"], rng.normal(size=(chains, draws)))}
        )
    )
    return ModelAnalysisState(
        model=_dummy_model,
        model_config=ModelConfig(),
        inference_data=idata,
        is_fitted=True,
    )


class TestConvergenceThresholds:
    def test_r_hat_just_under_threshold_passes(self):
        """R-hat is compared unrounded: 1.0096 used to round to 1.01 and fail."""
        rng = np.random.default_rng(0)
        draws = rng.normal(size=(4, 1000)) + 0.1 * np.array([-1, 1, -1, 1])[:, None]
        state = ModelAnalysisState(
            model=_dummy_model,
            model_config=ModelConfig(),
            inference_data=az.InferenceData(
                posterior=xr.Dataset({"theta": (["chain", "draw"], draws)})
            ),
            is_fitted=True,
        )
        value = float(az.rhat(state.inference_data)["theta"])
        assert 1.005 < value < 1.01  # the case rounding got wrong
        _, outcome = r_hat(threshold=1.01)(state)
        assert outcome == "pass"

    def test_ess_failure_message_names_the_threshold(self):
        display = FakeDisplay()
        _, outcome = ess_bulk(threshold=10_000)(_posterior_state(chains=2), display)
        assert outcome == "fail"
        assert "10000" in display.logger.info.call_args.args[0]


# ---------------------------------------------------------------------------
# prior_predictive_plot
# ---------------------------------------------------------------------------


def _prior_state(obs: np.ndarray, main_effect_params=None) -> ModelAnalysisState:
    rng = np.random.default_rng(1)
    prior_predictive = xr.Dataset(
        {
            "obs": (["chain", "draw", "obs_dim_0"], obs),
            "theta": (["chain", "draw"], rng.normal(size=obs.shape[:2])),
        }
    )
    return ModelAnalysisState(
        model=_dummy_model,
        model_config=ModelConfig(main_effect_params=main_effect_params),
        inference_data=az.InferenceData(prior_predictive=prior_predictive),
    )


class TestPriorPredictivePlotKinds:
    def test_hist_kind_draws_a_histogram(self):
        rng = np.random.default_rng(0)
        state = _prior_state(rng.normal(size=(1, 200, 10)), ["theta"])
        display = FakeDisplay()

        state, outcome = prior_predictive_plot(kind="hist")(state, display)

        assert outcome == "pass"
        for var in ("obs", "theta"):
            fig = state.diagnostics[f"{var}_prior_predictive"]
            assert len(fig.axes[0].patches) > 0  # histogram bars
        assert len(display.plots) == 2

    def test_hist_kind_without_display(self):
        rng = np.random.default_rng(0)
        state = _prior_state(rng.normal(size=(1, 200, 10)))
        state, outcome = prior_predictive_plot(kind="hist", interactive=False)(state)
        assert outcome == "pass"
        assert "obs_prior_predictive" in state.diagnostics

    def test_unknown_kind_rejected_when_built(self):
        with pytest.raises(ValueError, match="kind"):
            prior_predictive_plot(kind="violin")

    def test_histogram_fallback_does_not_leak_to_next_variable(self):
        """Binary obs make the KDE fail; the next variable must still get a KDE."""
        rng = np.random.default_rng(0)
        binary = rng.integers(0, 2, size=(1, 200, 10)).astype(float)
        state = _prior_state(binary, ["theta"])
        display = FakeDisplay()

        state, outcome = prior_predictive_plot()(state, display)

        assert outcome == "pass"
        warnings = [c.args[0] for c in display.logger.warning.call_args_list]
        assert any("KDE plot failed for 'obs'" in w for w in warnings)
        # obs fell back to bars, theta is a KDE (lines, no bars)
        assert len(state.diagnostics["obs_prior_predictive"].axes[0].patches) > 0
        theta_ax = state.diagnostics["theta_prior_predictive"].axes[0]
        assert len(theta_ax.patches) == 0
        assert len(theta_ax.get_lines()) > 0

    def test_missing_variable_without_display_is_skipped(self):
        rng = np.random.default_rng(0)
        state = _prior_state(rng.normal(size=(1, 100, 5)))
        state, outcome = prior_predictive_plot(
            variables=["not_there", "theta"], interactive=False
        )(state)
        assert outcome == "pass"
        assert "theta_prior_predictive" in state.diagnostics


# ---------------------------------------------------------------------------
# posterior_predictive_plot(kind="hist")
# ---------------------------------------------------------------------------


def _ppc_state(n_obs: int = 40, draws: int = 250) -> ModelAnalysisState:
    rng = np.random.default_rng(0)
    n_total = np.full(n_obs, 20)
    obs = rng.binomial(20, 0.6, size=n_obs)
    idata = az.from_dict(
        posterior={"theta": rng.normal(size=(2, draws))},
        posterior_predictive={"obs": rng.binomial(20, 0.6, size=(2, draws, n_obs))},
        observed_data={"obs": obs},
        coords={"obs_dim_0": np.arange(n_obs)},
        dims={"obs": ["obs_dim_0"]},
    )
    return ModelAnalysisState(
        model=_dummy_model,
        model_config=ModelConfig(),
        inference_data=idata,
        features={"obs": obs, "n_total": n_total},
        is_fitted=True,
    )


def _bar_groups(fig):
    """(heights, left edges) of the posterior-pred and observed histograms."""
    containers = fig.axes[0].containers
    assert len(containers) == 2
    return [
        (
            np.array([p.get_height() for p in c]),
            np.array([p.get_x() for p in c]),
        )
        for c in containers
    ]


class TestPosteriorPredictiveHist:
    def test_histograms_are_densities_on_shared_bins(self):
        state, outcome = posterior_predictive_plot(kind="hist")(_ppc_state())
        assert outcome == "NA"
        (sim_h, sim_x), (obs_h, obs_x) = _bar_groups(
            state.diagnostics["posterior_predictive_plot"]
        )
        np.testing.assert_allclose(sim_x, obs_x)
        widths = np.diff(sim_x)[0]
        # both integrate to one: the observed bars are on the same scale as
        # the simulated ones, not hundreds of times smaller
        assert sim_h.sum() * widths == pytest.approx(1.0)
        assert obs_h.sum() * widths == pytest.approx(1.0)

    def test_plot_kwargs_can_ask_for_counts(self):
        state, _ = posterior_predictive_plot(
            kind="hist", plot_kwargs={"density": False}
        )(_ppc_state(n_obs=40))
        (_, _), (obs_h, _) = _bar_groups(state.diagnostics["posterior_predictive_plot"])
        assert obs_h.sum() == 40

    def test_plot_proportion_plots_proportions(self):
        state, _ = posterior_predictive_plot(kind="hist", plot_proportion=True)(
            _ppc_state()
        )
        ax = state.diagnostics["posterior_predictive_plot"].axes[0]
        edges = [p.get_x() + p.get_width() for p in ax.patches]
        assert max(edges) <= 1.0 + 1e-9  # proportions, not counts out of 20
