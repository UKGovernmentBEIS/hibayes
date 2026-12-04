"""Tests for interactive checker behaviour in unattended runs.

``prior_predictive_plot`` and ``posterior_predictive_plot`` default to
``interactive=True`` and prompt for user approval. When no interactive session
is available (``display.can_prompt()`` is False, e.g. no TTY), they must not
block: they warn, skip the prompt, and return "NA".
"""

from __future__ import annotations

from unittest.mock import MagicMock

import arviz as az
import matplotlib

matplotlib.use("Agg")

import numpy as np
import xarray as xr

from hibayes.analysis_state import ModelAnalysisState
from hibayes.check.checkers import posterior_predictive_plot, prior_predictive_plot
from hibayes.model import ModelConfig
from hibayes.ui import ModellingDisplay


def _dummy_model(features):
    pass


class FakeDisplay(ModellingDisplay):
    """Real display satisfying the Display protocol, with prompting stubbed.

    MagicMock(spec=ModellingDisplay) does not pass the runtime protocol
    isinstance check enforced by the @checker wrapper, so we subclass instead.
    """

    def __init__(self, can_prompt: bool = True, prompt_response: bool = True):
        super().__init__()
        self._can_prompt_value = can_prompt
        self._prompt_response = prompt_response
        self.prompt_calls: list[str] = []
        self.logger = MagicMock()

    def can_prompt(self) -> bool:
        return self._can_prompt_value

    def prompt_user(self, question="Would you like to proceed?", options=None):
        self.prompt_calls.append(question)
        return self._prompt_response

    def add_plot(self, *args, **kwargs):
        pass


def _make_display(can_prompt: bool) -> FakeDisplay:
    return FakeDisplay(can_prompt=can_prompt)


def _prior_state() -> ModelAnalysisState:
    """State with a prior_predictive group so the checker skips sampling."""
    rng = np.random.default_rng(0)
    prior_predictive = xr.Dataset(
        {"obs": (["chain", "draw", "obs_dim_0"], rng.normal(size=(1, 100, 20)))}
    )
    return ModelAnalysisState(
        model=_dummy_model,
        model_config=ModelConfig(),
        inference_data=az.InferenceData(prior_predictive=prior_predictive),
    )


def _posterior_state() -> ModelAnalysisState:
    """State with posterior + posterior_predictive so the checker skips sampling."""
    rng = np.random.default_rng(0)
    n_obs = 20
    idata = az.from_dict(
        posterior={"theta": rng.normal(size=(2, 100))},
        posterior_predictive={"obs": rng.normal(size=(2, 100, n_obs))},
        observed_data={"obs": rng.normal(size=n_obs)},
        coords={"obs_dim_0": np.arange(n_obs)},
        dims={"obs": ["obs_dim_0"]},
    )
    return ModelAnalysisState(
        model=_dummy_model,
        model_config=ModelConfig(),
        inference_data=idata,
        is_fitted=True,
    )


class TestPriorPredictivePlotInteractive:
    def test_no_interactive_session_returns_na_and_warns(self):
        display = _make_display(can_prompt=False)
        state = _prior_state()

        state, result = prior_predictive_plot()(state, display)

        assert result == "NA"
        assert display.prompt_calls == []
        display.logger.warning.assert_called()
        warning = display.logger.warning.call_args_list[0][0][0]
        assert "interactive" in warning.lower()

    def test_interactive_session_prompts_user(self):
        display = _make_display(can_prompt=True)
        state = _prior_state()

        state, result = prior_predictive_plot()(state, display)

        assert result == "pass"
        assert len(display.prompt_calls) > 0

    def test_interactive_false_unchanged(self):
        """interactive=False keeps its existing behaviour (no prompt, no
        interactivity warning)."""
        display = _make_display(can_prompt=False)
        state = _prior_state()

        state, result = prior_predictive_plot(interactive=False)(state, display)

        assert result == "pass"
        assert display.prompt_calls == []
        display.logger.warning.assert_not_called()

    def test_plots_still_saved_when_prompt_unavailable(self):
        """The diagnostic figures are still generated for offline review."""
        display = _make_display(can_prompt=False)
        state = _prior_state()

        state, result = prior_predictive_plot()(state, display)

        assert result == "NA"
        assert "obs_prior_predictive" in state.diagnostics


class TestPosteriorPredictivePlotInteractive:
    def test_no_interactive_session_returns_na_and_warns(self):
        display = _make_display(can_prompt=False)
        state = _posterior_state()

        state, result = posterior_predictive_plot()(state, display)

        assert result == "NA"
        assert display.prompt_calls == []
        display.logger.warning.assert_called()
        warning = display.logger.warning.call_args_list[0][0][0]
        assert "interactive" in warning.lower()

    def test_interactive_session_prompts_user(self):
        display = _make_display(can_prompt=True)
        state = _posterior_state()

        state, result = posterior_predictive_plot()(state, display)

        assert result == "pass"
        assert len(display.prompt_calls) == 1

    def test_interactive_false_unchanged(self):
        display = _make_display(can_prompt=False)
        state = _posterior_state()

        state, result = posterior_predictive_plot(interactive=False)(state, display)

        assert result == "NA"
        assert display.prompt_calls == []
        display.logger.warning.assert_not_called()


class TestDisplayCanPrompt:
    def test_modelling_display_can_prompt_reflects_stdin_tty(self, monkeypatch):
        import sys

        display = ModellingDisplay()

        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        assert display.can_prompt() is False

        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        assert display.can_prompt() is True


def _normal_model(features):
    import numpyro
    import numpyro.distributions as dist

    theta = numpyro.sample("theta", dist.Normal(0.0, 1.0))
    with numpyro.plate("obs_plate", 20):
        numpyro.sample("obs", dist.Normal(theta, 1.0), obs=features["obs"])


def _unpredicted_state() -> ModelAnalysisState:
    """Posterior of 2 chains x 100 draws with no posterior_predictive group."""
    rng = np.random.default_rng(0)
    n_obs = 20
    obs = rng.normal(size=n_obs)
    idata = az.from_dict(
        posterior={"theta": rng.normal(size=(2, 100))},
        observed_data={"obs": obs},
        coords={"obs_dim_0": np.arange(n_obs)},
        dims={"obs": ["obs_dim_0"]},
    )
    return ModelAnalysisState(
        model=_normal_model,
        model_config=ModelConfig(),
        features={"obs": obs},
        inference_data=idata,
        is_fitted=True,
    )


def _n_predictive_draws(state: ModelAnalysisState) -> int:
    sizes = state.inference_data.posterior_predictive.sizes
    return sizes["chain"] * sizes["draw"]


class TestPosteriorPredictiveNumSamples:
    """num_samples must limit how many posterior draws are predicted from."""

    def test_num_samples_limits_predictive_draws(self):
        import warnings

        state = _unpredicted_state()
        with warnings.catch_warnings():
            # NumPyro warns when its own num_samples disagrees with the draws
            # it is given; that mismatch must no longer happen.
            warnings.filterwarnings("error", message=".*num_samples.*")
            state, _ = posterior_predictive_plot(num_samples=20, interactive=False)(
                state, _make_display(can_prompt=False)
            )

        assert _n_predictive_draws(state) == 20

    def test_num_samples_above_available_uses_all_draws(self):
        state = _unpredicted_state()

        state, _ = posterior_predictive_plot(num_samples=5000, interactive=False)(
            state, _make_display(can_prompt=False)
        )

        assert _n_predictive_draws(state) == 200

    def test_same_seed_gives_same_predictions(self):
        runs = []
        for _ in range(2):
            state, _ = posterior_predictive_plot(num_samples=20, interactive=False)(
                _unpredicted_state(), _make_display(can_prompt=False)
            )
            runs.append(state.inference_data.posterior_predictive["obs"].values)

        np.testing.assert_array_equal(runs[0], runs[1])

    def test_subsample_indices_are_unique_and_span_chains(self):
        import jax

        from hibayes.check.checkers import _subsample_draw_indices

        idx = _subsample_draw_indices(jax.random.PRNGKey(0), 200, 20)

        assert len(set(idx.tolist())) == 20
        assert idx.min() < 100 <= idx.max()
        assert _subsample_draw_indices(jax.random.PRNGKey(0), 200, 200) is None

    def test_num_samples_below_one_rejected(self):
        import pytest

        with pytest.raises(ValueError, match="num_samples"):
            posterior_predictive_plot(num_samples=0)


class TestPosteriorPredictiveHist:
    """kind='hist' must work whether or not predictions were generated this call."""

    def test_hist_reuses_existing_posterior_predictive(self):
        state = _unpredicted_state()
        state, _ = posterior_predictive_plot(num_samples=20, interactive=False)(
            state, _make_display(can_prompt=False)
        )
        # The group now exists, so this call skips Predictive and must still plot.
        state, verdict = posterior_predictive_plot(kind="hist", interactive=False)(
            state, _make_display(can_prompt=False)
        )

        assert verdict == "NA"
        assert _n_predictive_draws(state) == 20

    def test_hist_with_fresh_predictions(self):
        state, verdict = posterior_predictive_plot(
            num_samples=20, kind="hist", interactive=False
        )(_unpredicted_state(), _make_display(can_prompt=False))

        assert verdict == "NA"
        assert _n_predictive_draws(state) == 20
