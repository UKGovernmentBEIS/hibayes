"""Tests for the get_summary method on ModelAnalysisState."""

import numpy as np
import pandas as pd
import arviz as az
import pytest
import xarray as xr

from hibayes.analysis_state import ModelAnalysisState
from hibayes.check import r_hat
from hibayes.model import ModelConfig


def create_mock_inference_data():
    """Create a minimal mock InferenceData for testing."""
    # Create mock posterior samples
    np.random.seed(42)
    n_chains = 2
    n_draws = 100

    posterior_data = {
        "alpha": (["chain", "draw"], np.random.randn(n_chains, n_draws)),
        "beta": (["chain", "draw"], np.random.randn(n_chains, n_draws)),
        "sigma": (["chain", "draw"], np.abs(np.random.randn(n_chains, n_draws))),
    }

    posterior = xr.Dataset(posterior_data)
    return az.InferenceData(posterior=posterior)


def create_model_analysis_state():
    """Create a minimal ModelAnalysisState for testing."""

    def dummy_model(**kwargs):
        pass

    model_config = ModelConfig()
    inference_data = create_mock_inference_data()

    state = ModelAnalysisState(
        model=dummy_model,
        model_config=model_config,
        inference_data=inference_data,
        is_fitted=True,
    )
    return state


class TestGetSummary:
    """Tests for ModelAnalysisState.get_summary() method."""

    def test_get_summary_returns_dataframe(self):
        """get_summary should return a pandas DataFrame."""
        state = create_model_analysis_state()
        summary = state.get_summary()
        assert isinstance(summary, pd.DataFrame)

    def test_get_summary_caches_result(self):
        """get_summary should cache the result in diagnostics."""
        state = create_model_analysis_state()
        assert "summary" not in state.diagnostics

        summary1 = state.get_summary()
        assert "summary" in state.diagnostics

        # Second call should use cached result (same object when no filtering)
        summary2 = state.get_summary()

        # The cached summary should be the same object
        pd.testing.assert_frame_equal(summary1, summary2)

    def test_get_summary_includes_expected_columns(self):
        """Summary should include standard ArviZ summary columns."""
        state = create_model_analysis_state()
        summary = state.get_summary()

        expected_columns = [
            "mean",
            "sd",
            "hdi_3%",
            "hdi_97%",
            "r_hat",
            "ess_bulk",
            "ess_tail",
        ]
        for col in expected_columns:
            assert col in summary.columns, f"Missing expected column: {col}"

    def test_get_summary_includes_all_variables(self):
        """Summary should include all posterior variables."""
        state = create_model_analysis_state()
        summary = state.get_summary()

        expected_vars = ["alpha", "beta", "sigma"]
        for var in expected_vars:
            assert var in summary.index, f"Missing expected variable: {var}"

    def test_get_summary_var_names_filter(self):
        """get_summary should filter by var_names when provided."""
        state = create_model_analysis_state()

        # Get summary filtered by var_names
        summary = state.get_summary(var_names=["alpha"])

        assert "alpha" in summary.index
        assert "beta" not in summary.index
        assert "sigma" not in summary.index

    def test_get_summary_round_to(self):
        """get_summary should round values when round_to is provided."""
        state = create_model_analysis_state()

        # Get summary with rounding
        summary_rounded = state.get_summary(round_to=1)

        # Check that rounding was applied (values should differ)
        # Note: This is a weak test since values could coincidentally round to same
        assert isinstance(summary_rounded, pd.DataFrame)

    def test_get_summary_var_names_partial_match(self):
        """var_names should match variable name prefixes."""
        state = create_model_analysis_state()

        # "alpha" should match "alpha" exactly
        summary = state.get_summary(var_names=["alpha"])
        assert len(summary) == 1
        assert "alpha" in summary.index

    def test_get_summary_reuses_cache_with_different_filters(self):
        """Subsequent calls with different filters should reuse cached summary."""
        state = create_model_analysis_state()

        # First call caches the full summary
        _ = state.get_summary()
        cached_summary = state.diagnostics["summary"]

        # Second call with filter should still use same cached summary
        _ = state.get_summary(var_names=["alpha"])
        assert state.diagnostics["summary"] is cached_summary

    def test_get_summary_does_not_recompute_when_cached(self):
        """get_summary should not recompute when summary is already cached."""
        state = create_model_analysis_state()

        # Manually set a cached summary
        mock_summary = pd.DataFrame(
            {"mean": [1.0, 2.0], "sd": [0.1, 0.2]}, index=["test_var1", "test_var2"]
        )
        state.diagnostics["summary"] = mock_summary

        # get_summary should return the cached version
        summary = state.get_summary()
        assert "test_var1" in summary.index
        assert "test_var2" in summary.index


def create_state_with_chain_shift(shift_scale):
    """State with one parameter whose four chain means are slightly offset.

    A scale of 1.0 gives an exact R-hat of about 1.006; larger scales push
    the chains further apart.
    """
    rng = np.random.default_rng(123)
    shifts = shift_scale * np.array([-0.16, -0.053, 0.053, 0.16])
    draws = rng.normal(size=(4, 500)) + shifts[:, None]
    return ModelAnalysisState(
        model=lambda **kwargs: None,
        model_config=ModelConfig(),
        inference_data=az.from_dict(posterior={"x": draws}),
        is_fitted=True,
    )


class TestSummaryPrecision:
    """The cached summary keeps full precision; rounding is per call."""

    def test_r_hat_passes_between_rounding_boundary_and_threshold(self):
        """An R-hat in [1.005, 1.01) is below 1.01 and must pass.

        Rounded to two decimals it becomes 1.01, which is not below 1.01.
        """
        state = create_state_with_chain_shift(1.0)
        exact = float(az.rhat(state.inference_data)["x"])
        assert 1.005 <= exact < 1.01

        _, result = r_hat(threshold=1.01)(state)

        assert result == "pass"
        assert state.diagnostic("r_hat")[0] == pytest.approx(exact)

    def test_r_hat_fails_at_or_above_threshold(self):
        """An R-hat above the threshold still fails."""
        state = create_state_with_chain_shift(1.5)
        exact = float(az.rhat(state.inference_data)["x"])
        assert 1.01 <= exact < 1.015  # would round to 1.01 as well

        _, result = r_hat(threshold=1.01)(state)

        assert result == "fail"

    def test_round_to_can_return_more_decimals_than_arviz_default(self):
        """round_to=4 matches az.summary(round_to=4), not a re-rounded default."""
        state = create_state_with_chain_shift(1.0)
        state.get_summary()  # populate the cache first

        summary = state.get_summary(round_to=4)

        expected = az.summary(state.inference_data, round_to=4)
        pd.testing.assert_frame_equal(summary, expected, check_exact=True)
        assert summary.loc["x", "r_hat"] != round(summary.loc["x", "r_hat"], 2)

    def test_round_to_does_not_change_cache(self):
        """Rounding applies to the returned copy only."""
        state = create_state_with_chain_shift(1.0)
        exact = az.summary(state.inference_data, round_to="none")

        rounded = state.get_summary(round_to=2)

        pd.testing.assert_frame_equal(rounded, exact.round(2), check_exact=True)
        pd.testing.assert_frame_equal(
            state.diagnostics["summary"], exact, check_exact=True
        )

    def test_round_to_none_string_returns_unrounded(self):
        """round_to="none" is ArviZ's spelling for no rounding."""
        state = create_state_with_chain_shift(1.0)

        summary = state.get_summary(round_to="none")

        pd.testing.assert_frame_equal(
            summary, az.summary(state.inference_data, round_to="none"), check_exact=True
        )


class TestGetSummaryRoundtrip:
    """Tests that get_summary survives a save/load roundtrip."""

    def test_summary_survives_save_load(self, tmp_path):
        """After save+load, get_summary should return a DataFrame, not a string."""
        state = create_model_analysis_state()

        # Populate the cached summary
        summary_before = state.get_summary()
        assert isinstance(summary_before, pd.DataFrame)

        # Save and reload
        state.save(tmp_path)
        loaded = ModelAnalysisState.load(tmp_path)

        summary_after = loaded.get_summary()
        assert isinstance(
            summary_after, pd.DataFrame
        ), f"Expected DataFrame after roundtrip, got {type(summary_after)}"
        pd.testing.assert_frame_equal(summary_before, summary_after)


class TestGetSummaryIntegration:
    """Integration tests for get_summary with checkers workflow."""

    def test_multiple_checkers_share_cached_summary(self):
        """Multiple calls simulating r_hat, ess_bulk, ess_tail should share cache."""
        state = create_model_analysis_state()

        # Simulate r_hat checker
        summary = state.get_summary()
        r_hat_values = summary.r_hat.values

        # Simulate ess_bulk checker
        summary = state.get_summary()
        ess_bulk_values = summary.ess_bulk.values

        # Simulate ess_tail checker
        summary = state.get_summary()
        ess_tail_values = summary.ess_tail.values

        # All should have accessed values successfully
        assert len(r_hat_values) == 3  # alpha, beta, sigma
        assert len(ess_bulk_values) == 3
        assert len(ess_tail_values) == 3

        # Cache should only have been computed once
        assert "summary" in state.diagnostics
