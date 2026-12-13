"""Regression tests for review findings in model/fit.py."""

from __future__ import annotations

import sys

import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
import xarray as xr
from numpyro.infer.initialization import init_to_uniform

import hibayes.model  # noqa: F401  (so that the fit module is imported)
from hibayes.analysis_state import ModelAnalysisState
from hibayes.model import ModelConfig, fit
from hibayes.platform import PlatformConfig

fit_module = sys.modules["hibayes.model.fit"]

OBS = np.random.default_rng(0).normal(1.0, 1.0, 8)


def normal_model(features):
    mu = numpyro.sample("mu", dist.Normal(0, 1))
    with numpyro.plate("item", len(features["obs"])):
        numpyro.sample("obs", dist.Normal(mu, 1.0), obs=features["obs"])


def _config(samples: int, seed: int = 0, **fit_settings) -> ModelConfig:
    return ModelConfig.from_dict(
        {
            "fit": {
                "samples": samples,
                "warmup": 20,
                "chains": 1,
                "seed": seed,
                "progress_bar": False,
                **fit_settings,
            }
        }
    )


def _state(config: ModelConfig, **kwargs) -> ModelAnalysisState:
    return ModelAnalysisState(
        model=normal_model,
        model_config=config,
        platform_config=PlatformConfig(chain_method="sequential"),
        features={"obs": OBS},
        **kwargs,
    )


def _prior_group(draws: int = 5) -> xr.Dataset:
    return xr.Dataset({"mu": (["chain", "draw"], np.zeros((1, draws)))})


def test_refit_replaces_the_previous_posterior():
    state = _state(_config(samples=20))
    fit(state)
    first = state.inference_data.posterior["mu"].values.copy()
    assert state.inference_data.posterior.sizes["draw"] == 20

    state.model_config = _config(samples=30, seed=5)
    fit(state)

    idata = state.inference_data
    assert idata.posterior.sizes["draw"] == 30
    assert idata.sample_stats.sizes["draw"] == 30
    assert idata.log_likelihood.sizes["draw"] == 30
    assert not np.array_equal(first, idata.posterior["mu"].values[:, :20])


def test_refit_drops_groups_derived_from_the_previous_posterior():
    state = _state(_config(samples=20))
    state.inference_data.add_groups(prior=_prior_group())
    fit(state)
    state.inference_data.add_groups(
        posterior_predictive=xr.Dataset(
            {"obs": (["chain", "draw", "obs_dim_0"], np.zeros((1, 20, 8)))}
        )
    )

    state.model_config = _config(samples=30)
    fit(state)

    groups = state.inference_data.groups()
    assert "posterior_predictive" not in groups
    assert "prior" in groups  # does not depend on the fit


def test_first_fit_keeps_what_was_computed_before_it():
    state = _state(_config(samples=20))
    state.inference_data.add_groups(
        prior=_prior_group(),
        prior_predictive=_prior_group(),
        # the placeholder the prior predictive plot adds
        observed_data=xr.Dataset({"obs": (["obs_dim_0"], np.full(8, np.nan))}),
    )
    fit(state)

    idata = state.inference_data
    assert {"prior", "prior_predictive", "posterior", "observed_data"} <= set(
        idata.groups()
    )
    assert idata.prior.sizes["draw"] == 5
    np.testing.assert_allclose(idata.observed_data["obs"].values, OBS)
    assert state.is_fitted


def test_hmc_receives_the_fit_settings_it_supports(monkeypatch):
    received = {}

    class SpyHMC(fit_module.HMC):
        def __init__(self, *args, **kwargs):
            received.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(fit_module, "HMC", SpyHMC)
    state = _state(
        _config(samples=10, method="HMC", target_accept=0.9, init_strategy="uniform")
    )
    fit(state)

    assert received["target_accept_prob"] == 0.9
    assert received["init_strategy"].func is init_to_uniform().func
    assert "max_tree_depth" not in received  # NUTS only
    assert state.inference_data.posterior.sizes["draw"] == 10


def test_unsupported_method_is_rejected_before_fitting():
    with pytest.raises(ValueError, match="Unsupported inference method"):
        _config(samples=10, method="nuts")
