from __future__ import annotations

from typing import TYPE_CHECKING

import arviz as az
import jax
from numpyro.infer import HMC, MCMC, NUTS

from ..utils.logger import active_log_file
from .memory import report_fit_memory
from .model_config import INIT_FUNCTION_MAP

if TYPE_CHECKING:
    from ..analysis_state import ModelAnalysisState
    from ..ui import ModellingDisplay


# Inference data groups which do not depend on a fit.
_PRIOR_GROUPS = ("prior", "prior_predictive", "sample_stats_prior")


def fit(
    model_analysis_state: ModelAnalysisState, display: ModellingDisplay | None = None
) -> None:
    """
    Run an MCMC fit and store the result.
    """
    if display:
        display.update_header(f"Fitting {model_analysis_state.model_name}")

    cfg = model_analysis_state.model_config.fit
    init_fn = INIT_FUNCTION_MAP[cfg.init_strategy]
    if cfg.method == "NUTS":
        kernel = NUTS(
            model_analysis_state.model,
            target_accept_prob=cfg.target_accept,
            max_tree_depth=cfg.max_tree_depth,
            init_strategy=init_fn(),
        )
    elif cfg.method == "HMC":
        # max_tree_depth is specific to NUTS
        kernel = HMC(
            model_analysis_state.model,
            target_accept_prob=cfg.target_accept,
            init_strategy=init_fn(),
        )
    else:
        raise ValueError(f"Unsupported inference method: {cfg.method}")

    mcmc = MCMC(
        kernel,
        num_samples=cfg.samples,
        num_warmup=cfg.warmup,
        num_chains=cfg.chains,
        progress_bar=cfg.progress_bar,
        chain_method=model_analysis_state.platform_config.chain_method,
    )

    rng_key = jax.random.PRNGKey(cfg.seed)
    model_args = (model_analysis_state.features,)
    extra_fields = ("potential_energy", "energy")

    if display:
        display.update_stat("Statistical Models", model_analysis_state.model_name)
        display.update_stat("Chains", cfg.chains)
        display.update_stat("Samples", cfg.samples)
        display.update_stat("Method", cfg.method)
        display.update_stat("Status", "Running")
        display.set_fit_context(
            chain_method=model_analysis_state.platform_config.chain_method,
            num_chains=cfg.chains,
        )

    # Advisory only: reports estimated memory and warns, never stops the fit.
    report_fit_memory(mcmc, model_args, extra_fields, display=display)

    try:
        mcmc.run(rng_key, *model_args, extra_fields=extra_fields)
        if display:
            display.update_stat("Status", "Completed")
    except KeyboardInterrupt:  # pragma: no cover
        if display:
            display.logger.info("MCMC interrupted by user")
        raise
    except Exception as e:  # pragma: no cover
        if display:
            display.update_stat("Status", "Failed")
            display.update_stat("Errors encountered", str(e))
        raise

    idata: az.InferenceData = az.from_numpyro(
        mcmc,
        coords=model_analysis_state.coords,
        dims=model_analysis_state.dims,
    )
    # Keep what was computed before the fit (e.g. prior predictive checks), but
    # never in place of what this fit produced. On a refit only the prior
    # groups are kept: everything else was derived from the previous posterior.
    previous = model_analysis_state.inference_data
    if previous is not None:
        refit = model_analysis_state.is_fitted
        fitted_groups = set(idata.groups())
        kept = {
            group: getattr(previous, group)
            for group in previous.groups()
            if group not in fitted_groups and (not refit or group in _PRIOR_GROUPS)
        }
        if kept:
            idata.add_groups(kept)

    # good point to store the observed data as well (overwriting any dummy data from prior checks)
    idata.extend(
        az.from_dict(
            observed_data={"obs": model_analysis_state.features.get("obs", None)},
        ),
        join="right",
    )
    model_analysis_state.inference_data = idata
    model_analysis_state.is_fitted = True
    # so the saved model says which run's log has its fit
    model_analysis_state.log_file = active_log_file()
