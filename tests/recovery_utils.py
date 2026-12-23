"""Shared machinery for the statistical correctness tests.

A ``Case`` is a model, the features it is fitted to and the true values the
fit should find. ``recovery_problems`` fits the case and returns the reasons,
if any, that a truth was not recovered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Union

import arviz as az
import jax
import numpy as np
import pandas as pd
import xarray as xr
from numpyro.infer import Predictive
from scipy.stats import binom

from hibayes.analysis_state import AnalysisState, ModelAnalysisState
from hibayes.model import ModelConfig, ModelsToRunConfig, fit, model_coords_and_dims
from hibayes.platform import PlatformConfig
from hibayes.process import ProcessConfig

SEEDS = (0, 1)
# Chance that a correct model puts one true value outside its interval, or
# fails one coverage check.
TAIL = 0.001
# Posterior sd must be below this fraction of the prior sd.
MAX_SD_RATIO = 0.5
MAX_RHAT = 1.01
# Vectors at least this long also get the 90% coverage check.
LONG = 20

# Enough draws that R-hat's own sampling noise stays well below MAX_RHAT: at
# 1500 a correct fit can exceed it for slowly mixing parameters.
FIT = {"samples": 4000, "warmup": 1000, "chains": 4, "progress_bar": False}

# A quantity is a posterior variable's name, or a function of the draws.
Quantity = Union[str, Callable[[xr.Dataset], xr.DataArray]]


@dataclass
class Truth:
    """A known value and how to read the matching quantity from the draws.

    A NumPy ``value`` is compared in the order the model holds it. A labelled
    ``value`` (see ``by_label``) is matched to the draws by coordinate.
    """

    value: Union[np.ndarray, xr.DataArray]
    quantity: Quantity

    def draws(self, samples: xr.Dataset) -> np.ndarray:
        """Draws of the quantity, shape (num_draws, value.size)."""
        found = (
            self.quantity(samples)
            if callable(self.quantity)
            else samples[self.quantity]
        )
        if isinstance(self.value, xr.DataArray):
            found = found.sel({dim: self.value[dim].values for dim in self.value.dims})
            found = found.transpose("chain", "draw", *self.value.dims)
        else:
            found = found.transpose("chain", "draw", ...)
        return found.values.reshape(found.sizes["chain"] * found.sizes["draw"], -1)


@dataclass
class Case:
    model: Callable
    features: dict
    truths: dict[str, Truth] = field(default_factory=dict)
    coords: dict | None = None
    dims: dict | None = None
    fit: dict = field(default_factory=lambda: dict(FIT))
    # Other model config entries, e.g. a tag to tell two fits of a model apart.
    model_config: dict = field(default_factory=dict)
    # Checks of what is reported from the fit (tables), run after it. Each
    # takes the fitted model state and returns the problems it found.
    reports: list[Callable[[ModelAnalysisState], list]] = field(default_factory=list)

    def expect(self, name: str, value, quantity: Quantity | None = None) -> None:
        if not isinstance(value, xr.DataArray):
            value = np.asarray(value, dtype=float)
        self.truths[name] = Truth(value, quantity or name)


def by_label(**dims: dict) -> xr.DataArray:
    """A truth for each label: ``by_label(group={"a": 0.1, "b": -0.3})``."""
    ((dim, values),) = dims.items()
    return xr.DataArray(
        np.array(list(values.values()), dtype=float),
        dims=[dim],
        coords={dim: list(values)},
    )


def run_processors(data: pd.DataFrame, config: dict) -> Case:
    """Process ``data`` and build the model as the pipeline stages do."""
    state = AnalysisState(data=data)
    for processor in ProcessConfig.from_dict(config["data_process"]).enabled_processors:
        state = processor(state)
    ((model, _),) = ModelsToRunConfig.from_dict(config["model"]).enabled_models
    coords, dims = model_coords_and_dims(model, state.coords, state.dims)
    return Case(
        model=model,
        features=state.features,
        coords=coords,
        dims=dims,
    )


def shuffled(rng, rows: list[dict]) -> pd.DataFrame:
    """Rows in random order: nothing may depend on how the table is sorted."""
    data = pd.DataFrame(rows)
    return data.iloc[rng.permutation(len(data))].reset_index(drop=True)


def scrambled_labels(rng, prefix: str, count: int) -> list[str]:
    """Labels whose alphabetical order is unrelated to the order they are
    simulated in."""
    return [f"{prefix}-{code:03d}" for code in rng.permutation(count)]


def fit_case(case: Case, seed: int) -> ModelAnalysisState:
    state = ModelAnalysisState(
        model=case.model,
        model_config=ModelConfig.from_dict(
            {"fit": {**case.fit, "seed": seed}, **case.model_config}
        ),
        platform_config=PlatformConfig(chain_method="sequential"),
        features=case.features,
        coords=case.coords,
        dims=case.dims,
    )
    fit(state)
    return state


def prior_draws(case: Case, posterior: xr.Dataset, seed: int) -> xr.Dataset:
    """Draws from the prior, laid out and labelled like the posterior."""
    samples = Predictive(case.model, num_samples=4000)(
        jax.random.PRNGKey(seed), {**case.features, "obs": None}
    )
    labels = {
        name: coord
        for name, coord in posterior.coords.items()
        if name not in ("chain", "draw")
    }
    return xr.Dataset(
        {
            name: (posterior[name].dims, np.asarray(samples[name])[None])
            for name in posterior.data_vars
            if name in samples
        },
        coords=labels,
    )


def check_truth(
    name: str, truth: Truth, posterior: xr.Dataset, prior: xr.Dataset
) -> list:
    """Reasons this truth was not recovered (empty if it was)."""
    problems = []
    post = truth.draws(posterior)
    pre = truth.draws(prior)
    value = np.asarray(truth.value, dtype=float).ravel()
    assert (
        post.shape[1] == value.size
    ), f"{name}: {post.shape[1]} values, {value.size} truths"

    # Elements fixed by the coding (a reference level at zero) have no prior
    # spread and nothing to learn.
    free = pre.std(axis=0) > 0
    if free.any():
        ratio = post[:, free].std(axis=0).mean() / pre[:, free].std(axis=0).mean()
        if ratio > MAX_SD_RATIO:
            problems.append(
                f"{name}: posterior sd is {ratio:.2f} of the prior sd "
                f"(limit {MAX_SD_RATIO}); the data barely informed it"
            )

    lo, hi = np.quantile(post, [TAIL / 2, 1 - TAIL / 2], axis=0)
    missed = int(((value < lo) | (value > hi)).sum())
    # A scalar or short vector must be inside every interval. A long vector
    # is allowed the few misses a correct model would produce by chance.
    allowed = int(binom.isf(TAIL, value.size, TAIL)) if value.size >= LONG else 0
    if missed > allowed:
        worst = np.argmax(
            np.abs(post.mean(axis=0) - value) / (post.std(axis=0) + 1e-12)
        )
        problems.append(
            f"{name}: {missed} of {value.size} truths outside the central "
            f"{1 - TAIL:.1%} interval (allowed {allowed}); e.g. element "
            f"{worst}: truth {value[worst]:.3f}, interval "
            f"[{lo[worst]:.3f}, {hi[worst]:.3f}]"
        )

    if value.size >= LONG:
        lo, hi = np.quantile(post, [0.05, 0.95], axis=0)
        covered = int(((value >= lo) & (value <= hi)).sum())
        needed = int(binom.ppf(TAIL, value.size, 0.9))
        if covered < needed:
            problems.append(
                f"{name}: 90% intervals cover {covered} of {value.size} truths "
                f"(need at least {needed})"
            )
    return problems


def recovery_problems(case: Case, seed: int) -> list:
    fitted = fit_case(case, seed)
    posterior = fitted.inference_data.posterior
    prior = prior_draws(case, posterior, seed)
    rhat = az.rhat(posterior)
    worst_rhat = max(float(rhat[name].max()) for name in rhat.data_vars)
    problems = []
    if not worst_rhat < MAX_RHAT:
        problems.append(f"chains disagree: largest R-hat is {worst_rhat:.3f}")
    for name, truth in case.truths.items():
        problems += check_truth(name, truth, posterior, prior)
    for report in case.reports:
        problems += report(fitted)
    return problems


def analysis_state_of(fitted: ModelAnalysisState) -> AnalysisState:
    """An analysis state holding one fitted model, as communicators expect."""
    state = AnalysisState(data=pd.DataFrame())
    state.add_model(fitted)
    return state


# ---------------------------------------------------------------------------
# Inspect eval logs
# ---------------------------------------------------------------------------


def write_log(
    path,
    model: str,
    dataset: str,
    answers: list[tuple],
    metadata: dict | None = None,
) -> None:
    """Write an Inspect eval log.

    ``answers`` is (sample id, epoch, score). ``metadata`` maps a sample id
    to that sample's metadata.
    """
    from inspect_ai.log import (
        EvalConfig,
        EvalDataset,
        EvalLog,
        EvalSample,
        EvalSpec,
        EvalStats,
        write_eval_log,
    )
    from inspect_ai.scorer import Score

    log = EvalLog(
        status="success",
        eval=EvalSpec(
            created="2025-01-01T00:00:00+00:00",
            task=dataset,
            dataset=EvalDataset(name=dataset),
            model=model,
            config=EvalConfig(),
        ),
        stats=EvalStats(
            started_at="2025-01-01T00:00:00+00:00",
            completed_at="2025-01-01T01:00:00+00:00",
        ),
        samples=[
            EvalSample(
                id=sample_id,
                epoch=epoch,
                input=f"question {sample_id}",
                target="answer",
                scores={"match": Score(value=score)},
                metadata=(metadata or {}).get(sample_id, {}),
            )
            for sample_id, epoch, score in answers
        ],
    )
    write_eval_log(log, str(path))


def load_logs(paths: list, extractors: list | None = None) -> pd.DataFrame:
    """Load eval logs as the load stage does."""
    from hibayes.load import DataLoaderConfig
    from hibayes.load.load import get_sample_df

    config = {"paths": {"files_to_process": [str(path) for path in paths]}}
    if extractors is not None:
        config["extractors"] = {"enabled": extractors}
    return get_sample_df(DataLoaderConfig.from_dict(config))
