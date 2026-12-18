"""Parameter recovery for every built-in model, and for the pipeline.

Each case simulates data with plain NumPy from the data generating process a
model's story describes, at known parameter values, fits the model through
``hibayes.model.fit`` and checks that the posterior finds those values. The
simulators deliberately do not reuse the model code, so a model that stops
implementing its story (a wrong index, link, sign or coding) fails here even
though it still samples cleanly.

There are two kinds of case:

- Model cases hand the model its feature arrays directly. They test the
  model code and the fit.
- Pipeline cases start from a raw table, one row per answer with text labels
  in shuffled order, and run it through the processors and model named in a
  config, as ``hibayes-full`` would. Truths are then looked up by label, so
  a mistake in counting, category order, reference category, standardising
  or labelling the posterior fails here.

For every checked quantity the test asserts that:

1. the chains agree (R-hat),
2. the data were used: the posterior is much narrower than the prior,
3. the truth lies inside a wide central posterior interval, and
4. for long vectors (per-group effects), the 90% intervals cover about 90% of
   the truths.

2 and 3 together pin the estimate: a narrow interval that contains the truth
is an accurate one. The thresholds in 3 and 4 are set so that a correct model
misses any one true value, or fails any one coverage check, about once in a
thousand times. The data are large enough that posteriors are narrow, so an
error of more than a few posterior standard deviations is caught; smaller
biases are not.

These fits take minutes, so the module is marked ``slow`` and is skipped
unless pytest is run with ``--runslow``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Union

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from numpyro.infer import Predictive
from scipy.special import expit
from scipy.stats import binom

from hibayes.analysis_state import AnalysisState, ModelAnalysisState
from hibayes.model import ModelConfig, ModelsToRunConfig, fit, model_coords_and_dims
from hibayes.model.models import (
    accuracy_comparison,
    group_beta_binomial,
    linear_group_binomial,
    ordered_logistic_model,
    simplified_group_binomial_exponential,
    three_level_group_binomial,
    three_level_group_binomial_exponential,
    two_level_group_binomial,
)
from hibayes.platform import PlatformConfig
from hibayes.process import ProcessConfig

pytestmark = pytest.mark.slow

SEEDS = (0, 1)
# Chance that a correct model puts one true value outside its interval, or
# fails one coverage check.
TAIL = 0.001
# Posterior sd must be below this fraction of the prior sd.
MAX_SD_RATIO = 0.5
MAX_RHAT = 1.01
# Vectors at least this long also get the 90% coverage check.
LONG = 20

FIT = {"samples": 1500, "warmup": 1000, "chains": 4, "progress_bar": False}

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


# ---------------------------------------------------------------------------
# Simulators: the models' stories, written independently of the model code
# ---------------------------------------------------------------------------


def _one_level_data(rng, mu, sigma, num_group, rows_per_group, n_total):
    effects = mu + sigma * rng.standard_normal(num_group)
    group_index = np.repeat(np.arange(num_group), rows_per_group)
    totals = np.full(group_index.shape, n_total)
    features = {
        "group_index": jnp.array(group_index),
        "num_group": num_group,
        "n_total": jnp.array(totals),
    }
    return effects, group_index, totals, features


def two_level_case(rng) -> Case:
    mu, sigma = 0.5, 0.8
    effects, idx, totals, features = _one_level_data(rng, mu, sigma, 60, 1, 200)
    features["obs"] = jnp.array(rng.binomial(totals, expit(effects[idx])))
    case = Case(two_level_group_binomial(), features)
    case.expect("overall_mean", mu)
    case.expect("sigma_group", sigma)
    case.expect("group_effects", effects)
    return case


def simplified_exponential_case(rng) -> Case:
    mu, sigma = -0.4, 0.6
    effects, idx, totals, features = _one_level_data(rng, mu, sigma, 60, 1, 200)
    features["obs"] = jnp.array(rng.binomial(totals, expit(effects[idx])))
    case = Case(simplified_group_binomial_exponential(), features)
    case.expect("overall_mean", mu)
    case.expect("sigma_group", sigma)
    case.expect("group_effects", effects)
    return case


def beta_binomial_case(rng) -> Case:
    mu, sigma, concentration = 0.2, 0.7, 4.0
    effects, idx, totals, features = _one_level_data(rng, mu, sigma, 25, 40, 10)
    # Each row (task) has its own success rate, Beta around its group's rate.
    p_group = expit(effects[idx])
    p_row = rng.beta(p_group * concentration, (1 - p_group) * concentration)
    features["obs"] = jnp.array(rng.binomial(totals, p_row))
    case = Case(group_beta_binomial(), features)
    case.expect("overall_mean", mu)
    case.expect("sigma_group", sigma)
    case.expect("concentration", concentration)
    case.expect("group_effects", effects)
    return case


def _three_level_case(rng, model, mu, sigmas) -> Case:
    shape = (10, 6, 5)
    sigma_group, sigma_subgroup, sigma_subsubgroup = sigmas
    group = mu + sigma_group * rng.standard_normal(shape[0])
    subgroup = group[:, None] + sigma_subgroup * rng.standard_normal(shape[:2])
    subsubgroup = subgroup[:, :, None] + sigma_subsubgroup * rng.standard_normal(shape)
    # One row per cell: subgroups are numbered within their group, and
    # subsubgroups within their subgroup.
    g, s, ss = (index.ravel() for index in np.indices(shape))
    totals = np.full(g.shape, 200)
    features = {
        "group_index": jnp.array(g),
        "subgroup_index": jnp.array(s),
        "subsubgroup_index": jnp.array(ss),
        "num_group": shape[0],
        "num_subgroup": shape[1],
        "num_subsubgroup": shape[2],
        "n_total": jnp.array(totals),
        "obs": jnp.array(rng.binomial(totals, expit(subsubgroup[g, s, ss]))),
    }
    case = Case(model, features)
    case.expect("overall_mean", mu)
    case.expect("sigma_group", sigma_group)
    case.expect("sigma_subgroup", sigma_subgroup)
    case.expect("sigma_subsubgroup", sigma_subsubgroup)
    case.expect("group_effects", group)
    case.expect("subgroup_effects", subgroup)
    case.expect("subsubgroup_effects", subsubgroup)
    return case


def three_level_case(rng) -> Case:
    # The default HalfNormal(0.1) scales assume near-identical units; recovery
    # of clearly different units needs the wider scales the docstring advises.
    model = three_level_group_binomial(
        prior_sigma_group_scale=1.0,
        prior_sigma_subgroup_scale=1.0,
        prior_sigma_subsubgroup_scale=1.0,
    )
    return _three_level_case(rng, model, mu=0.3, sigmas=(0.8, 0.5, 0.3))


def three_level_exponential_case(rng) -> Case:
    model = three_level_group_binomial_exponential()
    return _three_level_case(rng, model, mu=-0.5, sigmas=(0.7, 0.4, 0.3))


def _crossed_binomial(rng, logits_by_cell, rows_per_cell, n_total):
    g, s = (
        np.repeat(index.ravel(), rows_per_cell)
        for index in np.indices(logits_by_cell.shape)
    )
    totals = np.full(g.shape, n_total)
    return {
        "group_index": jnp.array(g),
        "subgroup_index": jnp.array(s),
        "num_group": logits_by_cell.shape[0],
        "num_subgroup": logits_by_cell.shape[1],
        "n_total": jnp.array(totals),
        "obs": jnp.array(rng.binomial(totals, expit(logits_by_cell[g, s]))),
    }


def linear_effect_coded_case(rng) -> Case:
    intercept = 0.4
    group = np.array([0.6, -0.2, -0.5, 0.1])
    subgroup = np.array([0.4, -0.1, -0.3])
    # Rows and columns sum to zero, as effect coding requires.
    interaction = np.array(
        [
            [0.30, -0.10, -0.20],
            [-0.20, 0.25, -0.05],
            [0.05, -0.25, 0.20],
            [-0.15, 0.10, 0.05],
        ]
    )
    logits = intercept + group[:, None] + subgroup[None, :] + interaction
    features = _crossed_binomial(rng, logits, rows_per_cell=5, n_total=200)
    model = linear_group_binomial(
        main_effects=["group", "subgroup"], interactions=[("group", "subgroup")]
    )
    case = Case(model, features)
    case.expect("intercept", intercept)
    case.expect("group_effects", group)
    case.expect("subgroup_effects", subgroup)
    case.expect("group_subgroup_effects", interaction)
    return case


def linear_dummy_coded_case(rng) -> Case:
    # Reference coding: the first level of each factor is fixed at zero and
    # the intercept is the log-odds of the (first, first) cell.
    intercept = 0.2
    group = np.array([0.0, 0.5, -0.4, 0.8])
    subgroup = np.array([0.0, -0.6, 0.3])
    logits = intercept + group[:, None] + subgroup[None, :]
    features = _crossed_binomial(rng, logits, rows_per_cell=5, n_total=200)
    model = linear_group_binomial(
        main_effects=["group", "subgroup"], effect_coding_for_main_effects=False
    )
    case = Case(model, features)
    case.expect("intercept", intercept)
    case.expect("group_effects", group)
    case.expect("subgroup_effects", subgroup)
    return case


def ordered_logistic_case(rng) -> Case:
    num_rows = 2000
    intercept = 0.3
    grader = np.array([0.5, -0.1, -0.4])
    difficulty_coef = -0.7
    difficulty_by_grader = np.array([0.3, -0.1, -0.2])
    # Ten cutpoints for the default 0-10 rubric, unevenly spaced.
    cutpoints = np.array([-4.0, -3.2, -2.1, -1.4, -0.3, 0.6, 1.2, 2.3, 3.0, 4.1])

    grader_index = rng.integers(0, len(grader), num_rows)
    difficulty = rng.standard_normal(num_rows)
    eta = (
        intercept
        + grader[grader_index]
        + (difficulty_coef + difficulty_by_grader[grader_index]) * difficulty
    )
    # The story: a latent score with logistic noise, sliced by the cutpoints.
    latent = eta + rng.logistic(size=num_rows)
    obs = (latent[:, None] > cutpoints[None, :]).sum(axis=1)

    features = {
        "grader_index": jnp.array(grader_index),
        "num_grader": len(grader),
        "difficulty": jnp.array(difficulty),
        "obs": jnp.array(obs),
    }
    model = ordered_logistic_model(
        main_effects=["grader"],
        continuous_effects=["difficulty"],
        interactions=[("difficulty", "grader")],
    )
    case = Case(model, features)
    case.expect("grader_effects", grader)
    case.expect("difficulty_coef", difficulty_coef)
    case.expect("difficulty_grader_effects", difficulty_by_grader)
    # Shifting the intercept and every cutpoint together leaves the likelihood
    # unchanged, so only their difference is identified by the data.
    case.expect(
        "cutpoints - intercept",
        cutpoints - intercept,
        lambda s: s["cutpoints"] - s["intercept"],
    )
    return case


def accuracy_comparison_case(rng) -> Case:
    """Three AI models on two benchmarks, two answers per item."""
    baseline = np.array([0.3, -0.6])
    difference = np.array([[-0.8, 0.5], [0.4, 1.0]])  # benchmark x other model
    item_sigma = np.array([1.5, 0.8])
    items_per_benchmark, epochs = 250, 2
    num_benchmark, num_model = len(baseline), difference.shape[1] + 1

    logits_by_model = (
        np.concatenate([np.zeros((num_benchmark, 1)), difference], axis=1)
        + baseline[:, None]
    )
    item_benchmark = np.repeat(np.arange(num_benchmark), items_per_benchmark)
    item_offset = item_sigma[item_benchmark] * rng.standard_normal(len(item_benchmark))

    item, model_index, _ = (
        index.ravel() for index in np.indices((len(item_benchmark), num_model, epochs))
    )
    benchmark = item_benchmark[item]
    logits = logits_by_model[benchmark, model_index] + item_offset[item]
    features = {
        "model_index": jnp.array(model_index),
        "num_model": num_model,
        "item_index": jnp.array(item),
        "num_item": len(item_benchmark),
        "benchmark_index": jnp.array(benchmark),
        "num_benchmark": num_benchmark,
        "obs": jnp.array(rng.binomial(1, expit(logits))),
    }
    case = Case(accuracy_comparison(group_column="benchmark"), features)
    case.expect("baseline", baseline)
    case.expect("difference", difference)
    case.expect("item_sigma", item_sigma)
    return case


MODEL_CASES = [
    two_level_case,
    simplified_exponential_case,
    beta_binomial_case,
    three_level_case,
    three_level_exponential_case,
    linear_effect_coded_case,
    linear_dummy_coded_case,
    ordered_logistic_case,
    accuracy_comparison_case,
]


# ---------------------------------------------------------------------------
# Pipeline cases: raw table -> processors -> model, truths looked up by label
# ---------------------------------------------------------------------------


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


def counted_groups_pipeline(rng) -> Case:
    """One row per trial -> groupby counts -> two_level_group_binomial."""
    mu, sigma = 0.5, 0.8
    tasks = scrambled_labels(rng, "task", 60)
    effects = dict(zip(tasks, mu + sigma * rng.standard_normal(len(tasks))))
    rows = [
        {"task": task, "correct": int(outcome)}
        for task, effect in effects.items()
        # Tasks differ in how many trials they have.
        for outcome in rng.random(rng.integers(100, 300)) < expit(effect)
    ]
    config = {
        "data_process": {
            "processors": [
                {
                    "map_columns": {
                        "column_mapping": {"task": "group", "correct": "score"}
                    }
                },
                {"groupby": {"groupby_columns": ["group"]}},
                {
                    "extract_features": {
                        "categorical_features": ["group"],
                        "continuous_features": ["n_total"],
                    }
                },
                {"extract_observed_feature": {"feature_name": "n_correct"}},
            ]
        },
        "model": {"models": [{"name": "two_level_group_binomial"}]},
    }
    case = run_processors(shuffled(rng, rows), config)
    case.expect("overall_mean", mu)
    case.expect("sigma_group", sigma)
    case.expect("group_effects", by_label(group=effects))
    return case


def _factorial_rows(rng, logit, models, domains, trials):
    return [
        {"model": model, "domain": domain, "score": int(outcome)}
        for model in models
        for domain in domains
        for outcome in rng.random(trials) < expit(logit(model, domain))
    ]


def reference_category_pipeline(rng) -> Case:
    """Dummy coding against a chosen reference that is not first by name."""
    intercept = 0.2
    model = {"delta": 0.5, "alpha": -0.4, "charlie": 0.0, "bravo": 0.8}
    domain = {"maths": 0.0, "physics": -0.6, "writing": 0.3}
    rows = _factorial_rows(
        rng, lambda m, d: intercept + model[m] + domain[d], model, domain, 1000
    )
    config = {
        "data_process": {
            "processors": [
                {"groupby": {"groupby_columns": ["model", "domain"]}},
                {
                    "extract_features": {
                        "categorical_features": ["model", "domain"],
                        "continuous_features": ["n_total"],
                        "reference_categories": {"model": "charlie"},
                    }
                },
                {"extract_observed_feature": {"feature_name": "n_correct"}},
            ]
        },
        "model": {
            "models": [
                {
                    "name": "linear_group_binomial",
                    "config": {
                        "main_effects": ["model", "domain"],
                        "effect_coding_for_main_effects": False,
                    },
                }
            ]
        },
    }
    case = run_processors(shuffled(rng, rows), config)
    case.expect("intercept", intercept)
    case.expect("model_effects", by_label(model=model))
    case.expect("domain_effects", by_label(domain=domain))
    return case


def effect_coded_pipeline(rng) -> Case:
    """Effect-coded main effects and their interaction, by label."""
    models, domains = ["delta", "alpha", "charlie", "bravo"], ["writing", "maths"]
    cell = xr.DataArray(
        [[0.9, 0.1], [-0.3, 0.2], [0.6, -0.5], [0.4, 1.0]],
        dims=["model", "domain"],
        coords={"model": models, "domain": domains},
    )
    rows = _factorial_rows(
        rng, lambda m, d: float(cell.sel(model=m, domain=d)), models, domains, 1000
    )
    config = {
        "data_process": {
            "processors": [
                {"groupby": {"groupby_columns": ["model", "domain"]}},
                {
                    "extract_features": {
                        "categorical_features": ["model", "domain"],
                        "continuous_features": ["n_total"],
                        "interactions": [["model", "domain"]],
                        "effect_coding_for_main_effects": True,
                    }
                },
                {"extract_observed_feature": {"feature_name": "n_correct"}},
            ]
        },
        "model": {
            "models": [
                {
                    "name": "linear_group_binomial",
                    "config": {
                        "main_effects": ["model", "domain"],
                        "interactions": [["model", "domain"]],
                        # The simulated cells differ by more than the default
                        # Normal(0, 0.3) interaction prior expects.
                        "prior_interaction_scale": 1.0,
                        "prior_main_effects_scale": 1.0,
                    },
                }
            ]
        },
    }
    case = run_processors(shuffled(rng, rows), config)
    # Effect coding splits the table of cell log-odds into a grand mean, each
    # factor's departures from it, and what is left over.
    grand = cell.mean()
    model_effects = cell.mean("domain") - grand
    domain_effects = cell.mean("model") - grand
    case.expect("intercept", float(grand))
    case.expect("model_effects", model_effects)
    case.expect("domain_effects", domain_effects)
    case.expect("model_domain_effects", cell - grand - model_effects - domain_effects)
    return case


def standardised_ordinal_pipeline(rng) -> Case:
    """A raw continuous predictor, standardised by the processor.

    The data are simulated from coefficients per raw unit of ``difficulty``.
    The model sees z-scores, so the truths it should find are those
    coefficients re-expressed for a z-scored predictor.
    """
    num_rows = 1500
    intercept, slope = 2.05, -0.35
    grader = {"zoe": -0.25, "adam": 0.15, "mia": 0.10}
    grader_slope = {"zoe": 0.15, "adam": -0.05, "mia": -0.10}
    cutpoints = np.array([-1.5, -0.4, 0.5, 1.6])

    names = rng.choice(list(grader), num_rows)
    difficulty = 5 + 2 * rng.standard_normal(num_rows)
    eta = np.array(
        [
            intercept + grader[name] + (slope + grader_slope[name]) * x
            for name, x in zip(names, difficulty)
        ]
    )
    latent = eta + rng.logistic(size=num_rows)
    data = pd.DataFrame(
        {
            "grader": names,
            "difficulty": difficulty,
            "score": (latent[:, None] > cutpoints[None, :]).sum(axis=1),
        }
    )
    config = {
        "data_process": {
            "processors": [
                {
                    "extract_features": {
                        "categorical_features": ["grader"],
                        "continuous_features": ["difficulty"],
                        "interactions": True,
                        "effect_coding_for_main_effects": True,
                        "standardise": True,
                    }
                },
                {"extract_observed_feature": {"feature_name": "score"}},
            ]
        },
        "model": {
            "models": [
                {
                    "name": "ordered_logistic_model",
                    "config": {
                        "main_effects": ["grader"],
                        "continuous_effects": ["difficulty"],
                        "interactions": [["difficulty", "grader"]],
                        "num_classes": 5,
                    },
                }
            ]
        },
    }
    case = run_processors(data, config)
    # With z = (x - mean) / sd:  slope * x = slope * mean + (slope * sd) * z.
    mean, sd = difficulty.mean(), difficulty.std()
    case.expect("difficulty_coef", slope * sd)
    case.expect(
        "difficulty_grader_effects",
        by_label(grader={name: value * sd for name, value in grader_slope.items()}),
    )
    case.expect(
        "grader_effects",
        by_label(
            grader={name: grader[name] + grader_slope[name] * mean for name in grader}
        ),
    )
    case.expect(
        "cutpoints - intercept",
        cutpoints - (intercept + slope * mean),
        lambda s: s["cutpoints"] - s["intercept"],
    )
    return case


def paired_comparison_pipeline(rng) -> Case:
    """Answers from three AI models on two benchmarks, task ids restarting in
    each benchmark, counted per item, against a chosen reference model."""
    reference, others = "mistral", ["claude", "zephyr"]
    baseline = {"squad": 0.3, "arc": -0.6}
    difference = xr.DataArray(
        [[-0.8, 0.5], [0.4, 1.0]],
        dims=["benchmark", "model_contrast"],
        coords={
            "benchmark": list(baseline),
            "model_contrast": [f"{name} - {reference}" for name in others],
        },
    )
    item_sigma = {"squad": 1.5, "arc": 0.8}
    rows = []
    for benchmark in baseline:
        for task in range(250):
            offset = item_sigma[benchmark] * rng.standard_normal()
            for name in [reference] + others:
                logit = baseline[benchmark] + offset
                if name != reference:
                    logit += float(
                        difference.sel(
                            benchmark=benchmark,
                            model_contrast=f"{name} - {reference}",
                        )
                    )
                for outcome in rng.random(2) < expit(logit):
                    rows.append(
                        {
                            "model": name,
                            "dataset": benchmark,
                            "task": task,
                            "score": int(outcome),
                        }
                    )
    config = {
        "data_process": {
            "processors": [
                {"map_columns": {"column_mapping": {"dataset": "benchmark"}}},
                {
                    "combine_columns": {
                        "new_column": "item",
                        "columns": ["benchmark", "task"],
                    }
                },
                {"groupby": {"groupby_columns": ["model", "benchmark", "item"]}},
                {
                    "extract_features": {
                        "categorical_features": ["model", "benchmark", "item"],
                        "continuous_features": ["n_total"],
                        "reference_categories": {"model": reference},
                    }
                },
                {"extract_observed_feature": {"feature_name": "n_correct"}},
            ]
        },
        "model": {
            "models": [
                {"name": "accuracy_comparison", "config": {"group_column": "benchmark"}}
            ]
        },
    }
    case = run_processors(shuffled(rng, rows), config)
    case.expect("baseline", by_label(benchmark=baseline))
    case.expect("difference", difference)
    case.expect("item_sigma", by_label(benchmark=item_sigma))
    return case


PIPELINE_CASES = [
    counted_groups_pipeline,
    reference_category_pipeline,
    effect_coded_pipeline,
    standardised_ordinal_pipeline,
    paired_comparison_pipeline,
]


# ---------------------------------------------------------------------------
# Fitting and checks
# ---------------------------------------------------------------------------


def posterior_draws(case: Case, seed: int) -> xr.Dataset:
    state = ModelAnalysisState(
        model=case.model,
        model_config=ModelConfig.from_dict({"fit": {**case.fit, "seed": seed}}),
        platform_config=PlatformConfig(chain_method="sequential"),
        features=case.features,
        coords=case.coords,
        dims=case.dims,
    )
    fit(state)
    return state.inference_data.posterior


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
    posterior = posterior_draws(case, seed)
    prior = prior_draws(case, posterior, seed)
    rhat = az.rhat(posterior)
    worst_rhat = max(float(rhat[name].max()) for name in rhat.data_vars)
    problems = []
    if not worst_rhat < MAX_RHAT:
        problems.append(f"chains disagree: largest R-hat is {worst_rhat:.3f}")
    for name, truth in case.truths.items():
        problems += check_truth(name, truth, posterior, prior)
    return problems


# R-hat of a value fixed by the coding (a reference level at zero) is 0 / 0.
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(
    "build", MODEL_CASES + PIPELINE_CASES, ids=lambda build: build.__name__
)
def test_recovers_parameters(build, seed):
    case = build(np.random.default_rng(seed))
    problems = recovery_problems(case, seed)
    assert not problems, "\n".join(problems)
