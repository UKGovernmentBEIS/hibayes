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

import itertools
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import expit

from hibayes.communicate import (
    binomial_estimands_table,
    comparison_summary,
    summary_table,
)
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

from .recovery_utils import (
    SEEDS,
    TAIL,
    Case,
    analysis_state_of,
    by_label,
    load_logs,
    recovery_problems,
    run_processors,
    scrambled_labels,
    shuffled,
    write_log,
)

pytestmark = pytest.mark.slow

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
    weights = np.bincount(idx, weights=totals)
    case.reports.append(
        estimands_report(estimand_truths(mu, sigma, expit(effects), weights))
    )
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
# Reports: what the communicate stage tells the user about a fit
# ---------------------------------------------------------------------------


def _row_names(name: str, value) -> list[str]:
    """The summary table's row for each element of a truth, in order."""
    if isinstance(value, xr.DataArray):
        labels = [list(value[dim].values) for dim in value.dims]
    else:
        labels = [range(size) for size in np.shape(value)]
    if not labels:
        return [name]
    return [
        f"{name}[{', '.join(str(part) for part in parts)}]"
        for parts in itertools.product(*labels)
    ]


def summary_table_report(case: Case):
    """Each truth's row of ``summary_table`` reports that quantity's posterior,
    and so a value near the truth."""

    def report(fitted) -> list:
        state, _ = summary_table(best_model=False, round_to=6)(
            analysis_state_of(fitted)
        )
        table = state.communicate_item(f"model_{fitted.model_name}_summary")
        posterior = fitted.inference_data.posterior
        problems = []
        for name, truth in case.truths.items():
            if callable(truth.quantity):
                continue
            draws = truth.draws(posterior)
            values = np.asarray(truth.value, dtype=float).ravel()
            for k, row in enumerate(_row_names(name, truth.value)):
                if row not in table.index:
                    problems.append(f"summary_table: no row '{row}'")
                    continue
                mean, sd = table.loc[row, "mean"], table.loc[row, "sd"]
                if abs(mean - draws[:, k].mean()) > 1e-4:
                    problems.append(
                        f"summary_table: row '{row}' reports mean {mean:.4f}, but "
                        f"the posterior mean of that quantity is "
                        f"{draws[:, k].mean():.4f}"
                    )
                if abs(mean - values[k]) > 5 * sd + 1e-9:
                    problems.append(
                        f"summary_table: row '{row}' reports {mean:.3f} "
                        f"(sd {sd:.3f}); the truth is {values[k]:.3f}"
                    )
        return problems

    return report


def estimand_truths(mu, sigma, rates, weights) -> dict[str, float]:
    """True value of each estimand, given every group's rate and trial count."""
    z = np.linspace(-10, 10, 200_001)
    density = np.exp(-z * z / 2)
    return {
        "median_group_probability": float(expit(mu)),
        "evaluated_group_mean_probability": float(rates.mean()),
        "evaluated_trial_mean_probability": float(
            (rates * weights).sum() / weights.sum()
        ),
        # The average rate over the whole population of groups.
        "population_mean_probability": float(
            (expit(mu + sigma * z) * density).sum() / density.sum()
        ),
    }


def estimands_report(truths: dict[str, float]):
    """``binomial_estimands_table`` reports probabilities that match the
    simulation's."""

    def report(fitted) -> list:
        state, _ = binomial_estimands_table(credible_interval=1 - TAIL)(
            analysis_state_of(fitted)
        )
        table = state.communicate_item(f"model_{fitted.model_name}_binomial_estimands")
        problems = []
        for estimand, truth in truths.items():
            lower, upper = table.loc[estimand, ["ci_lower", "ci_upper"]]
            if not lower <= truth <= upper:
                problems.append(
                    f"binomial_estimands_table: {estimand} reported as "
                    f"[{lower:.3f}, {upper:.3f}]; the truth is {truth:.3f}"
                )
            if upper - lower > 0.3:
                problems.append(
                    f"binomial_estimands_table: {estimand} interval "
                    f"[{lower:.3f}, {upper:.3f}] is too wide to test anything"
                )
        return problems

    return report


def comparison_report(accuracy: xr.DataArray, reference: str):
    """``comparison_summary`` reports each model's accuracy and its difference
    from the reference, per benchmark and averaged, matching the simulation.

    ``accuracy`` is the true accuracy by benchmark and model.
    """

    def report(fitted) -> list:
        state, _ = comparison_summary(credible_mass=1 - TAIL)(analysis_state_of(fitted))
        table = state.communicate_item("comparison_summary")
        lower = next(c for c in table.columns if c.endswith("lower"))
        upper = next(c for c in table.columns if c.endswith("upper"))
        problems = []
        groups = {str(b): accuracy.sel(benchmark=b) for b in accuracy.benchmark.values}
        groups["average over groups"] = accuracy.mean("benchmark")
        for group, truth in groups.items():
            for other in [m for m in accuracy.model.values if m != reference]:
                where = f"comparison_summary [{group}, {other} vs {reference}]"
                rows = table[
                    (table["group"] == group)
                    & (table["compared"] == other)
                    & (table["reference"] == reference)
                ]
                if len(rows) != 1:
                    problems.append(f"{where}: {len(rows)} rows, expected 1")
                    continue
                row = rows.iloc[0]
                true_ref = float(truth.sel(model=reference))
                true_other = float(truth.sel(model=other))
                difference = true_other - true_ref
                if not row[lower] <= difference <= row[upper]:
                    problems.append(
                        f"{where}: difference reported as [{row[lower]:.3f}, "
                        f"{row[upper]:.3f}]; the truth is {difference:.3f}"
                    )
                if row["interval width"] > 0.3:
                    problems.append(f"{where}: interval too wide to test anything")
                for column, true_value in [
                    ("accuracy reference", true_ref),
                    ("accuracy compared", true_other),
                ]:
                    if abs(row[column] - true_value) > 0.05:
                        problems.append(
                            f"{where}: {column} reported as {row[column]:.3f}; "
                            f"the truth is {true_value:.3f}"
                        )
                if abs(difference) > 0.1:
                    said = row["P(compared better)"]
                    probability = float(said.lstrip("<> "))
                    if (probability > 0.5) != (difference > 0):
                        problems.append(
                            f"{where}: P(compared better) reported as {said}; "
                            f"the true difference is {difference:+.3f}"
                        )
        return problems

    return report


# ---------------------------------------------------------------------------
# Pipeline cases: raw table -> processors -> model, truths looked up by label
# ---------------------------------------------------------------------------


def counted_groups_pipeline(rng) -> Case:
    """One row per trial -> groupby counts -> two_level_group_binomial."""
    mu, sigma = 0.5, 0.8
    tasks = scrambled_labels(rng, "task", 60)
    effects = dict(zip(tasks, mu + sigma * rng.standard_normal(len(tasks))))
    # Tasks differ in how many trials they have.
    trials = {task: int(rng.integers(100, 300)) for task in tasks}
    rows = [
        {"task": task, "correct": int(outcome)}
        for task, effect in effects.items()
        for outcome in rng.random(trials[task]) < expit(effect)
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

    rates = expit(np.array(list(effects.values())))
    weights = np.array([trials[task] for task in effects], dtype=float)
    case.reports.append(estimands_report(estimand_truths(mu, sigma, rates, weights)))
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
    # Each model's chance of a correct answer, per benchmark and item.
    chance = xr.DataArray(
        np.zeros((len(baseline), 3, 250)),
        dims=["benchmark", "model", "task"],
        coords={"benchmark": list(baseline), "model": [reference] + others},
    )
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
                chance.loc[
                    {"benchmark": benchmark, "model": name, "task": task}
                ] = expit(logit)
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
    case.reports.append(comparison_report(chance.mean("task"), reference))
    return case


def eval_logs_pipeline(rng) -> Case:
    """Inspect eval logs on disk -> load stage -> processors -> model.

    Two AI models answer the same items twice. Scores are written as Inspect
    writes them ("C" and "I"), one log per AI model.
    """
    baseline, difference, item_sigma = 0.4, 0.7, 1.2
    reference, other = "zeta-1", "alpha-2"
    items = scrambled_labels(rng, "q", 300)
    offsets = item_sigma * rng.standard_normal(len(items))
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for provider, name, shift in [
            ("openai", reference, 0.0),
            ("anthropic", other, difference),
        ]:
            answers = [
                (
                    item,
                    epoch,
                    "C" if rng.random() < expit(baseline + shift + offset) else "I",
                )
                for item, offset in zip(items, offsets)
                for epoch in (1, 2)
            ]
            paths.append(Path(folder) / f"{name}.eval")
            write_log(paths[-1], f"{provider}/{name}", "bench", answers)
        data = load_logs(paths)
    config = {
        "data_process": {
            "processors": [
                {"map_columns": {"column_mapping": {"task": "item"}}},
                {
                    "extract_features": {
                        "categorical_features": ["model", "item"],
                        "reference_categories": {"model": reference},
                    }
                },
                {"extract_observed_feature": {"feature_name": "score"}},
            ]
        },
        "model": {"models": [{"name": "accuracy_comparison"}]},
    }
    case = run_processors(data, config)
    case.expect("baseline", baseline)
    case.expect(
        "difference", by_label(model_contrast={f"{other} - {reference}": difference})
    )
    case.expect("item_sigma", item_sigma)
    return case


PIPELINE_CASES = [
    counted_groups_pipeline,
    reference_category_pipeline,
    effect_coded_pipeline,
    standardised_ordinal_pipeline,
    paired_comparison_pipeline,
    eval_logs_pipeline,
]


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(
    "build", MODEL_CASES + PIPELINE_CASES, ids=lambda build: build.__name__
)
def test_recovers_parameters(build, seed):
    case = build(np.random.default_rng(seed))
    case.reports.append(summary_table_report(case))
    problems = recovery_problems(case, seed)
    assert not problems, "\n".join(problems)
