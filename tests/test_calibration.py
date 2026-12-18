"""Simulation-based calibration of built-in models.

Each round draws every parameter from a model's priors, simulates an outcome
from them, and fits the model to it. Over many rounds the rank of the true
value among the posterior draws is uniform if the posterior is right: neither
biased, nor too narrow, nor too wide. Hundreds of fits per model, so these
run only with ``--runcalibration``. The scoring itself is tested on every run.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from numpyro.infer import Predictive
from scipy.stats import binom, chisquare

from hibayes.analysis_state import ModelAnalysisState
from hibayes.model import ModelConfig, fit
from hibayes.model.models import (
    accuracy_comparison,
    linear_group_binomial,
    two_level_group_binomial,
)
from hibayes.platform import PlatformConfig

pytestmark = pytest.mark.filterwarnings("ignore")

# A calibrated model fails each test below with about this probability.
FALSE_ALARM = 0.001
MASS = 0.9
BINS = 10
FIT = {"samples": 500, "warmup": 500, "chains": 2, "progress_bar": False}


def simulate_and_refit(model, features: dict, num_sims: int, seed: int = 0):
    """One row per round and parameter element: whether the true value is in
    the central ``MASS`` interval, and its ``rank`` (the share of posterior
    draws below it)."""
    platform = PlatformConfig(chain_method="sequential")
    prior_features = {**features, "obs": None}
    truths = {
        name: np.asarray(value)
        for name, value in Predictive(model, num_samples=num_sims, parallel=False)(
            jax.random.PRNGKey(seed), prior_features
        ).items()
    }
    config = ModelConfig.from_dict({"fit": FIT})
    tail = (1 - MASS) / 2
    rows = []
    for sim in range(num_sims):
        simulated = truths["obs"][sim].astype(np.asarray(features["obs"]).dtype)
        state = ModelAnalysisState(
            model=model,
            model_config=replace(config, fit=config.fit.merged(seed=seed + sim)),
            platform_config=platform,
            features={**features, "obs": jnp.asarray(simulated)},
        )
        fit(state)
        posterior = state.inference_data.posterior
        for name in posterior.data_vars:
            if name not in truths:
                continue
            draws = posterior[name].values
            draws = draws.reshape(draws.shape[0] * draws.shape[1], -1)
            truth = truths[name][sim].reshape(-1)
            lower, upper = np.quantile(draws, [tail, 1 - tail], axis=0)
            # Elements the model holds fixed (a reference category) have
            # nothing to recover.
            free = truths[name].reshape(num_sims, -1).std(axis=0) > 0
            for element in np.flatnonzero(free):
                rows.append(
                    {
                        "sim": sim,
                        "variable": name,
                        "element": int(element),
                        "covered": bool(
                            lower[element] <= truth[element] <= upper[element]
                        ),
                        "rank": float((draws[:, element] < truth[element]).mean()),
                    }
                )
    return pd.DataFrame(rows)


def calibration_problems(simulations: pd.DataFrame) -> list[str]:
    """Why each parameter's ranks are not those of a calibrated posterior."""
    problems = []
    for variable, group in simulations.groupby("variable", sort=False):
        # Elements of one parameter share a round's data, so they are not
        # independent: score each round's average.
        per_sim = group.groupby("sim")[["covered", "rank"]].mean()
        num_sims = len(per_sim)
        coverage = per_sim["covered"].mean()
        if coverage < binom.ppf(FALSE_ALARM, num_sims, MASS) / num_sims:
            problems.append(
                f"{variable}: {MASS:.0%} intervals held the truth in only "
                f"{coverage:.0%} of rounds"
            )
        # A uniform rank has standard deviation 1 / sqrt(12).
        score = (per_sim["rank"].mean() - 0.5) * np.sqrt(12 * num_sims)
        if abs(score) > 3.29:
            problems.append(
                f"{variable}: estimates run " + ("low" if score > 0 else "high")
            )
        ranks = group.loc[group["element"] == group["element"].min(), "rank"]
        counts = np.histogram(ranks, bins=BINS, range=(0, 1))[0]
        p_value = chisquare(counts).pvalue
        if p_value < FALSE_ALARM:
            problems.append(
                f"{variable}: ranks are not uniform (p = {p_value:.1g}); "
                f"counts per tenth {counts.tolist()}"
            )
    return problems


# ---------------------------------------------------------------------------
# The scoring (no fits)
# ---------------------------------------------------------------------------


def rounds(ranks, covered=None, elements: int = 1) -> pd.DataFrame:
    ranks = np.asarray(ranks, dtype=float)
    if covered is None:
        covered = (ranks > 0.05) & (ranks < 0.95)
    frame = pd.DataFrame(
        {
            "sim": np.arange(len(ranks)),
            "variable": "theta",
            "covered": covered,
            "rank": ranks,
        }
    )
    return pd.concat([frame.assign(element=element) for element in range(elements)])


class TestScoring:
    def test_uniform_ranks_are_calibrated(self):
        assert calibration_problems(rounds(np.linspace(0.005, 0.995, 200))) == []

    @pytest.mark.parametrize(
        ("ranks", "direction"),
        [(np.linspace(0.6, 0.99, 200), "low"), (np.linspace(0.01, 0.4, 200), "high")],
    )
    def test_ranks_piled_at_one_end_mean_biased_estimates(self, ranks, direction):
        # Most draws below the truth: the estimate runs low.
        problems = calibration_problems(rounds(ranks, covered=True))
        assert f"theta: estimates run {direction}" in problems

    def test_posteriors_that_are_too_narrow_are_caught(self):
        # Ranks at both extremes: no bias, but the truth is always in a tail.
        problems = calibration_problems(rounds(np.tile([0.01, 0.99], 100)))
        assert any("held the truth in only 0%" in problem for problem in problems)
        assert any("not uniform" in problem for problem in problems)

    def test_posteriors_that_are_too_wide_are_caught(self):
        # Ranks bunched in the middle: every interval holds the truth.
        problems = calibration_problems(rounds(np.linspace(0.4, 0.6, 200)))
        assert any("not uniform" in problem for problem in problems)

    def test_elements_of_one_parameter_are_scored_per_round(self):
        """A vector whose elements all miss in the same few rounds is not
        mistaken for many independent misses."""
        ranks = np.linspace(0.005, 0.995, 200)
        assert calibration_problems(rounds(ranks, elements=30)) == []


# ---------------------------------------------------------------------------
# Built-in models
# ---------------------------------------------------------------------------


def groups(num_group: int = 12, n_total: int = 30) -> dict:
    return {
        "group_index": jnp.arange(num_group),
        "num_group": num_group,
        "n_total": jnp.full(num_group, n_total),
        "obs": jnp.full(num_group, n_total // 2),
    }


def crossed(num_group: int = 3, num_subgroup: int = 2, rows: int = 2) -> dict:
    g, s, _ = (index.ravel() for index in np.indices((num_group, num_subgroup, rows)))
    return {
        "group_index": jnp.array(g),
        "subgroup_index": jnp.array(s),
        "num_group": num_group,
        "num_subgroup": num_subgroup,
        "n_total": jnp.full(g.shape, 50),
        "obs": jnp.full(g.shape, 25),
    }


def answers(num_item: int = 40) -> dict:
    item, model = (index.ravel() for index in np.indices((num_item, 2)))
    return {
        "model_index": jnp.array(model),
        "num_model": 2,
        "item_index": jnp.array(item),
        "num_item": num_item,
        "obs": jnp.zeros(item.shape, dtype=jnp.int32),
    }


CALIBRATED = {
    "two_level_group_binomial": (two_level_group_binomial(), groups()),
    "linear_group_binomial": (
        linear_group_binomial(
            main_effects=["group", "subgroup"], interactions=[("group", "subgroup")]
        ),
        crossed(),
    ),
    "accuracy_comparison": (accuracy_comparison(), answers()),
}


@pytest.mark.calibration
@pytest.mark.parametrize("name", CALIBRATED)
def test_built_in_model_is_calibrated(name):
    model, features = CALIBRATED[name]
    problems = calibration_problems(simulate_and_refit(model, features, num_sims=200))
    assert not problems, "\n".join(problems)
