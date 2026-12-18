"""The checks reach the right verdict.

A check is only worth running if it fails when something is wrong. Each test
here fits a model to simulated data where the right verdict is known: a
healthy fit must pass, a broken sampler or a model that cannot explain its
data must fail, and model comparison must prefer the model the data came
from.

These tests fit models, so the module is marked ``slow``.
"""

from __future__ import annotations

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import pytest
from numpyro.infer import Predictive
from scipy.special import expit
from scipy.stats import binom

from hibayes.analysis_state import AnalysisState
from hibayes.check import (
    agreement_check,
    bfmi,
    divergences,
    ess_bulk,
    ess_tail,
    loo,
    posterior_predictive_plot,
    r_hat,
    waic,
)
from hibayes.communicate import summary_table
from hibayes.process import extract_features, extract_observed_feature
from hibayes.model.models import (
    accuracy_comparison,
    group_beta_binomial,
    two_level_group_binomial,
)

from .recovery_utils import TAIL, Case, fit_case

pytestmark = [
    pytest.mark.slow,
    # Custom test models have no story, and some fits here are bad on purpose.
    pytest.mark.filterwarnings("ignore"),
]


def fitted(model, features, seed: int = 0, tag: str | None = None, **fit):
    case = Case(model, features)
    case.fit.update(fit)
    if tag is not None:
        case.model_config = {"tag": tag}
    return fit_case(case, seed)


def verdict(check, state) -> str:
    return check(state)[1]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def repeated_attempts(rng, concentration: float | None, tasks: int = 40):
    """25 groups of ``tasks`` tasks, 10 attempts per task.

    With a ``concentration``, each task has its own success rate scattered
    around its group's (over-dispersed counts, the Beta-Binomial story).
    Without, every task in a group shares the group's rate (Binomial).
    """
    num_group, attempts = 25, 10
    effects = 0.2 + 0.7 * rng.standard_normal(num_group)
    group_index = np.repeat(np.arange(num_group), tasks)
    rate = expit(effects[group_index])
    if concentration is not None:
        rate = rng.beta(rate * concentration, (1 - rate) * concentration)
    return {
        "group_index": jnp.array(group_index),
        "num_group": num_group,
        "n_total": jnp.full(group_index.shape, attempts),
        "obs": jnp.array(rng.binomial(attempts, rate)),
    }


def paired_answers(rng, opposed: bool = False):
    """Two AI models answering the same 400 items once each.

    By default the models share each item's difficulty, as
    ``accuracy_comparison`` assumes. With ``opposed``, every item is easy for
    one model and hard for the other, which no shared difficulty can produce.
    """
    num_item = 400
    if opposed:
        favours_first = rng.random(num_item) < 0.5
        logits = np.where(favours_first, 2.5, -2.5)
        logits = np.stack([logits, -logits], axis=1)
    else:
        offset = 1.5 * rng.standard_normal(num_item)
        logits = np.stack([0.3 + offset, 0.3 - 0.8 + offset], axis=1)
    item, model = (index.ravel() for index in np.indices((num_item, 2)))
    return {
        "model_index": jnp.array(model),
        "num_model": 2,
        "item_index": jnp.array(item),
        "num_item": num_item,
        "obs": jnp.array(rng.binomial(1, expit(logits[item, model]))),
    }


# ---------------------------------------------------------------------------
# Sampling diagnostics
# ---------------------------------------------------------------------------


def two_separate_modes(features) -> None:
    """A posterior with two far-apart modes: chains settle in one and stay."""
    numpyro.sample(
        "x",
        dist.MixtureSameFamily(
            dist.Categorical(probs=jnp.array([0.5, 0.5])),
            dist.Normal(jnp.array([-10.0, 10.0]), 1.0),
        ),
    )


def funnel(features) -> None:
    """Neal's funnel: the scale of ``x`` varies over orders of magnitude, so
    no single step size works and the sampler diverges in the neck."""
    v = numpyro.sample("v", dist.Normal(0.0, 3.0))
    numpyro.sample("x", dist.Normal(0.0, jnp.exp(v / 2)).expand([9]))


class TestSamplingDiagnostics:
    def test_a_healthy_fit_passes_every_check(self):
        # Few trials per group. The built-in models sample group effects as
        # offsets from the overall mean, which mixes well when each group's
        # data are weak. With hundreds of trials per group it mixes slowly and
        # ess_bulk (rightly) fails at the default number of draws.
        state = fitted(
            two_level_group_binomial(),
            repeated_attempts(np.random.default_rng(0), concentration=None, tasks=2),
        )
        for check in (r_hat(), ess_bulk(), ess_tail(), divergences(), bfmi()):
            assert verdict(check, state) == "pass", check.__name__

    def test_r_hat_fails_when_chains_sit_in_different_modes(self):
        # Eight chains from scattered starts: some land in each mode.
        state = fitted(two_separate_modes, {}, chains=8, init_strategy="uniform")
        means = state.inference_data.posterior["x"].mean("draw").values
        assert (means > 5).any() and (means < -5).any(), "chains did not split"
        assert verdict(r_hat(), state) == "fail"

    def test_divergences_fails_on_a_funnel(self):
        state = fitted(funnel, {}, target_accept=0.8)
        assert verdict(divergences(), state) == "fail"
        assert state.diagnostic("divergences") > 0


# ---------------------------------------------------------------------------
# Posterior predictive checks
# ---------------------------------------------------------------------------


def spread_within_groups(counts: np.ndarray, group_index: np.ndarray) -> np.ndarray:
    """Variance of the counts within a group, averaged over groups.

    ``counts`` has rows on its last axis.
    """
    groups = np.unique(group_index)
    return np.mean([counts[..., group_index == g].var(axis=-1) for g in groups], axis=0)


def predictive_interval_of_spread(state):
    """Where the model's predictions put the within-group spread, and where
    the data put it. Read from the draws ``posterior_predictive_plot`` stores
    and plots."""
    assert verdict(posterior_predictive_plot(interactive=False), state) in (
        "pass",
        "NA",
    )
    group_index = np.asarray(state.features["group_index"])
    predicted = state.inference_data.posterior_predictive["obs"].values
    predicted = predicted.reshape(-1, predicted.shape[-1])
    lower, upper = np.quantile(
        spread_within_groups(predicted, group_index), [TAIL / 2, 1 - TAIL / 2]
    )
    observed = spread_within_groups(np.asarray(state.features["obs"]), group_index)
    return float(observed), float(lower), float(upper)


class TestPosteriorPredictive:
    """The predictive draws behind the plot show a misfit when there is one."""

    @pytest.fixture(scope="class")
    def over_dispersed(self):
        return repeated_attempts(np.random.default_rng(0), concentration=2.0)

    def test_binomial_cannot_reproduce_over_dispersed_counts(self, over_dispersed):
        state = fitted(two_level_group_binomial(), over_dispersed)
        observed, _, upper = predictive_interval_of_spread(state)
        assert observed > upper

    def test_beta_binomial_reproduces_them(self, over_dispersed):
        state = fitted(group_beta_binomial(), over_dispersed)
        observed, lower, upper = predictive_interval_of_spread(state)
        assert lower <= observed <= upper

    def test_binomial_reproduces_binomial_counts(self):
        state = fitted(
            two_level_group_binomial(),
            repeated_attempts(np.random.default_rng(0), concentration=None),
        )
        observed, lower, upper = predictive_interval_of_spread(state)
        assert lower <= observed <= upper


class TestAgreementCheck:
    def test_passes_when_models_share_item_difficulty(self):
        state = fitted(accuracy_comparison(), paired_answers(np.random.default_rng(0)))
        # A wide interval: with four shares checked at 95%, a correct model
        # fails about one time in five by chance.
        assert verdict(agreement_check(credible_mass=1 - TAIL), state) == "pass"

    def test_fails_when_items_favour_opposite_models(self):
        state = fitted(
            accuracy_comparison(),
            paired_answers(np.random.default_rng(0), opposed=True),
        )
        assert verdict(agreement_check(credible_mass=1 - TAIL), state) == "fail"
        table = state.diagnostic("agreement_check_table").set_index("pattern")
        # The models disagree far more often than the fitted model can produce.
        for pattern in ("only reference right", "only compared right"):
            assert table.loc[pattern, "observed"] > table.loc[pattern, "upper"]

    def test_not_applicable_without_an_item_term(self):
        state = fitted(
            accuracy_comparison(item_column=None),
            paired_answers(np.random.default_rng(0)),
        )
        assert verdict(agreement_check(), state) == "NA"


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------


def compared(models: dict, features) -> tuple[AnalysisState, pd.DataFrame]:
    """Fit each model to the same data, run the waic and loo checkers, and
    return the state with ArviZ's comparison of the fits."""
    state = AnalysisState(data=pd.DataFrame())
    for tag, model in models.items():
        fit = fitted(model, features, tag=tag)
        waic()(fit)
        loo()(fit)
        state.add_model(fit)
    table = az.compare({m.model_name: m.inference_data for m in state.models})
    return state, table


def lead(table: pd.DataFrame, winner: str, loser: str) -> float:
    """How far ahead ``winner`` is, in standard errors of the difference."""
    assert table.index[0] in (winner, loser)
    gap = table.loc[winner, "elpd_loo"] - table.loc[loser, "elpd_loo"]
    return gap / table["dse"].max()


class TestModelComparison:
    def test_over_dispersed_counts_prefer_the_beta_binomial(self):
        features = repeated_attempts(np.random.default_rng(0), concentration=2.0)
        state, table = compared(
            {"binomial": two_level_group_binomial(), "beta": group_beta_binomial()},
            features,
        )
        binomial, beta = "two_level_group_binomial_binomial", "group_beta_binomial_beta"
        assert lead(table, beta, binomial) > 4
        for criterion in ("elpd_waic", "elpd_loo"):
            assert state.get_best_model(criterion).model_name == beta

        # A communicator asked for the best model reports that one only.
        state, _ = summary_table(best_model=True)(state)
        assert f"model_{beta}_summary" in state.communicate
        assert f"model_{binomial}_summary" not in state.communicate

    def test_binomial_counts_do_not_favour_the_beta_binomial(self):
        features = repeated_attempts(np.random.default_rng(0), concentration=None)
        _, table = compared(
            {"binomial": two_level_group_binomial(), "beta": group_beta_binomial()},
            features,
        )
        # The Beta-Binomial contains the Binomial, so it can match it but
        # must not be clearly ahead.
        assert (
            lead(table, "group_beta_binomial_beta", "two_level_group_binomial_binomial")
            < 2
        )

    def test_shared_item_difficulty_prefers_the_paired_model(self):
        features = paired_answers(np.random.default_rng(0))
        state, table = compared(
            {
                "paired": accuracy_comparison(),
                "unpaired": accuracy_comparison(item_column=None),
            },
            features,
        )
        paired, unpaired = "accuracy_comparison_paired", "accuracy_comparison_unpaired"
        assert lead(table, paired, unpaired) > 4
        assert state.get_best_model().model_name == paired


class TestLooFlagsInfluentialPoints:
    @staticmethod
    def known_spread(features) -> None:
        mean = numpyro.sample("mean", dist.Normal(0.0, 10.0))
        numpyro.sample("obs", dist.Normal(mean, 1.0), obs=features["obs"])

    def test_passes_on_well_behaved_data(self):
        obs = jnp.array(np.random.default_rng(0).standard_normal(30))
        assert verdict(loo(), fitted(self.known_spread, {"obs": obs})) == "pass"

    def test_fails_when_one_point_dominates(self):
        obs = np.random.default_rng(0).standard_normal(30)
        obs[0] = 40.0
        state = fitted(self.known_spread, {"obs": jnp.array(obs)})
        assert verdict(loo(), state) == "fail"
        assert int(np.argmax(state.diagnostic("pareto_k").values)) == 0


# ---------------------------------------------------------------------------
# Held-out rows
# ---------------------------------------------------------------------------


class TestHeldOutPrediction:
    def test_held_out_counts_are_predicted_from_their_own_groups(self):
        """Fit on the training rows, predict the held-out rows from the
        features the split stored for them."""
        rng = np.random.default_rng(0)
        groups = [f"task-{code:02d}" for code in rng.permutation(40)]
        effects = dict(zip(groups, 0.2 + 1.0 * rng.standard_normal(len(groups))))
        table = pd.DataFrame(
            [
                {"group": group, "n_total": 30, "held_out": rng.random() < 1 / 3}
                for group in groups
                for _ in range(6)
            ]
        )
        table["n_correct"] = rng.binomial(30, expit(table["group"].map(effects)))
        table = table.sample(frac=1, random_state=0).reset_index(drop=True)

        state = AnalysisState(data=table)
        for step in (
            extract_features(
                categorical_features=["group"],
                continuous_features=["n_total"],
                test="held_out",
            ),
            extract_observed_feature(feature_name="n_correct", test="held_out"),
        ):
            state = step(state)

        fit = fitted(two_level_group_binomial(), state.features)
        posterior = fit.inference_data.posterior
        draws = {
            name: var.values.reshape((-1,) + var.shape[2:])
            for name, var in posterior.data_vars.items()
        }
        held_out = {**state.test_features, "obs": None}
        predicted = np.asarray(
            Predictive(fit.model, posterior_samples=draws)(
                jax.random.PRNGKey(0), held_out
            )["obs"]
        )
        actual = np.asarray(state.test_features["obs"])
        assert predicted.shape[1] == actual.size > 50

        lower, upper = np.quantile(predicted, [0.05, 0.95], axis=0)
        covered = int(((actual >= lower) & (actual <= upper)).sum())
        assert covered >= binom.ppf(TAIL, actual.size, 0.9)

        # Predictions follow each row's own group: much closer than
        # predicting every row from the overall rate.
        error = np.abs(predicted.mean(axis=0) - actual).mean()
        pooled = np.abs(np.asarray(state.features["obs"]).mean() - actual).mean()
        assert error < 0.6 * pooled
