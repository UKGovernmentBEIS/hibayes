"""Behaviour of the built-in models' defaults: priors, coding and validation."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pytest
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, Predictive

from hibayes.model.models import (
    group_beta_binomial,
    linear_group_binomial,
    ordered_logistic_model,
    two_level_group_binomial,
)
from hibayes.model.utils import _zero_sum_basis, ordered_logistic_log_probs


def _sites(model, features):
    trace = handlers.trace(handlers.seed(model, 0)).get_trace(features)
    return {
        name: site
        for name, site in trace.items()
        if site["type"] in ("sample", "deterministic")
    }


def _group_features(obs, n_total):
    n = len(obs)
    return {
        "obs": jnp.array(obs),
        "n_total": jnp.array(n_total),
        "group_index": jnp.arange(n),
        "num_group": n,
    }


class TestTwoLevelGroupBinomial:
    def test_default_samples_overall_mean_directly(self):
        sites = _sites(two_level_group_binomial(), _group_features([5, 7], [10, 10]))
        assert sites["overall_mean"]["type"] == "sample"
        assert not {"mu_overall", "sigma_overall", "z_overall"} & set(sites)

    def test_paper_level_is_restored_on_request(self):
        model = two_level_group_binomial(
            prior_sigma_group_scale=0.1, prior_sigma_overall_scale=0.5
        )
        sites = _sites(model, _group_features([5, 7], [10, 10]))
        assert {"mu_overall", "sigma_overall", "z_overall"} <= set(sites)
        assert sites["overall_mean"]["type"] == "deterministic"

    def test_default_group_spread_prior_is_half_normal_one(self):
        sites = _sites(two_level_group_binomial(), _group_features([5, 7], [10, 10]))
        assert float(sites["sigma_group"]["fn"].scale) == pytest.approx(1.0)

    def test_low_data_groups_are_not_pooled_to_one_value(self):
        """Six groups of 15 trials, observed from 20% to 93%.

        Under the paper's HalfNormal(0.1) every group is estimated near 60%.
        The default must leave the lowest and highest groups clearly apart.
        """
        obs, n_total = [3, 6, 9, 11, 14, 14], [15] * 6
        features = _group_features(obs, n_total)

        def fitted_rates(model):
            mcmc = MCMC(
                NUTS(model, target_accept_prob=0.95),
                num_warmup=500,
                num_samples=500,
                num_chains=1,
                progress_bar=False,
            )
            mcmc.run(jax.random.PRNGKey(0), features)
            effects = np.asarray(mcmc.get_samples()["group_effects"])
            return (1 / (1 + np.exp(-effects))).mean(axis=0)

        default = fitted_rates(two_level_group_binomial())
        assert default[0] < 0.40
        assert default[-1] > 0.80

        paper = fitted_rates(
            two_level_group_binomial(
                prior_sigma_group_scale=0.1, prior_sigma_overall_scale=0.5
            )
        )
        assert paper[-1] - paper[0] < 0.15  # the pooling the default avoids


class TestZeroSumCoding:
    @pytest.mark.parametrize("n", [2, 3, 6])
    def test_basis_sums_to_zero_with_equal_variance_per_level(self, n):
        basis = _zero_sum_basis(n)
        assert basis.shape == (n, n - 1)
        np.testing.assert_allclose(basis.sum(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(np.diag(basis @ basis.T), 1.0)

    def test_two_levels_are_plus_and_minus_the_free_value(self):
        np.testing.assert_allclose(_zero_sum_basis(2), [[1.0], [-1.0]])

    def test_main_effect_prior_is_the_same_for_every_level(self):
        model = linear_group_binomial(main_effects=["g"])
        features = {
            "obs": jnp.zeros(6, dtype=jnp.int32),
            "n_total": jnp.full(6, 10),
            "g_index": jnp.arange(6),
            "num_g": 6,
        }
        prior = Predictive(model, num_samples=20000)(jax.random.PRNGKey(0), features)
        effects = np.asarray(prior["g_effects"])
        np.testing.assert_allclose(effects.sum(axis=1), 0, atol=1e-4)
        # prior_main_effects_scale defaults to 0.5, for the last level too
        np.testing.assert_allclose(effects.std(axis=0), 0.5, rtol=0.05)

    def test_interaction_prior_is_the_same_for_every_cell(self):
        model = linear_group_binomial(
            main_effects=["a", "b"], interactions=[("a", "b")]
        )
        features = {
            "obs": jnp.zeros(1, dtype=jnp.int32),
            "n_total": jnp.full(1, 10),
            "a_index": jnp.zeros(1, dtype=jnp.int32),
            "num_a": 4,
            "b_index": jnp.zeros(1, dtype=jnp.int32),
            "num_b": 3,
        }
        prior = Predictive(model, num_samples=20000)(jax.random.PRNGKey(0), features)
        cells = np.asarray(prior["a_b_effects"])
        np.testing.assert_allclose(cells.sum(axis=1), 0, atol=1e-4)
        np.testing.assert_allclose(cells.sum(axis=2), 0, atol=1e-4)
        # prior_interaction_scale defaults to 0.3
        np.testing.assert_allclose(cells.std(axis=0), 0.3, rtol=0.05)


class TestOrderedLogisticDefaults:
    @pytest.mark.parametrize("scores", [[1, 2, 3, 4, 5], [-1, 0, 1], [0, 1, 7]])
    def test_scores_outside_the_rubric_raise(self, scores):
        model = ordered_logistic_model(num_classes=5)
        with pytest.raises(ValueError, match=r"0\.\.4"):
            _sites(model, {"obs": jnp.array(scores)})

    def test_fractional_scores_raise(self):
        model = ordered_logistic_model(num_classes=5)
        with pytest.raises(ValueError, match="whole numbers"):
            _sites(model, {"obs": jnp.array([0.0, 1.5, 3.0])})

    def test_scores_inside_the_rubric_are_accepted(self):
        model = ordered_logistic_model(num_classes=5)
        assert "obs" in _sites(model, {"obs": jnp.array([0, 2, 4])})

    def test_eleven_class_first_cutpoint_is_unchanged(self):
        sites = _sites(ordered_logistic_model(num_classes=11), {"obs": jnp.array([0])})
        assert float(sites["first_cutpoint"]["fn"].loc) == pytest.approx(-4.0)

    @pytest.mark.parametrize("num_classes", [3, 5, 7, 11])
    def test_default_prior_is_centred_for_any_number_of_classes(self, num_classes):
        """A fixed -4 first cutpoint put 73% of prior mass on the top of 5."""
        model = ordered_logistic_model(num_classes=num_classes)
        prior = Predictive(model, num_samples=4000)(
            jax.random.PRNGKey(0), {"obs": jnp.array([0])}
        )
        log_probs = jax.vmap(
            lambda eta, cuts: ordered_logistic_log_probs(jnp.atleast_1d(eta), cuts)
        )(prior["intercept"], prior["cutpoints"])
        probs = np.exp(np.asarray(log_probs))[:, 0, :].mean(axis=0)
        half = num_classes // 2
        lower, upper = probs[:half].sum(), probs[-half:].sum()
        assert abs(lower - upper) < 0.1

    def test_continuous_by_categorical_slopes_sum_to_zero(self):
        model = ordered_logistic_model(
            main_effects=["g"],
            continuous_effects=["x"],
            interactions=[("x", "g")],
            num_classes=5,
        )
        features = {
            "obs": jnp.array([0, 2, 4]),
            "x": jnp.array([0.1, -0.3, 1.2]),
            "g_index": jnp.array([0, 1, 2]),
            "num_g": 3,
        }
        sites = _sites(model, features)
        assert sites["x_g_effects_constrained"]["value"].shape == (2,)
        assert sites["x_g_effects"]["type"] == "deterministic"
        assert float(jnp.abs(sites["x_g_effects"]["value"].sum())) < 1e-5


class TestGroupBetaBinomial:
    def test_has_a_story_and_the_expected_sites(self):
        model = group_beta_binomial()
        assert model.story
        sites = _sites(model, _group_features([0, 10, 5], [10, 10, 10]))
        assert {"overall_mean", "sigma_group", "group_effects", "concentration"} <= set(
            sites
        )
        assert isinstance(sites["obs"]["fn"], numpyro.distributions.BetaBinomial)

    def test_low_concentration_piles_counts_at_the_extremes(self):
        """What the model is for: rows that all pass or all fail."""
        features = _group_features([0] * 200, [10] * 200)
        features["group_index"] = jnp.zeros(200, dtype=jnp.int32)
        features["num_group"] = 1
        features["obs"] = None

        def extreme_share(concentration):
            conditioned = handlers.condition(
                group_beta_binomial(),
                {
                    "overall_mean": jnp.array(0.0),
                    "sigma_group": jnp.array(0.1),
                    "z_group": jnp.zeros(1),
                    "concentration": jnp.array(concentration),
                },
            )
            draws = Predictive(conditioned, num_samples=20)(
                jax.random.PRNGKey(0), features
            )["obs"]
            draws = np.asarray(draws)
            return ((draws == 0) | (draws == 10)).mean()

        assert extreme_share(0.2) > 0.6
        assert extreme_share(200.0) < 0.05


class TestPriorScaleCheck:
    """prior_scale_check flags scale priors that fight or drown the data."""

    @staticmethod
    def _fit(model, obs, n_total):
        from hibayes.analysis_state import ModelAnalysisState
        from hibayes.model import ModelConfig, fit
        from hibayes.model.model_config import FitConfig
        from hibayes.platform import PlatformConfig

        state = ModelAnalysisState(
            model=model,
            model_config=ModelConfig(
                fit=FitConfig(samples=500, warmup=500, chains=2, progress_bar=False)
            ),
            features=_group_features(obs, n_total),
            platform_config=PlatformConfig(chain_method="sequential"),
        )
        fit(state)
        return state

    def test_conflict_when_data_want_more_spread_than_the_prior_allows(self):
        from hibayes.check import prior_scale_check

        # six very different groups, enough trials to push against HalfNormal(0.1)
        state = self._fit(
            two_level_group_binomial(prior_sigma_group_scale=0.1),
            [20, 40, 60, 75, 90, 95],
            [100] * 6,
        )
        state, result = prior_scale_check()(state)
        assert result == "fail"
        report = state.diagnostics["prior_scale_check"]["sigma_group"]
        assert report["posterior_median"] > report["prior_quantile"]

    def test_default_prior_passes_on_the_same_data(self):
        from hibayes.check import prior_scale_check

        state = self._fit(
            two_level_group_binomial(), [20, 40, 60, 75, 90, 95], [100] * 6
        )
        _, result = prior_scale_check()(state)
        assert result == "pass"

    def test_conflict_when_few_trials_cannot_overcome_a_tight_prior(self):
        """The low-data case: the posterior stays inside the prior's range but
        is pushed into its tail, so it ends up wider than the prior."""
        from hibayes.check import prior_scale_check

        state = self._fit(
            two_level_group_binomial(prior_sigma_group_scale=0.1),
            [3, 6, 9, 11, 14, 14],
            [15] * 6,
        )
        state, result = prior_scale_check()(state)
        assert result == "fail"
        assert state.diagnostics["prior_scale_check"]["sigma_group"]["sd_ratio"] > 1.2

    def test_prior_dominated_scale_fails_only_when_asked(self):
        from hibayes.check import prior_scale_check

        # two groups cannot say much about the spread between groups
        state = self._fit(two_level_group_binomial(), [7, 8], [10, 10])
        _, result = prior_scale_check(dominated_ratio=0.6)(state)
        assert result == "pass"
        _, result = prior_scale_check(dominated_ratio=0.6, fail_when_dominated=True)(
            state
        )
        assert result == "fail"

    def test_conflict_quantile_must_be_an_upper_quantile(self):
        from hibayes.check import prior_scale_check

        with pytest.raises(ValueError, match="conflict_quantile"):
            prior_scale_check(conflict_quantile=0.3)


class TestTwoLevelGroupNormal:
    """Continuous scores: the Normal counterpart of the two-level binomial."""

    @staticmethod
    def _features(scores, groups):
        return {
            "obs": jnp.array(scores, dtype=jnp.float32),
            "group_index": jnp.array(groups),
            "num_group": int(max(groups)) + 1,
        }

    def test_sites_and_story(self):
        from hibayes.model.models import two_level_group_normal

        sites = _sites(
            two_level_group_normal(), self._features([0.2, 0.4, 0.9, 0.7], [0, 0, 1, 1])
        )
        for name in ("overall_mean", "sigma_group", "z_group", "sigma_residual"):
            assert sites[name]["type"] == "sample"
        assert sites["group_effects"]["type"] == "deterministic"
        assert sites["obs"]["fn"].__class__.__name__ == "Normal"
        # no latent site may contain "obs": the package treats such names as data
        assert [name for name in sites if "obs" in name] == ["obs"]
        assert "continuous scores" in two_level_group_normal.story

    def test_recovers_group_means(self):
        from numpyro.infer import MCMC, NUTS

        from hibayes.model.models import two_level_group_normal

        rng = np.random.default_rng(0)
        means = np.array([0.2, 0.5, 0.6, 0.9])
        groups = np.repeat(np.arange(4), 40)
        scores = means[groups] + 0.1 * rng.standard_normal(groups.size)
        mcmc = MCMC(
            NUTS(two_level_group_normal()),
            num_warmup=500,
            num_samples=500,
            num_chains=1,
            progress_bar=False,
        )
        mcmc.run(jax.random.PRNGKey(0), self._features(scores, groups))
        samples = mcmc.get_samples()
        np.testing.assert_allclose(samples["group_effects"].mean(0), means, atol=0.06)
        assert abs(float(samples["sigma_residual"].mean()) - 0.1) < 0.03

    def test_prior_predictive_runs_without_observations(self):
        from numpyro.infer import Predictive

        from hibayes.model.models import two_level_group_normal

        features = self._features([0.0, 0.0, 0.0], [0, 1, 1])
        features["obs"] = None
        draws = Predictive(two_level_group_normal(), num_samples=10)(
            jax.random.PRNGKey(0), features
        )
        assert draws["obs"].shape == (10, 3)

    def test_warns_when_scores_are_off_the_default_prior_scale(self):
        from hibayes.model.models import two_level_group_normal

        features = self._features([10.0, 55.0, 80.0, 95.0], [0, 0, 1, 1])
        with pytest.warns(UserWarning, match="between 0 and 1"):
            _sites(two_level_group_normal(), features)

    def test_no_scale_warning_once_priors_are_set(self):
        import warnings

        from hibayes.model.models import two_level_group_normal

        features = self._features([10.0, 55.0, 80.0, 95.0], [0, 0, 1, 1])
        builder = two_level_group_normal(
            prior_overall_mean_loc=50.0,
            prior_overall_mean_scale=50.0,
            prior_sigma_group_scale=25.0,
            prior_sigma_residual_scale=50.0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _sites(builder, features)

    def test_warns_on_pass_fail_scores(self):
        from hibayes.model.models import two_level_group_normal

        with pytest.warns(UserWarning, match="two_level_group_binomial"):
            _sites(two_level_group_normal(), self._features([0, 1, 1, 0], [0, 0, 1, 1]))

    def test_rejects_missing_scores(self):
        from hibayes.model.models import two_level_group_normal

        with pytest.raises(ValueError, match="missing"):
            _sites(
                two_level_group_normal(),
                self._features([0.2, float("nan"), 0.4], [0, 1, 1]),
            )
