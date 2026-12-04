"""Tests for the advisory memory preflight (hibayes.model.memory)."""

from __future__ import annotations

import dataclasses
import logging
import subprocess
import sys
from unittest.mock import MagicMock, patch

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer import HMC, MCMC, NUTS

from hibayes.analysis_state import AnalysisState, ModelAnalysisState
from hibayes.model import ModelConfig, fit, memory
from hibayes.model.memory import (
    MemoryEstimate,
    MemoryStats,
    ModelShapes,
    PoolStats,
    estimate_fit_memory,
    get_memory_stats,
    report_fit_memory,
    trace_model_shapes,
)
from hibayes.model.models import accuracy_comparison, two_level_group_binomial
from hibayes.platform import PlatformConfig
from hibayes.ui import ModellingDisplay
from hibayes.utils import file_logging

GIB = 1024**3
EXTRA = ("potential_energy", "energy")
F4 = np.dtype("float32")

# One site of each interesting kind: scalar, vector, matrix, a simplex and a
# correlation factor (unconstrained size differs), and a deterministic.
N_OBS, N_GROUP = 30, 7


def toy_model(features):
    mu = numpyro.sample("mu", dist.Normal(0, 1))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1))
    z = numpyro.sample("z", dist.Normal(0, 1).expand([features["num_group"]]))
    numpyro.sample("beta", dist.Normal(0, 1).expand([3, 5]))
    numpyro.sample("w", dist.Dirichlet(jnp.ones(4)))
    numpyro.sample("L", dist.LKJCholesky(3))
    effects = numpyro.deterministic("effects", mu + sigma * z)
    numpyro.sample(
        "obs",
        dist.Binomial(
            total_count=features["n_total"], logits=effects[features["group_index"]]
        ),
        obs=features["obs"],
    )


def toy_features():
    return {
        "num_group": N_GROUP,
        "group_index": jnp.arange(N_OBS) % N_GROUP,
        "n_total": jnp.full(N_OBS, 10),
        "obs": jnp.arange(N_OBS) % 10,
    }


# Per-draw payloads of the toy model, in float32 elements.
POSTERIOR_ELEMENTS = 1 + 1 + 7 + 15 + 4 + 9 + 7  # constrained sites + deterministic
LATENT_DIM = 1 + 1 + 7 + 15 + 3 + 3  # simplex 4 -> 3, 3x3 Cholesky factor -> 3
DIAG_DRAW = 1 + 4 + 4  # diverging (bool), potential_energy, energy
SCALARS = 9 * 4 + 5 * 4 + 1 + 16  # HMCState/HMCAdaptState scalars in float32 mode


def shapes_of(posterior=7, latent=7, loglik=N_OBS, dtype=F4) -> ModelShapes:
    """Hand-made shapes: one vector site of each kind."""
    return ModelShapes(
        posterior={"x": ((posterior,), dtype)},
        unconstrained={"x": ((latent,), dtype)},
        log_likelihood={"obs": ((loglik,), dtype)} if loglik else {},
    )


def make_mcmc(model=toy_model, chains=1, method="sequential", samples=20, **kernel):
    return MCMC(
        NUTS(model, **kernel),
        num_warmup=10,
        num_samples=samples,
        num_chains=chains,
        chain_method=method,
        progress_bar=False,
    )


def estimate(mcmc=None, shapes=None, args=None, **kw) -> MemoryEstimate:
    mcmc = mcmc or make_mcmc()
    shapes = shapes or trace_model_shapes(toy_model, (toy_features(),))
    return estimate_fit_memory(
        mcmc, (toy_features(),) if args is None else args, EXTRA, shapes=shapes, **kw
    )


def nbytes(tree) -> int:
    return sum(leaf.nbytes for leaf in jax.tree.leaves(tree))


@pytest.fixture
def host_stats(monkeypatch):
    """Pretend the machine has the given available RAM."""

    def set_available(available: int, total: int = 32 * GIB):
        vm = MagicMock(total=total, used=total - available, available=available)
        monkeypatch.setattr("psutil.virtual_memory", lambda: vm)

    return set_available


@pytest.fixture
def as_gpu(monkeypatch):
    """Make the estimator believe the fit runs on the given JAX GPU devices."""

    def set_devices(ids):
        monkeypatch.setattr(
            memory, "_backend_and_devices", lambda method, chains: ("gpu", list(ids))
        )

    return set_devices


# --------------------------------------------------------------------------- #
# model shapes
# --------------------------------------------------------------------------- #


class TestTraceModelShapes:
    def test_posterior_includes_vector_matrix_and_deterministic_sites(self):
        shapes = trace_model_shapes(toy_model, (toy_features(),))
        assert {k: v[0] for k, v in shapes.posterior.items()} == {
            "mu": (),
            "sigma": (),
            "z": (7,),
            "beta": (3, 5),
            "w": (4,),
            "L": (3, 3),
            "effects": (7,),
        }
        assert "obs" not in shapes.posterior

    def test_unconstrained_dimensions_differ_from_constrained(self):
        shapes = trace_model_shapes(toy_model, (toy_features(),))
        assert shapes.unconstrained["w"][0] == (3,)  # simplex of 4
        assert shapes.unconstrained["L"][0] == (3,)  # 3x3 correlation factor
        assert shapes.unconstrained["beta"][0] == (3, 5)
        assert "effects" not in shapes.unconstrained

    def test_log_likelihood_is_reduced_over_event_dimensions(self):
        def model(y):
            loc = numpyro.sample("loc", dist.Normal(0, 1).expand([3]))
            numpyro.sample("y", dist.Normal(loc, 1).to_event(1), obs=y)

        shapes = trace_model_shapes(model, (jnp.zeros((11, 3)),))
        assert shapes.log_likelihood == {"y": ((11,), F4)}

    def test_dtypes_follow_jax_precision(self):
        assert trace_model_shapes(toy_model, (toy_features(),)).posterior["z"][1] == F4
        with jax.enable_x64():
            shapes = trace_model_shapes(toy_model, (toy_features(),))
            est = estimate(shapes=shapes)
        assert shapes.posterior["z"][1] == np.dtype("float64")
        assert shapes.log_likelihood["obs"][1] == np.dtype("float64")
        assert est.components["Posterior and collection"] == 20 * POSTERIOR_ELEMENTS * 8

    def test_array_arguments_are_abstract_and_nothing_is_sampled(self):
        seen = {}

        def model(x):
            seen["x"] = x
            seen["loc"] = numpyro.sample("loc", dist.Normal(0, 1))
            numpyro.sample("y", dist.Normal(loc=seen["loc"] * x, scale=1), obs=x)

        trace_model_shapes(model, (np.ones(5),))
        assert isinstance(seen["x"], jax.core.Tracer)
        assert isinstance(seen["loc"], jax.core.Tracer)

    def test_model_needing_concrete_values_is_retraced_with_abstract_key(self):
        calls = []

        def model(idx):
            calls.append(idx)
            n = int(np.asarray(idx).max()) + 1  # needs values, like accuracy_comparison
            loc = numpyro.sample("loc", dist.Normal(0, 1).expand([n]))
            assert isinstance(loc, jax.core.Tracer)
            numpyro.sample("y", dist.Normal(loc[idx], 1), obs=jnp.zeros(6))

        shapes = trace_model_shapes(model, (jnp.arange(6) % 3,))
        assert shapes.posterior["loc"][0] == (3,)
        assert len(calls) == 2

    def test_does_not_consume_global_rng_state(self):
        np.random.seed(0)
        expected = np.random.RandomState(0).rand()
        trace_model_shapes(toy_model, (toy_features(),))
        assert np.random.rand() == expected


# --------------------------------------------------------------------------- #
# estimate arithmetic
# --------------------------------------------------------------------------- #


class TestPosteriorAndDiagnostics:
    def test_posterior_counts_elements_not_parameter_names(self):
        est = estimate(make_mcmc(chains=3, samples=20))
        assert est.components["Posterior and collection"] == (
            3 * 20 * POSTERIOR_ELEMENTS * 4
        )
        assert est.components["Sampling diagnostics"] == 3 * 20 * DIAG_DRAW

    def test_retained_draws_respect_thinning_and_exclude_warmup(self):
        mcmc = MCMC(NUTS(toy_model), num_warmup=1000, num_samples=25, thinning=4)
        est = estimate(mcmc)
        assert est.draws == 6
        assert est.components["Posterior and collection"] == 6 * POSTERIOR_ELEMENTS * 4

    def test_non_scalar_and_excluded_extra_fields(self):
        mcmc = make_mcmc()
        shapes = trace_model_shapes(toy_model, (toy_features(),))
        est = estimate_fit_memory(
            mcmc,
            (toy_features(),),
            ("z", "z.beta", "adapt_state.inverse_mass_matrix", "~z.effects", "nope"),
            shapes=shapes,
        )
        # diverging + unconstrained beta + diagonal metric; "z" is the sample field
        assert est.components["Sampling diagnostics"] == 20 * (
            1 + 15 * 4 + LATENT_DIM * 4
        )
        assert est.components["Posterior and collection"] == (
            20 * (POSTERIOR_ELEMENTS - 7) * 4
        )
        assert est.unavailable == ("diagnostic field 'nope'",)


class TestMassMatrixAndSamplerState:
    latent = {"a": ((3,), F4), "b": ((2, 2), F4), "c": ((5,), F4)}

    def test_diagonal_dense_and_block_metric_elements(self):
        assert memory._metric_elements(False, self.latent) == 12
        assert memory._metric_elements(True, self.latent) == 144
        assert memory._metric_elements([("a", "b")], self.latent) == 7**2 + 5
        assert memory._metric_elements([("a",), "b"], self.latent) == 9 + 16 + 5
        assert memory._metric_elements([], self.latent) == 12

    @pytest.mark.parametrize("dense, metric", [(False, 10), (True, 100)])
    def test_adaptation_holds_four_metric_arrays_and_a_mean(self, dense, metric):
        est = estimate(make_mcmc(dense_mass=dense), shapes_of(latent=10))
        assert est.components["Mass matrix and adaptation"] == (4 * metric + 10) * 4

    def test_sampler_state_and_tree_checkpoints(self):
        est = estimate(make_mcmc(max_tree_depth=6), shapes_of(latent=10))
        assert est.components["Sampler state"] == 3 * 10 * 4 + SCALARS
        # two (depth, D) checkpoint arrays, two TreeInfo (9 fields), one leaf (3)
        assert est.components["Trajectory buffers (NUTS tree / integrator)"] == (
            (2 * 6 + 2 * 9 + 3) * 10 * 4
        )

    def test_tree_buffers_use_the_larger_of_warmup_and_sampling_depth(self):
        est = estimate(make_mcmc(max_tree_depth=(4, 8)), shapes_of(latent=10))
        assert est.components["Trajectory buffers (NUTS tree / integrator)"] == (
            (2 * 8 + 21) * 10 * 4
        )

    def test_hmc_has_an_integrator_state_instead_of_a_tree(self):
        mcmc = MCMC(HMC(toy_model), num_warmup=5, num_samples=20)
        est = estimate(mcmc, shapes_of(latent=10))
        assert (
            est.components["Trajectory buffers (NUTS tree / integrator)"] == 3 * 10 * 4
        )
        assert est.components["Sampler state"] == 3 * 10 * 4 + SCALARS + 4


class TestLogLikelihood:
    def test_one_value_per_modelled_observation(self):
        est = estimate(make_mcmc(chains=2), log_likelihood=True)
        assert est.components["Log likelihood"] == 2 * 20 * N_OBS * 4

    def test_follows_arviz_setting_and_disabled_drops_the_flat_copy(self):
        on = estimate()
        with az.rc_context({"data.log_likelihood": False}):
            off = estimate()
        assert on.components["Log likelihood"] == 20 * N_OBS * 4
        assert off.components["Log likelihood"] == 0
        collection = 20 * (POSTERIOR_ELEMENTS * 4 + DIAG_DRAW)
        assert on.pools["host"]["conversion"] - off.pools["host"]["conversion"] == (
            collection + 20 * N_OBS * 4  # the flattened copy and the log likelihood
        )


class TestPhasesAndChainMethods:
    """K = collection per chain, W = working state per chain, R = retained state."""

    S, P, D = 20, 7, 7
    K = S * (P * 4 + DIAG_DRAW)
    LOGLIK = S * N_OBS * 4
    ADAPT = (4 * D + D) * 4
    R = 2 * D * 4 + SCALARS + ADAPT
    W = 3 * D * 4 + SCALARS + ADAPT + (2 * 10 + 21) * D * 4
    DIAG = S * DIAG_DRAW
    LARGEST = S * P * 4  # one array, all draws of one chain

    def phases(self, chains, method):
        return estimate(make_mcmc(chains=chains, method=method), shapes_of()).pools[
            "host"
        ]

    def test_single_chain(self):
        K, W, R = self.K, self.W, self.R
        assert self.phases(1, "sequential") == {
            "warmup": K + W,
            "sampling": K + W,
            "finalisation": 2 * K + R,  # chain axis added by a copy
            "conversion": 2 * K + R + self.DIAG + self.LOGLIK,
        }

    def test_sequential_chains_keep_results_but_run_one_at_a_time(self):
        K, W, R = self.K, self.W, self.R
        phases = self.phases(3, "sequential")
        assert phases["sampling"] == 3 * K + W + 2 * R
        assert phases["finalisation"] == 6 * K + 6 * R + 3 * self.LARGEST
        assert phases["conversion"] == 6 * K + 3 * R + 3 * (self.DIAG + self.LOGLIK)

    def test_vectorized_chains_multiply_working_state(self):
        K, W, R = self.K, self.W, self.R
        phases = self.phases(3, "vectorized")
        assert phases["sampling"] == 3 * K + 3 * W
        assert phases["finalisation"] == 6 * K + 3 * R

    def test_parallel_cpu_chains_share_host_ram_and_are_gathered(self):
        mcmc = make_mcmc(chains=3)
        mcmc.chain_method = "parallel"  # as with one host device per chain
        K, W, R = self.K, self.W, self.R
        est = estimate(mcmc, shapes_of())
        phases = est.pools["host"]
        inputs = 2 * 3 * N_OBS * 4  # three int32 inputs replicated to two more devices
        assert phases["sampling"] == 3 * K + 3 * W + inputs
        assert phases["finalisation"] == 3 * K + 3 * R + inputs  # no stacking copy
        host_copy = 3 * self.S * self.P * 4 + 3 * self.DIAG
        assert phases["conversion"] == (
            3 * K
            + 3 * R
            + inputs  # sharded results
            + 3 * (self.DIAG + self.LOGLIK)
            + 2 * 3 * K  # transient: shards copied to one device, then joined
            + 3 * K  # flattened copy
            + host_copy
        )
        assert any("gathered" in a for a in est.assumptions)

    def test_peak_is_the_largest_phase_not_the_sum_of_components(self):
        est = estimate(make_mcmc(chains=3), shapes_of())
        size, phase = est.peak("host")
        assert size == max(est.pools["host"].values())
        assert phase == "conversion"
        assert size < sum(est.components.values())
        with az.rc_context({"data.log_likelihood": False}):
            assert estimate(make_mcmc(chains=3), shapes_of()).peak("host")[1] == (
                "finalisation"
            )
        # sampling-only working state is not part of the conversion phase
        held = 3 * self.K + 3 * self.R
        assert est.pools["host"]["conversion"] - held == (
            3 * self.K + 3 * (self.DIAG + self.LOGLIK)
        )

    def test_retained_results_are_a_subset_of_the_conversion_phase(self):
        est = estimate(make_mcmc(chains=3), shapes_of())
        assert est.retained["host"] == 3 * self.K + 3 * self.LOGLIK
        assert est.retained["host"] < est.pools["host"]["conversion"]


class TestInputs:
    def test_arrays_already_on_the_device_are_not_counted(self):
        assert estimate().components["Input copies"] == 0

    def test_numpy_arrays_need_one_device_copy_counted_once_per_buffer(self):
        x = np.zeros(1000, dtype=np.float64)  # becomes float32 on the device
        features = {**toy_features(), "x": x, "x_again": x, "label": "ignored"}
        est = estimate(args=(features,))
        assert est.components["Input copies"] == 1000 * 4
        assert est.pools["host"]["warmup"] - estimate().pools["host"]["warmup"] == 4000

    def test_inputs_are_replicated_to_parallel_gpus(self, as_gpu):
        as_gpu([0, 1])
        mcmc = make_mcmc(chains=2)
        mcmc.chain_method = "parallel"
        est = estimate(mcmc, shapes_of())
        inputs = 3 * N_OBS * 4
        assert est.components["Input copies"] == inputs
        assert est.pools["gpu:1"]["warmup"] - est.pools["gpu:0"]["warmup"] == inputs


class TestGpuPools:
    S, P = 20, 7
    K = S * (P * 4 + DIAG_DRAW)

    def test_host_and_device_requirements_are_separate(self, as_gpu):
        as_gpu([0])
        est = estimate(make_mcmc(chains=2, method="vectorized"), shapes_of())
        assert set(est.pools) == {"host", "gpu:0"}
        host_copy = 2 * self.S * (self.P * 4 + DIAG_DRAW + N_OBS * 4)
        assert est.pools["host"] == {
            "warmup": 0,
            "sampling": 0,
            "finalisation": 0,
            "conversion": host_copy,
        }
        assert est.retained == {"host": host_copy, "gpu:0": 2 * self.K}
        assert est.peak("gpu:0")[0] > 4 * self.K

    def test_parallel_devices_are_never_pooled(self, as_gpu):
        one_chain = estimate(make_mcmc(chains=1), shapes_of()).pools["host"]["sampling"]
        as_gpu([3, 5])
        mcmc = make_mcmc(chains=2)
        mcmc.chain_method = "parallel"
        est = estimate(mcmc, shapes_of())
        assert set(est.pools) == {"host", "gpu:3", "gpu:5"}
        # one chain per device while sampling; only the first gathers results
        assert est.pools["gpu:3"]["sampling"] == one_chain
        assert est.pools["gpu:3"]["conversion"] > est.pools["gpu:5"]["conversion"]

    def test_cpu_fit_has_no_gpu_pool(self):
        est = estimate()
        assert est.backend == "cpu"
        assert set(est.pools) == {"host"}


class TestCompiledAnalysis:
    """Always on: XLA's memory_analysis() of the model gradient (compiles)."""

    def without_analysis(self, monkeypatch, mcmc, features):
        with monkeypatch.context() as m:
            m.setattr(
                memory, "compiled_memory_analysis", MagicMock(side_effect=RuntimeError)
            )
            return estimate_fit_memory(mcmc, (features,), EXTRA)

    def test_adds_compiler_reported_temporaries_to_working_memory(self, monkeypatch):
        model, features = two_level_group_binomial(), toy_features()
        mcmc = make_mcmc(model, chains=2, method="vectorized")
        plain = self.without_analysis(monkeypatch, mcmc, features)
        compiled = estimate_fit_memory(mcmc, (features,), EXTRA)
        temp = compiled.components[memory.COMPILED_TEMPORARIES]
        assert temp > 0 and temp % 2 == 0  # one evaluation per concurrent chain
        assert memory.COMPILED_TEMPORARIES not in plain.components
        for phase in ("warmup", "sampling"):
            assert compiled.pools["host"][phase] - plain.pools["host"][phase] == temp
        assert compiled.pools["host"]["conversion"] == plain.pools["host"]["conversion"]
        assert mcmc.last_state is None and mcmc.sampler._sample_fn is None

    def test_failure_is_reported_and_the_shape_estimate_kept(self, monkeypatch):
        model, features = two_level_group_binomial(), toy_features()
        mcmc = make_mcmc(model)
        est = self.without_analysis(monkeypatch, mcmc, features)
        assert est.peak("host") is not None
        assert est.unavailable == ("model and gradient temporaries (RuntimeError)",)
        _, report, _ = render(
            est, MemoryStats(host=PoolStats(8 * GIB, 4 * GIB, 4 * GIB))
        )
        assert "Unavailable: model and gradient temporaries (RuntimeError)" in report

    def test_the_preflight_uses_the_analysis(self, monkeypatch, caplog):
        analysis = MagicMock(return_value={"temp": 3 * GIB})
        monkeypatch.setattr(memory, "compiled_memory_analysis", analysis)
        with caplog.at_level("DEBUG"):
            report_fit_memory(
                make_mcmc(two_level_group_binomial()), (toy_features(),), EXTRA
            )
        analysis.assert_called_once()
        assert f"{memory.COMPILED_TEMPORARIES}: 3.0 GiB" in caplog.text
        assert "Unavailable" not in caplog.text

    def test_custom_models_are_analysed_too(self):
        est = estimate_fit_memory(make_mcmc(chains=2), (toy_features(),), EXTRA)
        assert est.components[memory.COMPILED_TEMPORARIES] > 0

    def test_data_is_an_input_of_the_compiled_function_not_a_constant(self):
        seen = []

        def model(x):
            seen.append(x)
            loc = numpyro.sample("loc", dist.Normal(0, 1))
            numpyro.sample("y", dist.Normal(loc, 1), obs=x)

        x = np.ones(1000, dtype=np.float32)
        shapes = trace_model_shapes(model, (x,))
        seen.clear()
        stats = memory.compiled_memory_analysis(model, (x,), shapes)
        assert seen and all(isinstance(v, jax.core.Tracer) for v in seen)
        assert stats["argument"] >= x.nbytes  # the compiler counts it as an argument

    def test_model_needing_concrete_values_is_compiled_with_its_data_closed_over(self):
        seen = []

        def model(idx):
            seen.append(idx)
            n = int(np.asarray(idx).max()) + 1  # needs values, like accuracy_comparison
            loc = numpyro.sample("loc", dist.Normal(0, 1).expand([n]))
            numpyro.sample("y", dist.Normal(loc[idx], 1), obs=jnp.zeros(6))

        idx = jnp.arange(6) % 3
        shapes = trace_model_shapes(model, (idx,))
        assert not shapes.abstract_data
        seen.clear()
        assert memory.compiled_memory_analysis(model, (idx,), shapes)["temp"] > 0
        # No abstract attempt: JAX never frees the constants of a failed trace.
        assert seen and not any(isinstance(v, jax.core.Tracer) for v in seen)

        # Shapes that do not record it: abstract data is tried, then closed over.
        seen.clear()
        unknown = dataclasses.replace(shapes, abstract_data=True)
        assert memory.compiled_memory_analysis(model, (idx,), unknown)["temp"] > 0
        assert isinstance(seen[0], jax.core.Tracer)
        assert not isinstance(seen[-1], jax.core.Tracer)

    def test_compile_memory_is_not_a_multiple_of_the_data(self):
        """Peak RSS growth of the compile step, in a fresh process so that the
        high-water mark is this test's own. With the data embedded as constants
        the growth at 10M rows was about five times the data; with abstract
        data it is under one times (tracing and compiling still allocate a few
        data-shaped buffers), so the bound of twice the data separates the two.
        """
        script = """
import resource

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from hibayes.model import memory


def model(features):
    mu = numpyro.sample("mu", dist.Normal(0, 1))
    z = numpyro.sample("z", dist.Normal(0, 1).expand([50]))
    logits = mu + z[features["group_index"]]
    numpyro.sample("obs", dist.Bernoulli(logits=logits), obs=features["obs"])


def growth(rows):
    features = {"group_index": jnp.arange(rows) % 50, "obs": jnp.arange(rows) % 2}
    data = sum(v.nbytes for v in features.values())
    shapes = memory.trace_model_shapes(model, (features,))
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory.compiled_memory_analysis(model, (features,), shapes)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (after - before) * 1024, data


small, _ = growth(10_000)
large, data = growth(10_000_000)
print(small, large, data)
"""
        resource = pytest.importorskip("resource")  # not on Windows
        if sys.platform == "darwin":
            pytest.skip("ru_maxrss is in bytes on macOS")
        del resource
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        )
        small, large, data = map(int, result.stdout.split())
        assert large < small + 2 * data


class TestUnavailable:
    def test_custom_models_get_a_full_estimate(self):
        """A model defined outside hibayes is estimated like a built-in one."""
        mcmc = make_mcmc(chains=2)
        est = estimate_fit_memory(mcmc, (toy_features(),), EXTRA)
        assert est.unavailable == ()
        assert est == estimate(mcmc)  # same as with its shapes given
        assert est.peak("host") is not None and est.likely("host") is not None
        assert None not in est.components.values()

    def test_models_that_cannot_be_traced_abstractly_are_run_once(self):
        """Python control flow on a sampled value defeats abstract tracing."""

        def branching(features):
            mu = numpyro.sample("mu", dist.Normal(0, 1))
            scale = 1.0 if float(mu) > 0 else 2.0  # needs a concrete value
            z = numpyro.sample("z", dist.Normal(0, scale).expand([N_OBS]))
            numpyro.sample("obs", dist.Bernoulli(logits=z), obs=features["obs"] % 2)

        shapes = trace_model_shapes(branching, (toy_features(),))
        assert shapes.posterior["z"][0] == (N_OBS,)
        assert shapes.log_likelihood["obs"][0] == (N_OBS,)
        est = estimate_fit_memory(make_mcmc(branching), (toy_features(),), EXTRA)
        assert est.peak("host") is not None
        # the gradient cannot be compiled for such a model; the rest is kept
        assert est.unavailable == (
            "model and gradient temporaries (ConcretizationTypeError)",
        )

    def test_trace_failure_keeps_configuration_based_parts(self, monkeypatch):
        monkeypatch.setattr(
            memory, "trace_model_shapes", MagicMock(side_effect=RuntimeError("boom"))
        )
        est = estimate_fit_memory(
            make_mcmc(two_level_group_binomial()), (toy_features(),), EXTRA
        )
        assert est.pools == {}
        assert est.components["Sampling diagnostics"] == 20 * DIAG_DRAW
        assert est.components["Log likelihood"] is None
        assert "trace failed: RuntimeError" in est.unavailable[0]


# --------------------------------------------------------------------------- #
# machine statistics
# --------------------------------------------------------------------------- #

ROWS = [
    {
        "index": 0,
        "uuid": "GPU-aaa",
        "total": 24 * GIB,
        "used": 20 * GIB,
        "free": 4 * GIB,
    },
    {
        "index": 1,
        "uuid": "GPU-bbb",
        "total": 24 * GIB,
        "used": 1 * GIB,
        "free": 23 * GIB,
    },
]


class TestMemoryStats:
    def test_host_uses_available_not_free(self, host_stats):
        host_stats(9 * GIB)
        stats = get_memory_stats()
        assert stats.host == PoolStats(32 * GIB, 23 * GIB, 9 * GIB)
        assert stats.process_rss > 0 and stats.devices == {}

    def test_host_probe_failure_is_reported_as_unavailable(self, monkeypatch):
        monkeypatch.setattr("psutil.virtual_memory", MagicMock(side_effect=OSError))
        assert get_memory_stats().host.available is None

    def test_cpu_fit_does_not_query_gpus(self, monkeypatch):
        probe = MagicMock()
        monkeypatch.setattr(memory, "_query_nvidia_smi", probe)
        get_memory_stats([])
        probe.assert_not_called()

    def test_nvidia_smi_output_is_parsed_and_bounded_by_a_timeout(self, monkeypatch):
        run = MagicMock(
            return_value=MagicMock(stdout="0, GPU-aaa, 24576, 20480, 4096\n")
        )
        monkeypatch.setattr(subprocess, "run", run)
        assert memory._query_nvidia_smi() == ROWS[:1]
        assert run.call_args.kwargs["timeout"] <= 5

    @pytest.mark.parametrize(
        "error", [FileNotFoundError(), subprocess.TimeoutExpired("x", 2)]
    )
    def test_missing_or_slow_nvidia_smi_gives_unavailable_devices(
        self, monkeypatch, error
    ):
        monkeypatch.setattr(subprocess, "run", MagicMock(side_effect=error))
        stats = get_memory_stats([0])
        assert stats.devices[0].available is None
        assert not stats.devices[0].complete

    def test_device_identity_respects_visibility_and_ordering(self, monkeypatch):
        monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        # two GPUs in CUDA's default (fastest-first) order: index is ambiguous
        assert memory._match_gpu(0, ROWS) is None
        assert memory._match_gpu(0, ROWS[:1]) == ROWS[0]
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbb,GPU-aaa")
        assert memory._match_gpu(0, ROWS) == ROWS[1]  # JAX device 0 is physical 1
        assert memory._match_gpu(2, ROWS) is None
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        assert memory._match_gpu(0, ROWS) is None
        monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        assert memory._match_gpu(0, ROWS) == ROWS[1]

    def test_reusable_allocator_memory_adds_to_free_vram(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa")
        monkeypatch.setattr(memory, "_query_nvidia_smi", lambda: ROWS)
        monkeypatch.setattr(
            memory, "_reusable_allocator_bytes", lambda i: (6 * GIB, 18 * GIB)
        )
        gpu = get_memory_stats([0]).devices[0]
        assert gpu == PoolStats(24 * GIB, 20 * GIB, 10 * GIB)  # 4 free + 6 reusable
        # ... but never beyond the allocator's own limit
        monkeypatch.setattr(
            memory, "_reusable_allocator_bytes", lambda i: (6 * GIB, 5 * GIB)
        )
        assert get_memory_stats([0]).devices[0].available == 5 * GIB

    def test_unknown_reservations_make_the_comparison_incomplete(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa")
        monkeypatch.delenv("XLA_PYTHON_CLIENT_ALLOCATOR", raising=False)
        monkeypatch.setattr(memory, "_query_nvidia_smi", lambda: ROWS)
        monkeypatch.setattr(memory, "_reusable_allocator_bytes", lambda i: (None, None))
        gpu = get_memory_stats([0]).devices[0]
        assert gpu.available == 4 * GIB and not gpu.complete
        # the platform allocator keeps no pool, so free VRAM is the capacity
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
        assert get_memory_stats([0]).devices[0].complete


# --------------------------------------------------------------------------- #
# warnings and report
# --------------------------------------------------------------------------- #


def fake_estimate(
    pools, retained=None, backend="cpu", allowance=None
) -> MemoryEstimate:
    return MemoryEstimate(
        backend=backend,
        chain_method="sequential",
        num_chains=4,
        draws=2000,
        components={"Posterior and collection": 3 * GIB, "Log likelihood": None},
        pools={k: {"sampling": v // 2, "conversion": v} for k, v in pools.items()},
        retained=retained or {k: 0 for k in pools},
        compile_allowance=allowance,
    )


def render(estimate, stats):
    warnings = memory._warnings(estimate, stats)
    lines, details, fields = memory._render(estimate, stats, warnings)
    return warnings, "\n".join(lines + details), fields


class TestWarnings:
    host = PoolStats(32 * GIB, 23 * GIB, 9 * GIB)

    def test_estimated_exceedance_of_host_ram(self):
        est = fake_estimate({"host": int(11.6 * GIB)})
        warnings, report, fields = render(est, MemoryStats(host=self.host))
        assert (
            "exceeds available RAM (9.0 GiB) by approximately 2.6 GiB" in warnings[0][1]
        )
        assert warnings[0][1].startswith("Minimum estimate of additional memory")
        assert fields[memory.STAT_STATUS].startswith("WARNING")
        assert "9.0 GiB available of 32.0 GiB (23.0 GiB used)" in report
        assert "Log likelihood: unavailable" in report  # never shown as zero

    def test_minimum_exceedance_also_states_the_likely_estimate(self):
        est = fake_estimate({"host": 10 * GIB}, allowance=GIB // 2)
        warnings, report, fields = render(est, MemoryStats(host=self.host))
        assert warnings[0][1] == (
            "Minimum estimate of additional memory (10.0 GiB) exceeds available "
            "RAM (9.0 GiB) by approximately "
            "1.0 GiB. The likely estimate based on runs of HiBayes's built-in "
            "regressions is 10.5 GiB."
        )
        lines, details, _ = memory._render(est, MemoryStats(host=self.host), warnings)
        assert lines[2:] == [
            "  Minimum estimate (RAM): 10.0 GiB",
            "  Likely estimate (RAM): 10.5 GiB (based on runs of HiBayes's built-in "
            "regressions, not specific to this run)",
        ]
        assert "compile allowance of 0.5 GiB" in "\n".join(details)
        assert fields[memory.STAT_ESTIMATE] == (
            "host min +10.0 GiB (conversion), likely +10.5 GiB"
        )

    def test_likely_estimate_alone_exceeding_memory_warns(self):
        est = fake_estimate({"host": int(8.8 * GIB)}, allowance=GIB // 2)
        warnings, _, fields = render(est, MemoryStats(host=self.host))
        assert warnings[0][1] == (
            "Likely estimate of additional memory based on runs of HiBayes's "
            "built-in regressions (9.3 GiB: minimum estimate 8.8 GiB plus compile "
            "allowance 0.5 GiB) exceeds available RAM (9.0 GiB) by approximately "
            "0.3 GiB."
        )
        assert fields[memory.STAT_STATUS] == (
            "WARNING: likely est. +9.3 GiB exceeds 9.0 GiB available RAM"
        )

    def test_no_warning_when_the_likely_estimate_fits(self):
        est = fake_estimate({"host": 8 * GIB}, allowance=GIB // 2)
        assert render(est, MemoryStats(host=self.host))[0] == []

    def test_compile_allowance_applies_to_host_memory_only(self):
        est = fake_estimate({"host": 1 * GIB, "gpu:0": 8 * GIB}, allowance=GIB // 2)
        assert est.likely("host") == GIB + GIB // 2 and est.likely("gpu:0") is None
        gpu = PoolStats(24 * GIB, 16 * GIB, int(8.2 * GIB))
        stats = MemoryStats(host=self.host, devices={0: gpu})
        assert render(est, stats)[0] == []

    def test_compile_allowance_by_chain_method(self):
        base, extra = (
            memory.COMPILE_ALLOWANCE,
            memory.COMPILE_ALLOWANCE_PER_EXTRA_SEQUENTIAL_CHAIN,
        )
        model, features = two_level_group_binomial(), toy_features()

        def allowance(chains, method):
            mcmc = make_mcmc(model, chains=chains, method=method)
            est = estimate_fit_memory(mcmc, (features,), EXTRA)
            assert est.likely("host") == est.peak("host")[0] + est.compile_allowance
            return est.compile_allowance

        assert allowance(1, "sequential") == base
        assert allowance(4, "sequential") == base + 3 * extra
        assert allowance(4, "vectorized") == base

    def test_no_likely_estimate_without_a_minimum(self, monkeypatch):
        monkeypatch.setattr(
            memory, "trace_model_shapes", MagicMock(side_effect=RuntimeError("boom"))
        )
        est = estimate_fit_memory(make_mcmc(chains=2), (toy_features(),), EXTRA)
        assert est.compile_allowance is None and est.likely("host") is None

    def test_gpu_fits_get_the_minimum_estimate_and_a_note_only(self, as_gpu):
        as_gpu([0])
        est = estimate(make_mcmc(chains=2, method="vectorized"), shapes_of())
        assert est.compile_allowance is None and est.likely("host") is None
        gpu = PoolStats(24 * GIB, 4 * GIB, 20 * GIB)
        warnings, report, fields = render(
            est, MemoryStats(host=self.host, devices={0: gpu})
        )
        assert warnings == []
        assert "Minimum estimate (RAM):" in report
        assert "Minimum estimate (VRAM on gpu0):" in report
        assert "Likely estimate" not in report
        assert "likely" not in fields[memory.STAT_ESTIMATE]
        assert (
            "No likely estimate is available on GPU: the peak RAM requirement "
            "might be 2-3x the minimum estimate."
        ) in report

    def test_cpu_fits_do_not_show_the_gpu_note(self):
        est = fake_estimate({"host": 1 * GIB}, allowance=GIB // 2)
        _, report, _ = render(est, MemoryStats(host=self.host))
        assert "No likely estimate" not in report

    def test_results_alone_exceeding_memory_is_distinguished(self):
        est = fake_estimate({"host": 20 * GIB}, retained={"host": 12 * GIB})
        warnings, _, _ = render(est, MemoryStats(host=self.host))
        assert "results alone (12.0 GiB held at once) exceed" in warnings[0][1]

    def test_below_capacity_is_never_called_safe(self):
        est = fake_estimate({"host": 1 * GIB})
        warnings, report, fields = render(est, MemoryStats(host=self.host))
        assert warnings == []
        text = (report + fields[memory.STAT_STATUS]).lower()
        assert "not a guarantee" in text
        assert "sufficient" not in text and "safe" not in text

    def test_gpu_and_host_are_compared_separately(self):
        est = fake_estimate({"host": 1 * GIB, "gpu:0": 8 * GIB}, backend="gpu")
        gpu = PoolStats(24 * GIB, 20 * GIB, 4 * GIB)
        warnings, report, fields = render(est, MemoryStats(self.host, None, {0: gpu}))
        assert len(warnings) == 1 and "VRAM on gpu0" in warnings[0][1]
        assert "GPU 0 VRAM: 4.0 GiB usable of 24.0 GiB" in report
        assert "Minimum estimate (RAM): 1.0 GiB" in report
        assert "Minimum estimate (VRAM on gpu0): 8.0 GiB" in report
        assert "gpu0" in fields[memory.STAT_DEVICES]

    def test_uncertain_reservations_give_only_a_qualified_warning(self):
        est = fake_estimate({"host": 1 * GIB, "gpu:0": 8 * GIB}, backend="gpu")
        gpu = PoolStats(
            24 * GIB, 20 * GIB, 4 * GIB, complete=False, note="may be reusable"
        )
        warnings, _, fields = render(est, MemoryStats(self.host, None, {0: gpu}))
        assert "comparison incomplete" in warnings[0][1]
        assert "free VRAM" in warnings[0][1] and "available VRAM" not in warnings[0][1]
        assert "(incomplete)" in fields[memory.STAT_STATUS]

    def test_unavailable_gpu_stats_give_no_warning_and_an_incomplete_status(self):
        est = fake_estimate({"host": 1 * GIB, "gpu:0": 800 * GIB}, backend="gpu")
        stats = MemoryStats(
            self.host, None, {0: PoolStats(complete=False, note="unavailable")}
        )
        warnings, report, fields = render(est, stats)
        assert warnings == []
        assert "GPU 0 VRAM: unavailable" in report
        assert fields[memory.STAT_STATUS] == "Capacity comparison incomplete"

    def test_unavailable_estimate_is_not_zero_bytes(self):
        est = MemoryEstimate(
            "cpu", "sequential", 4, 2000, unavailable=("model shapes",)
        )
        warnings, report, fields = render(est, MemoryStats(host=self.host))
        assert warnings == []
        assert "Minimum estimate: unavailable" in report
        assert fields[memory.STAT_ESTIMATE] == "unavailable"
        assert fields[memory.STAT_STATUS] == "Estimate unavailable"


class TestReport:
    def report(self, display=None, **kw):
        mcmc = make_mcmc(two_level_group_binomial(), chains=2, **kw)
        report_fit_memory(mcmc, (toy_features(),), EXTRA, display=display)
        return mcmc

    def test_logs_report_at_info_and_warning_at_warning(self, caplog, host_stats):
        host_stats(1024)
        with caplog.at_level(logging.INFO):
            self.report()
        levels = {r.levelno for r in caplog.records}
        assert levels == {logging.INFO, logging.WARNING}
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "Continuing automatically" in warnings[0].getMessage()
        assert "Memory preflight | Backend: CPU | Chains: 2" in caplog.text

    def test_does_not_use_python_warnings(self, host_stats, recwarn):
        host_stats(1024)
        self.report()
        assert not [w for w in recwarn if "emory" in str(w.message)]

    def test_no_sampling_or_initialisation(self, monkeypatch):
        for target in (
            "numpyro.infer.MCMC.run",
            "numpyro.infer.MCMC.warmup",
            "numpyro.infer.MCMC._compile",
            "numpyro.infer.NUTS.init",
            "numpyro.infer.util.initialize_model",
        ):
            monkeypatch.setattr(target, MagicMock(side_effect=AssertionError(target)))
        display = MagicMock()
        mcmc = self.report(display=display)
        assert (
            display.update_stats.call_args.args[0][memory.STAT_ESTIMATE]
            != "unavailable"
        )
        assert mcmc.last_state is None and mcmc.sampler._sample_fn is None

    def test_internal_failure_is_logged_and_swallowed(self, monkeypatch, caplog):
        monkeypatch.setattr(
            memory, "estimate_fit_memory", MagicMock(side_effect=RuntimeError("boom"))
        )
        display = MagicMock()
        self.report(display=display)
        assert "Memory preflight unavailable (boom)" in caplog.text
        assert (
            display.update_stats.call_args.args[0][memory.STAT_ESTIMATE]
            == "unavailable"
        )

    def test_display_failure_is_swallowed(self):
        display = MagicMock()
        display.update_stats.side_effect = RuntimeError("no app")
        self.report(display=display)

    def test_fields_are_overwritten_on_every_fit(self, host_stats):
        display = MagicMock()
        host_stats(1024)
        self.report(display=display)
        host_stats(30 * GIB)
        self.report(display=display)
        first, second = (c.args[0] for c in display.update_stats.call_args_list)
        assert (
            list(first)
            == list(second)
            == [
                memory.STAT_STATUS,
                memory.STAT_ESTIMATE,
                memory.STAT_HOST,
                memory.STAT_DEVICES,
            ]
        )
        assert first[memory.STAT_STATUS].startswith("WARNING")
        assert not second[memory.STAT_STATUS].startswith("WARNING")
        assert second[memory.STAT_DEVICES] == "not used (CPU fit)"


# --------------------------------------------------------------------------- #
# displays and log persistence
# --------------------------------------------------------------------------- #

FIELDS = {
    memory.STAT_STATUS: "WARNING: min. est. +11.6 GiB exceeds 9.0 GiB available RAM",
    memory.STAT_ESTIMATE: "host +11.6 GiB (conversion)",
    memory.STAT_HOST: "9.0 GiB available of 32.0 GiB (23.0 GiB used)",
    memory.STAT_DEVICES: "not used (CPU fit)",
}


class TestDisplays:
    def test_rich_display_pins_memory_fields_above_progress_updates(self):
        display = ModellingDisplay()
        display.live = MagicMock()  # render without a terminal
        display.modelling = True
        display.update_stats(FIELDS)
        display.update_header("Fitting model")
        display.add_task("Sampling", chain="1/4", total=10)
        display.update_task("Sampling", advance=5)
        display.update_stat("Status", "Running")
        for i in range(20):
            display.update_logs(f"log line {i}")

        keys, values = (list(col.cells) for col in display.stats_table.columns)
        assert keys[:4] == list(FIELDS)
        assert "Samples found" in keys[4:] and "Status" in keys[4:]
        assert values[0].plain == FIELDS[memory.STAT_STATUS]
        assert values[0].style == "bold red"
        assert display.layout["body"].renderable is display.body_layout

    def test_textual_stats_panel_pins_memory_fields_first(self):
        from hibayes.ui.textual.widgets.stats_panel import StatsPanel

        panel = StatsPanel()
        rendered = []
        panel.update = rendered.append
        panel.update_stats({"Samples found": 3, "Chains": 4})
        panel.update_stats(FIELDS)
        panel.update_stat("Status", "Running")
        lines = rendered[-1].split("\n")
        assert [line.split("[/]")[0] for line in lines[:4]] == [
            f"[cyan]{k}" for k in FIELDS
        ]
        assert "[bold red]WARNING" in lines[0]
        assert "[green]" in lines[1] and len(lines) == 7

    def test_textual_display_dispatches_fields_through_the_app_thread(self):
        from hibayes.ui.textual.display import TextualDisplay

        app = MagicMock()
        display = TextualDisplay(app)
        display.modelling = True
        display.update_stats(FIELDS)
        method, stats = app.call_from_thread.call_args.args
        assert method == display._set_stats
        assert stats[memory.STAT_STATUS] == FIELDS[memory.STAT_STATUS]


class TestOnScreenReport:
    """The logged report is short; the breakdown goes to the saved logs only."""

    def run(self, caplog, display=None, level="INFO"):
        with caplog.at_level(level):
            mcmc = make_mcmc(two_level_group_binomial(), chains=2)
            report_fit_memory(mcmc, (toy_features(),), EXTRA, display=display)
        return [r.getMessage() for r in caplog.records]

    def test_logged_lines(self, caplog, host_stats):
        host_stats(8 * GIB)
        lines = self.run(caplog)
        assert len(lines) == 4
        assert lines[0].startswith("Memory preflight | Backend: CPU")
        assert lines[1].startswith("  Host RAM: ")
        assert lines[2].startswith("  Minimum estimate (RAM): ")
        assert lines[3].startswith("  Likely estimate (RAM): ")
        assert lines[3].endswith(
            "(based on runs of HiBayes's built-in regressions, not specific to this run)"
        )

    def test_breakdown_is_saved_with_the_display_logs_not_logged(self, caplog):
        display = MagicMock()
        display.all_logs = []
        lines = self.run(caplog, display=display, level="DEBUG")
        assert not any("Posterior and collection" in line for line in lines)
        assert any("Posterior and collection:" in entry for entry in display.all_logs)
        assert all(" - INFO - " in entry for entry in display.all_logs)

    def test_breakdown_is_debug_only_without_a_display(self, caplog):
        assert not any("Log likelihood:" in line for line in self.run(caplog))
        caplog.clear()
        assert any("Log likelihood:" in ln for ln in self.run(caplog, level="DEBUG"))


class TestStageLogs:
    @pytest.mark.parametrize("log_format", ["log", "txt"])
    def test_report_and_warning_reach_the_saved_model_stage_log(
        self, tmp_path, host_stats, monkeypatch, log_format
    ):
        import pandas as pd

        monkeypatch.setenv("HIBAYES_LOG_FORMAT", log_format)
        host_stats(1024)
        display = ModellingDisplay()
        with file_logging(tmp_path, "model") as log_file:
            with display.capture_logs():
                mcmc = make_mcmc(two_level_group_binomial(), chains=2)
                report_fit_memory(mcmc, (toy_features(),), EXTRA, display=display)
            # the run's log file has it all before the fit starts
            written = log_file.read_text() if log_file else None
        logs = display.get_all_logs()
        assert sum("Memory preflight | Backend" in entry for entry in logs) == 1
        warnings = [entry for entry in logs if "WARNING" in entry]
        assert len(warnings) == 1 and "available RAM" in warnings[0]
        # the component breakdown is saved but never shown in the log panel
        assert any("Posterior and collection:" in entry for entry in logs)
        assert not any("Posterior and collection:" in entry for entry in display.logs)
        assert display.stats[memory.STAT_STATUS].startswith("WARNING")

        state = AnalysisState(data=pd.DataFrame({"score": [1.0]}))
        state.logs["model"] = logs  # as hibayes.analysis.model does after the stage
        state.save(tmp_path)
        # the per-stage file is only written on request (HIBAYES_LOG_FORMAT=txt)
        stage_log = tmp_path / "logs" / "logs_model.txt"
        assert stage_log.exists() == (log_format == "txt")
        saved = written if log_format == "log" else stage_log.read_text()
        assert "Memory preflight | Backend" in saved
        assert "available RAM" in saved and "Continuing automatically." in saved
        assert "Estimated additional memory for the fit:" in saved
        assert "Log likelihood:" in saved and "results held at the end" in saved
        assert "Not included" not in saved


# --------------------------------------------------------------------------- #
# against real fits
# --------------------------------------------------------------------------- #


def comparison_features():
    n = 24
    return {
        "obs": jnp.arange(n) % 2,
        "model_index": jnp.arange(n) % 2,
        "num_model": 2,
        "item_index": jnp.arange(n) // 2,
        "num_item": 12,
        "group_index": jnp.arange(n) // 12,
        "num_group": 2,
    }


class TestAgainstRealFits:
    @pytest.mark.parametrize(
        "builder, features, chains, method",
        [
            (lambda: two_level_group_binomial(), toy_features, 1, "sequential"),
            (lambda: two_level_group_binomial(), toy_features, 2, "vectorized"),
            (
                lambda: accuracy_comparison(group_column="group"),
                comparison_features,
                2,
                "sequential",
            ),
        ],
    )
    def test_estimate_matches_arrays_of_a_tiny_shipped_model_fit(
        self, builder, features, chains, method
    ):
        model, features = builder(), features()
        mcmc = make_mcmc(model, chains=chains, method=method, samples=8)
        est = estimate_fit_memory(mcmc, (features,), EXTRA)
        shapes = trace_model_shapes(model, (features,))
        assert est.unavailable == ()

        mcmc.run(jax.random.PRNGKey(0), features, extra_fields=EXTRA)
        idata = az.from_numpyro(mcmc)

        samples = mcmc.get_samples(group_by_chain=True)
        assert {
            k: (v.shape[2:], v.dtype) for k, v in samples.items()
        } == shapes.posterior
        assert est.components["Posterior and collection"] == nbytes(samples)
        assert est.components["Sampling diagnostics"] == nbytes(
            mcmc.get_extra_fields(group_by_chain=True)
        )
        loglik = idata.log_likelihood["obs"].values
        assert loglik.shape[2:] == shapes.log_likelihood["obs"][0]
        assert est.components["Log likelihood"] == loglik.nbytes
        assert est.retained["host"] == nbytes(mcmc._states) + loglik.nbytes

        # last_state is what the sampler retains per chain (momentum dropped)
        latent = sum(np.prod(s, dtype=int) for s, _ in shapes.unconstrained.values())
        assert nbytes(mcmc.last_state.z) == chains * latent * 4
        retained_state = (2 * latent + 4 * latent + latent) * 4 + SCALARS
        assert nbytes(mcmc.last_state) == chains * retained_state
        collection = nbytes(mcmc._states)
        expected = 2 * collection + chains * retained_state
        if method == "sequential" and chains > 1:  # jnp.stack
            expected += chains * retained_state
            expected += max(v.nbytes for v in jax.tree.leaves(mcmc._states))
        assert est.pools["host"]["finalisation"] == expected


class TestFitIntegration:
    def state(self, chains=1, method="sequential"):
        config = ModelConfig.from_dict(
            {
                "fit": {
                    "samples": 8,
                    "warmup": 8,
                    "chains": chains,
                    "progress_bar": False,
                }
            }
        )
        platform = PlatformConfig(chain_method=method)
        return ModelAnalysisState(
            model=two_level_group_binomial(),
            model_config=config,
            platform_config=platform,
            features=toy_features(),
        )

    def test_warning_is_followed_by_a_normal_fit_with_one_preflight(
        self, host_stats, caplog
    ):
        host_stats(1024)
        state = self.state()
        display = MagicMock()
        with patch(
            "hibayes.model.fit.report_fit_memory", wraps=report_fit_memory
        ) as preflight, caplog.at_level(logging.INFO):
            fit(state, display=display)

        assert preflight.call_count == 1
        mcmc, model_args, extra_fields = preflight.call_args.args
        assert model_args == (state.features,) and extra_fields == EXTRA
        assert preflight.call_args.kwargs == {"display": display}
        assert "exceed available RAM" in caplog.text
        assert "Continuing automatically" in caplog.text
        assert state.is_fitted
        assert state.inference_data.posterior["z_group"].shape == (1, 8, N_GROUP)
        assert "obs" in state.inference_data.log_likelihood
        display.prompt_user.assert_not_called()
        stats = display.update_stats.call_args.args[0]
        assert stats[memory.STAT_STATUS].startswith("WARNING")

    def test_preflight_failure_does_not_stop_the_fit(self, monkeypatch, caplog):
        monkeypatch.setattr(
            memory, "trace_model_shapes", MagicMock(side_effect=RuntimeError("boom"))
        )
        monkeypatch.setattr("psutil.virtual_memory", MagicMock(side_effect=OSError))
        state = self.state()
        with caplog.at_level(logging.INFO):
            fit(state)
        assert state.is_fitted
        assert "Minimum estimate: unavailable" in caplog.text
        assert "Host RAM: unavailable" in caplog.text

    def test_preflight_does_not_change_the_fit(self):
        with_preflight, without = self.state(), self.state()
        fit(with_preflight)
        with patch("hibayes.model.fit.report_fit_memory"):
            fit(without)
        for name, values in with_preflight.inference_data.posterior.items():
            np.testing.assert_array_equal(
                values.values, without.inference_data.posterior[name].values
            )
