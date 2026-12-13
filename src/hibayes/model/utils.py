from typing import Callable

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from scipy.stats import norm

from ..process import Features


def infer_jax_dtype(pandas_series: pd.Series) -> jnp.dtype:
    """Infer appropriate JAX dtype from pandas series."""
    pandas_dtype = pandas_series.dtype

    # int types
    if pandas_dtype.kind == "i":  # signed integer
        return jnp.int32
    elif pandas_dtype.kind == "u":  # unsigned integer
        if pandas_dtype.itemsize <= 4:
            return jnp.uint32
        else:
            return jnp.uint64
    # flt types
    elif pandas_dtype.kind == "f":  # floating point
        if pandas_dtype.itemsize <= 4:
            return jnp.float32
        else:
            return jnp.float64
    raise ValueError(
        f"Unsupported pandas dtype '{pandas_dtype}' for conversion to JAX dtype."
    )


def logit_to_prob(x):
    return 1 / (1 + np.exp(-x))


def ordered_logistic_log_probs(predictor, cutpoints):
    """Ordered-logistic category log probabilities without subtracting CDFs.

    For adjacent cutpoints a < b, sigmoid(b) - sigmoid(a) equals
    sigmoid(b) * sigmoid(-a) * (1 - exp(a - b)). Working in log space
    preserves finite gradients when the predictor is far from the cutpoints,
    including in float32.
    """
    shifted = jnp.asarray(cutpoints) - jnp.asarray(predictor)[..., None]
    log_cdf = -jnp.logaddexp(0, -shifted)
    log_survival = -jnp.logaddexp(0, shifted)
    # Use original spacings: subtracting shifted cutpoints can lose precision
    # for very large predictors.
    log_spacing = jnp.log(-jnp.expm1(-jnp.diff(jnp.asarray(cutpoints), axis=-1)))
    interior = log_cdf[..., 1:] + log_survival[..., :-1] + log_spacing
    return jnp.concatenate(
        [log_cdf[..., :1], interior, log_survival[..., -1:]], axis=-1
    )


def probit_to_prob(x):
    return norm.cdf(x)


def cloglog_to_prob(x):
    """log‑log link."""
    return 1.0 - np.exp(-np.exp(x))


def link_to_key(fn: Callable | str, mapping: dict[str, Callable]) -> str:
    """Return the key in LINK_FUNCTION_MAP that maps to `fn`."""
    if isinstance(fn, str):
        return fn
    for k, v in mapping.items():
        if v is fn:
            return k
    raise ValueError(f"Unknown link function {fn!r}")


def _zero_sum_basis(n: int) -> np.ndarray:
    """(n, n - 1) matrix mapping n - 1 free values to n values that sum to zero.

    Columns are an orthonormal (Helmert) basis of the sum-to-zero subspace,
    scaled by sqrt(n / (n - 1)) so that independent Normal(0, s) free values
    give every level the same marginal Normal(0, s) prior. (Setting the last
    level to minus the sum of the others would instead give it a prior
    sqrt(n - 1) times wider, making results depend on level order.) For two
    levels this is [free, -free].
    """
    basis = np.zeros((n, n - 1))
    for j in range(1, n):
        basis[:j, j - 1] = 1.0
        basis[j, j - 1] = -j
        basis[:, j - 1] /= np.sqrt(j * (j + 1))
    return basis * np.sqrt(n / (n - 1))


def zero_sum_effects(name: str, n_levels: int, prior: dist.Distribution) -> jnp.ndarray:
    """Effects for the levels of one factor, constrained to sum to zero.

    Samples ``{name}_constrained`` (n_levels - 1 free values) and records the
    full vector as the deterministic ``{name}``. Every level has the same
    marginal prior. A single level has no effect to estimate: zeros.
    """
    if n_levels < 2:
        return jnp.zeros((n_levels,))
    free = numpyro.sample(f"{name}_constrained", prior.expand([n_levels - 1]))
    effects = jnp.asarray(_zero_sum_basis(n_levels)) @ free
    numpyro.deterministic(name, effects)
    return effects


def create_interaction_effects(
    name1: str, name2: str, features: Features, prior: dist.Distribution
) -> jnp.ndarray:
    """Create interaction effects matrix whose rows and columns sum to zero.

    Every cell has the same marginal prior (see ``_zero_sum_basis``).
    """
    n1 = features[f"num_{name1}"]
    n2 = features[f"num_{name2}"]

    if n1 == 1 or n2 == 1:
        return jnp.zeros((n1, n2))

    # Sample free parameters (one fewer than the levels of each factor)
    raw = numpyro.sample(
        f"{name1}_{name2}_effects_constrained", prior.expand([(n1 - 1) * (n2 - 1)])
    ).reshape((n1 - 1, n2 - 1))

    b_full = jnp.asarray(_zero_sum_basis(n1)) @ raw @ jnp.asarray(_zero_sum_basis(n2)).T

    numpyro.deterministic(f"{name1}_{name2}_effects", b_full)
    return b_full
