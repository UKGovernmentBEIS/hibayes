"""Advisory memory preflight for model fitting.

Before a fit, estimate how much *additional* memory the fit (``mcmc.run`` plus
the conversion to ArviZ ``InferenceData``) will need, read the machine's current
memory, and warn if the estimate exceeds what is available. The fit always
continues: nothing here aborts, pauses or changes it.

The estimate is arithmetic over array shapes and dtypes, plus XLA's own count
of the scratch memory one model-gradient evaluation needs. Model shapes come
from one abstract ``jax.eval_shape`` pass; the gradient is compiled once for
``memory_analysis()`` (about a second), but nothing is run, sampled or
initialised. The accounting below was checked against NumPyro 0.20 and ArviZ 0.23
(``numpyro.infer.mcmc``, ``numpyro.infer.hmc_util``, ``arviz.data.io_numpyro``).

Bytes per chain, with ``S`` retained draws, ``D`` unconstrained scalars, ``f``
the float width and ``M`` the mass-matrix elements (``D`` diagonal, ``D**2``
dense, per block for a structured matrix):

* collection ``K = S * (posterior sites + deterministic sites + diagnostics)``.
  NumPyro collects *constrained* values into arrays preallocated before warmup
  and updated in place, so this is also the posterior storage.
* sampler state: ``z``, ``z_grad`` and momentum ``r`` (``3 * D * f``) plus scalars.
* adaptation: inverse mass matrix, its two factors and the Welford second
  moment (``4 * M * f``) plus the Welford mean (``D * f``).
* NUTS tree: two ``(max_tree_depth, D)`` checkpoint arrays, two ``TreeInfo``
  (nine ``D``-sized fields each) and one integrator leaf (``3 * D``).

Peak memory is the largest of four phases, per memory pool:

1. initialisation and warmup: new input copies, the collection arrays of every
   chain started so far, working state of the chains running concurrently.
2. sampling and collection: the same allocations (collection is preallocated).
3. sample finalisation: chains are stacked (``sequential``), axis-swapped
   (``vectorized``) or given a chain axis (one chain); each makes a copy that
   briefly coexists with the per-chain arrays (``jnp.stack`` also copies every
   chain of the array it is stacking). ``parallel`` chains stay on their
   devices without a copy.
4. log likelihood and ArviZ conversion: the stacked samples, a flattened copy
   made for the log likelihood (``MCMC._get_states_flat``), the pointwise log
   likelihood, copies of the diagnostics, and host copies of anything that
   lives on a GPU or is spread over several devices (which is also gathered
   onto one device before it is flattened). On a single CPU device ArviZ wraps
   the JAX buffers without copying.

What the components in the report cover:

* Input copies: new copies of model inputs only (NumPy arrays moved to the
  device, inputs replicated to parallel devices). Inputs already loaded are
  part of "used" memory and are not counted again.
* Posterior and collection: every retained draw of every sampled and
  deterministic site, for all chains. Warmup draws are not kept; thinning is
  respected.
* Sampling diagnostics: ``diverging`` plus the extra fields HiBayes collects
  (``potential_energy``, ``energy``).
* Sampler state, mass matrix and adaptation, trajectory buffers: as above, per
  chain running at once.
* Log likelihood: one value per draw per modelled observation (rows *after*
  any aggregation), computed by ``az.from_numpyro``.
* Model and gradient temporaries (compiled): XLA's ``memory_analysis()`` figure
  for the scratch buffers of one log-density-and-gradient evaluation, per chain
  running at once. About 5 MiB or less for the built-in models at the
  validation size below; it grows with the number of rows.
* Stacking and conversion copies: phases 3 and 4 above.

Minimum and likely estimates
----------------------------
The peak over phases is reported as the *minimum estimate*: the fit's own
arrays, counting only allocations that exist at the same time (it is not the
sum of the components). ``retained`` ("results held at the end") is the part
certain to be held all at once when the fit finishes.

The minimum estimate leaves out: the memory JAX uses
to trace and compile, backend workspaces, and runtime and allocator overhead
(and the gradient temporaries, if the compiler's analysis is unavailable).
``memory_analysis()`` cannot supply these: it reports the buffers a compiled
program needs to run, not what producing the program cost.

The *likely estimate* adds a measured allowance for JAX compilation
(``COMPILE_ALLOWANCE``) to the host figure: 500 MiB, plus 45 MiB per further
sequential chain. It is a measurement, not a calculation (see Validation), and
is typical for the built-in models rather than specific to the model being
fitted; for a custom model it is a rougher guide. It was measured on CPU only,
so GPU fits get the minimum estimates and a note that peak RAM might be 2-3x
the minimum (a rule of thumb from the CPU validation, where measured growth
was 1.5-3x the minimum; not a GPU measurement). No allowance is added to VRAM.

A warning is logged when the minimum estimate exceeds available memory, and
also when only the likely estimate does. Neither estimate is an upper bound: a
fit can run out of memory with no warning, and a warned fit can succeed.
Memory is never reported as "sufficient".

GPU
---
Host RAM and VRAM are estimated and compared separately: sampling memory is on
the GPU and the conversion adds host copies. VRAM figures come from
``nvidia-smi`` and are matched to the device JAX uses (respecting
``CUDA_VISIBLE_DEVICES``); if the match is ambiguous or ``nvidia-smi`` is
missing they are unavailable. JAX keeps freed GPU memory in its own pool, so
free VRAM can understate what the fit can use: reusable pool memory is added
when JAX reports it, otherwise the comparison is marked incomplete. None of
the GPU paths has been run on GPU hardware; they are covered by mocked tests.

Which models
------------
Every model, built-in or custom. Shapes come from calling the model once with
placeholder values; a model that cannot be traced that way is run once for
real (one draw from the prior), so a custom model's side effects happen one
extra time. If the model cannot be traced at all, the model-dependent
components are reported as unavailable and no warning is issued. Host figures
are for the whole machine; container and scheduler limits are not read.

Validation
----------
Real fits of every built-in model on CPU (JAX 0.9, NumPyro 0.20; about 20,000
parameters, 4 chains x 500 draws, one process per fit, growth in process RSS):

* The preflight takes 0.35-1.2 s, almost all of it the gradient compilation,
  and leaves 30-40 MiB of process memory behind (up to 80 MiB for
  ``ordered_logistic_model``). That memory has been freed and can be reused
  by the fit, but the allocator does not return it to the system.
* The minimum estimate was 33-66% of measured growth. Array memory itself is
  estimated well (763 MiB measured against 765 MiB for ``two_level``); the
  memory that grows with the number of draws was within 4% for six of ten
  configurations.
* The rest is JAX compilation: 0.25-0.75 GiB per fit whatever the data size
  (200 or 20,000 rows differed by about 65 MiB), released by
  ``jax.clear_caches()`` plus ``malloc_trim``. The largest parts are the many
  one-operation programs compiled while NumPyro finds initial values, and the
  sampler step, which NumPyro recompiles for every sequential chain because
  HiBayes passes ``features`` as a dict (an unhashable cache key).
* Still under-estimated: models with many small parameter arrays (the
  three-level models), by 27-29% of the draw-dependent memory, because the
  allocator keeps the freed chain-stacking copies and the conversion allocates
  on top of them; and parallel chains, by about 22% of the draw-dependent
  memory (minimum estimate 65-71% of measured at 300-500 draws, likely
  estimate 92-98%).

Logging
-------
The report and any warning go through the normal logger at INFO and WARNING.
The on-screen report is short: machine memory, the minimum estimate and the
likely estimate. The per-component breakdown, the dominant phase and the
results held at the end are not logged to the screen; they are written to
the run's log file (see ``hibayes.utils.logger.file_logging``) before the fit
starts, so a fit that crashes leaves the whole report in that file. They are
also added to the display's saved logs, which end up in
``logs/logs_model.txt`` if ``HIBAYES_LOG_FORMAT=txt`` is set.
"""

from __future__ import annotations

import datetime
import math
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import psutil
from numpyro import handlers
from numpyro.distributions.transforms import biject_to
from numpyro.infer.util import potential_energy

from ..utils import init_logger
from ..utils.logger import log_to_file

logger = init_logger()

GIB = 1024**3
MIB = 1024**2

PHASES: Dict[str, str] = {
    "warmup": "initialisation and warmup",
    "sampling": "sampling and collection",
    "finalisation": "sample finalisation",
    "conversion": "log likelihood and ArviZ conversion",
}

COMPILED_TEMPORARIES = "Model and gradient temporaries (compiled)"

# Host memory a fit uses for JAX tracing and compilation, which no shape or
# buffer arithmetic can see. Measured, not derived: fits of every built-in
# model on CPU (JAX 0.9, NumPyro 0.20) grew by 0.25-0.75 GiB beyond their
# arrays whatever the data size, about 0.5 GiB for the first chain plus about
# 45 MiB for each further sequential chain (NumPyro recompiles the sampler step
# per chain). It is added to the minimum estimate to give the likely estimate.
COMPILE_ALLOWANCE = 500 * MIB
COMPILE_ALLOWANCE_PER_EXTRA_SEQUENTIAL_CHAIN = 45 * MIB
LIKELY_BASIS = "based on runs of HiBayes's built-in regressions"
LIKELY_NOTE = f"({LIKELY_BASIS}, not specific to this run)"
GPU_PEAK_NOTE = (
    "No likely estimate is available on GPU: the peak RAM requirement might be "
    "2-3x the minimum estimate."
)

# Keys of the persistent statistics-panel fields, in display order.
STAT_STATUS = "Memory status"
STAT_ESTIMATE = "Memory estimate"
STAT_HOST = "Memory host"
STAT_DEVICES = "Memory devices"

_NVIDIA_SMI_TIMEOUT = 2.0  # seconds

Shape = Tuple[Tuple[int, ...], np.dtype]


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModelShapes:
    """Shape and dtype of the model's arrays, per site."""

    posterior: Dict[str, Shape]  # constrained sample sites + deterministic sites
    unconstrained: Dict[str, Shape]  # latent sites in unconstrained space
    log_likelihood: Dict[str, Shape]  # pointwise log-probability per observed site
    # False if the model could not be traced with abstract array arguments (it
    # reads their values), so later traces should not try that again.
    abstract_data: bool = True


@dataclass(frozen=True)
class MemoryEstimate:
    """Estimated additional memory for one fit, in bytes.

    ``pools`` maps a memory pool (``"host"`` or ``"gpu:<jax device id>"``) to
    its bytes per phase; it is empty when no estimate could be made.
    ``retained`` is the part of each pool that is still held, all at once, when
    the conversion finishes; given the traced shapes it is a minimum.

    The peak over phases is the *minimum estimate*: the fit's own arrays.
    ``compile_allowance`` is the measured typical host memory of JAX compilation
    (None when there is no estimate); minimum plus allowance is the *likely
    estimate*.
    """

    backend: str
    chain_method: str
    num_chains: int
    draws: int
    components: Dict[str, int | None] = field(default_factory=dict)
    pools: Dict[str, Dict[str, int]] = field(default_factory=dict)
    retained: Dict[str, int] = field(default_factory=dict)
    assumptions: Tuple[str, ...] = ()
    unavailable: Tuple[str, ...] = ()
    compile_allowance: int | None = None

    def peak(self, pool: str) -> Tuple[int, str] | None:
        """Minimum estimate: largest phase of ``pool`` as ``(bytes, phase)``, or
        None if unknown."""
        phases = self.pools.get(pool)
        if not phases:
            return None
        phase = max(phases, key=phases.__getitem__)
        return phases[phase], phase

    def likely(self, pool: str) -> int | None:
        """Likely estimate: the minimum plus the compile allowance. Compilation
        uses host memory, so None for GPU pools and when either part is unknown
        (the allowance was measured on CPU, so it is unknown for GPU fits)."""
        peak = self.peak(pool)
        if peak is None or pool != "host" or self.compile_allowance is None:
            return None
        return peak[0] + self.compile_allowance


@dataclass(frozen=True)
class PoolStats:
    """Current memory of one pool, in bytes. ``None`` means unavailable.

    ``available`` is what a comparison should use: psutil's ``available`` for
    host RAM, free VRAM plus this process's reusable allocator memory for a
    GPU. ``complete`` is False when reusable allocator memory could not be
    established, so ``available`` may understate real capacity.
    """

    total: int | None = None
    used: int | None = None
    available: int | None = None
    complete: bool = True
    note: str = ""


@dataclass(frozen=True)
class MemoryStats:
    host: PoolStats = PoolStats()
    process_rss: int | None = None
    devices: Dict[int, PoolStats] = field(default_factory=dict)  # by JAX device id


# --------------------------------------------------------------------------- #
# model shapes
# --------------------------------------------------------------------------- #


def _nbytes(shape: Sequence[int], dtype: Any) -> int:
    return math.prod(shape) * np.dtype(dtype).itemsize


def _total(shapes: Mapping[str, Shape]) -> int:
    return sum(_nbytes(*s) for s in shapes.values())


def _is_array(x: Any) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype") and len(x.shape) >= 1


def trace_model_shapes(
    model: Any, model_args: tuple = (), model_kwargs: dict | None = None
) -> ModelShapes:
    """Infer the model's array shapes in one abstract ``jax.eval_shape`` pass.

    The random key and every array argument are abstract, so no values are
    sampled or computed; scalars such as group counts stay concrete because
    they define shapes. A model that needs the *values* of an array argument
    is retraced once with its arguments closed over (still with an abstract
    key, so latent sites are never sampled). A model that still cannot be
    traced abstractly is run once for real (one draw from the prior), so that
    every model, built-in or custom, gets an estimate.
    """
    leaves, treedef = jax.tree.flatten((model_args, model_kwargs or {}))
    key = jax.ShapeDtypeStruct((2,), jnp.uint32)

    def inspect(rng_key, arrays):
        merged = [arrays.get(i, leaf) for i, leaf in enumerate(leaves)]
        args, kwargs = jax.tree.unflatten(treedef, merged)
        trace = handlers.trace(handlers.seed(model, rng_key)).get_trace(*args, **kwargs)
        out: Dict[str, Dict[str, Any]] = {"post": {}, "unc": {}, "ll": {}}
        for name, site in trace.items():
            if site["type"] == "deterministic":
                out["post"][name] = jnp.asarray(site["value"])
            elif site["type"] == "sample" and site["is_observed"]:
                out["ll"][name] = site["fn"].log_prob(site["value"])
            elif site["type"] == "sample":
                out["post"][name] = site["value"]
                out["unc"][name] = biject_to(site["fn"].support).inv(site["value"])
        return out

    abstract = {
        i: jax.ShapeDtypeStruct(
            tuple(leaf.shape), jax.dtypes.canonicalize_dtype(leaf.dtype)
        )
        for i, leaf in enumerate(leaves)
        if _is_array(leaf)
    }
    abstract_data = True
    try:
        out = jax.eval_shape(inspect, key, abstract)
    except Exception:
        abstract_data = False
        try:
            if not abstract:
                raise
            out = jax.eval_shape(inspect, key, {})
        except Exception:
            # Last resort, for models that cannot be traced abstractly (Python
            # control flow on sampled values, NumPy code): run the model once
            # for real, as NumPyro itself does when a fit starts. The key is
            # fixed and separate from the fit's, so the fit is unaffected.
            out = inspect(jax.random.PRNGKey(0), {})

    def as_shapes(group: Dict[str, Any]) -> Dict[str, Shape]:
        return {k: (tuple(v.shape), np.dtype(v.dtype)) for k, v in group.items()}

    return ModelShapes(
        as_shapes(out["post"]),
        as_shapes(out["unc"]),
        as_shapes(out["ll"]),
        abstract_data,
    )


def compiled_memory_analysis(
    model: Any, model_args: tuple, shapes: ModelShapes
) -> Dict[str, int]:
    """XLA's memory analysis of one potential-energy-and-gradient evaluation.

    Compiles ``value_and_grad`` of the model's potential energy for abstract
    unconstrained parameters and returns the compiler's byte counts (``temp``
    is the scratch memory one evaluation needs). Unlike everything else here
    this *compiles*, so it takes around a second rather than milliseconds. The
    compiled function is not the one NumPyro later runs, and nothing is
    executed.

    Array arguments are abstract inputs of the compiled function, as they are
    inputs of the function NumPyro runs, so the data is not copied into the
    program (which cost about five times the data in process memory; tracing
    and compiling still use somewhat under one times). A model that needs
    the *values* of an array argument is compiled with its arguments closed
    over instead, which embeds them in the program as constants. When
    ``shapes`` already records that (``abstract_data`` is False) the abstract
    attempt is skipped: JAX keeps the NumPy constants of a trace that fails
    alive for the rest of the process, so a failed attempt is not free.
    """
    params = {
        name: jax.ShapeDtypeStruct(shape, dtype)
        for name, (shape, dtype) in shapes.unconstrained.items()
    }
    leaves, treedef = jax.tree.flatten(model_args)
    abstract = {
        i: jax.ShapeDtypeStruct(
            tuple(leaf.shape), jax.dtypes.canonicalize_dtype(leaf.dtype)
        )
        for i, leaf in enumerate(leaves)
        if _is_array(leaf) and shapes.abstract_data
    }

    def potential(z, arrays):
        merged = [arrays.get(i, leaf) for i, leaf in enumerate(leaves)]
        return potential_energy(model, jax.tree.unflatten(treedef, merged), {}, z)

    # Differentiated with respect to z only (argnums=0).
    compute = jax.jit(jax.value_and_grad(potential))
    try:
        stats = compute.lower(params, abstract).compile().memory_analysis()
    except Exception:
        if not abstract:
            raise
        stats = compute.lower(params, {}).compile().memory_analysis()
    out = {}
    for name in (
        "temp",
        "argument",
        "output",
        "alias",
        "generated_code",
        "peak_memory",
    ):
        for attr in (f"{name}_size_in_bytes", f"{name}_in_bytes"):
            value = getattr(stats, attr, None)
            if isinstance(value, int):
                out[name] = value
    if "temp" not in out:
        raise RuntimeError("memory analysis not available on this backend")
    return out


# --------------------------------------------------------------------------- #
# estimate
# --------------------------------------------------------------------------- #


def _metric_elements(dense_mass: Any, unconstrained: Mapping[str, Shape]) -> int:
    """Elements of one mass matrix: D (diagonal), D**2 (dense) or per block."""
    sizes = {k: math.prod(shape) for k, (shape, _) in unconstrained.items()}
    total = sum(sizes.values())
    if isinstance(dense_mass, bool):
        return total**2 if dense_mass else total
    elements, in_blocks = 0, set()
    for block in dense_mass:
        names = (block,) if isinstance(block, str) else tuple(block)
        elements += sum(sizes[n] for n in names) ** 2
        in_blocks.update(names)
    return elements + sum(v for k, v in sizes.items() if k not in in_blocks)


def _state_field_bytes(
    name: str,
    unconstrained: Mapping[str, Shape] | None,
    metric_bytes: int,
    float_size: int,
    int_size: int,
) -> int | None:
    """Bytes per draw of one ``HMCState`` field.

    None if the field is not recognised, or if its size depends on model
    shapes and those are unknown (``unconstrained`` is None).
    """
    scalars = {
        "i": int_size,
        "num_steps": int_size,
        "potential_energy": float_size,
        "energy": float_size,
        "accept_prob": float_size,
        "mean_accept_prob": float_size,
        "trajectory_length": float_size,
        "diverging": 1,
        "rng_key": 8,
        "adapt_state.step_size": float_size,
        "adapt_state.window_idx": int_size,
        "adapt_state.rng_key": 8,
    }
    if name in scalars:
        return scalars[name]
    if unconstrained is None:
        return None
    if name in (
        "adapt_state.inverse_mass_matrix",
        "adapt_state.mass_matrix_sqrt",
        "adapt_state.mass_matrix_sqrt_inv",
    ):
        return metric_bytes
    head, _, site = name.partition(".")
    if head in ("z", "z_grad", "r"):
        if not site:
            return _total(unconstrained)
        if site in unconstrained:
            return _nbytes(*unconstrained[site])
    return None


def _backend_and_devices(chain_method: Any, num_chains: int) -> Tuple[str, List[int]]:
    """The JAX backend the fit runs on and the ids of the devices it uses.

    The backend is the one JAX actually defaults to, not the requested one, so
    a CPU fit on a machine with GPUs is a CPU fit.
    """
    backend = jax.default_backend()
    devices = jax.local_devices()
    if chain_method == "parallel" and num_chains > 1:
        return backend, [d.id for d in devices[:num_chains]]
    default = jax.config.jax_default_device
    return backend, [getattr(default, "id", devices[0].id)]


def estimate_fit_memory(
    mcmc: Any,
    model_args: tuple = (),
    extra_fields: Sequence[str] = (),
    *,
    shapes: ModelShapes | None = None,
    log_likelihood: bool | None = None,
) -> MemoryEstimate:
    """Estimate the additional memory of ``mcmc.run(key, *model_args)`` followed
    by ``az.from_numpyro(mcmc)``.

    Everything is read from the ``MCMC`` object the fit will run, so the
    estimate cannot drift from the real sampler settings. ``shapes`` skips the
    model trace.
    ``log_likelihood`` defaults to ArviZ's ``data.log_likelihood`` setting,
    which is what ``az.from_numpyro`` uses. When shapes are known, the model's
    gradient is compiled once to add XLA's own count of its temporaries (see
    :func:`compiled_memory_analysis`); if that fails the rest of the estimate
    is kept and the temporaries are reported as unavailable.
    """
    kernel = mcmc.sampler
    chains = int(mcmc.num_chains)
    draws = int(mcmc.num_samples) // int(mcmc.thinning)
    method = mcmc.chain_method if isinstance(mcmc.chain_method, str) else "custom"
    backend, device_ids = _backend_and_devices(method, chains)
    if log_likelihood is None:
        log_likelihood = bool(az.rcParams["data.log_likelihood"])

    base = dict(backend=backend, chain_method=method, num_chains=chains, draws=draws)
    unavailable: List[str] = []
    assumptions: List[str] = []

    algo = getattr(kernel, "_algo", None)
    if algo not in ("NUTS", "HMC") or method == "custom":
        return MemoryEstimate(
            **base,
            unavailable=("all components (unsupported sampler or chain method)",),
        )

    if shapes is None:
        try:
            shapes = trace_model_shapes(getattr(kernel, "model", None), model_args)
        except Exception as e:
            unavailable.append(f"model shapes (trace failed: {type(e).__name__})")
    known = shapes is not None
    latent = shapes.unconstrained if known else {}

    float_size = np.dtype(jax.dtypes.canonicalize_dtype(float)).itemsize
    int_size = np.dtype(jax.dtypes.canonicalize_dtype(int)).itemsize
    dim = sum(math.prod(shape) for shape, _ in latent.values())
    latent_bytes = _total(latent)
    metric_bytes = (
        _metric_elements(getattr(kernel, "_dense_mass", False), latent) * float_size
    )

    # --- diagnostics: the kernel's default fields, then the extra fields -------
    fields = dict.fromkeys(tuple(mcmc._default_fields) + tuple(extra_fields))
    removed = {f[3:] for f in fields if f.startswith("~z.")}
    diag_draw, leaf_draw = 0, [0]  # leaf_draw: bytes per draw of each collected array
    for name in fields:
        if name.startswith("~") or name == "z":
            continue
        size = _state_field_bytes(
            name, latent if known else None, metric_bytes, float_size, int_size
        )
        if size is None:
            unavailable.append(f"diagnostic field '{name}'")
        else:
            diag_draw += size
            leaf_draw.append(size)
    diag_all = chains * draws * diag_draw

    # --- inputs: only *new* copies count --------------------------------------
    parallel = method == "parallel" and chains > 1
    host_inputs = 0  # arrays not yet on a JAX device get a device copy
    device_inputs = 0  # arrays already on a JAX device are only replicated
    seen = set()
    for leaf in jax.tree.leaves(model_args):
        if not _is_array(leaf) or id(leaf) in seen:
            continue
        seen.add(id(leaf))
        size = _nbytes(leaf.shape, jax.dtypes.canonicalize_dtype(leaf.dtype))
        if isinstance(leaf, jax.Array):
            device_inputs += size
        else:
            host_inputs += size
    if host_inputs:
        assumptions.append("NumPy model inputs are copied once to each device used")
    if parallel and device_inputs:
        assumptions.append("model inputs are replicated to each parallel device")

    def inputs(first: bool) -> int:
        return host_inputs + (0 if first else device_inputs)

    inputs_all = sum(inputs(i == 0) for i in range(chains if parallel else 1))

    if not known:
        components = dict.fromkeys(_COMPONENTS)
        components.update(
            {"Input copies": inputs_all, "Sampling diagnostics": diag_all}
        )
        return MemoryEstimate(
            **base, components=components, unavailable=tuple(unavailable)
        )

    # --- per-chain allocations -----------------------------------------------
    sites = [_nbytes(*s) for name, s in shapes.posterior.items() if name not in removed]
    sample_draw = sum(sites)
    loglik_draw = _total(shapes.log_likelihood) if log_likelihood else 0
    collection = draws * (sample_draw + diag_draw)  # K
    # HMCState and HMCAdaptState scalars: 9 floats, 5 ints, a bool, two keys.
    scalars = (9 + (algo == "HMC")) * float_size + 5 * int_size + 1 + 16
    adaptation = 4 * metric_bytes + dim * float_size
    retained_state = 2 * latent_bytes + scalars + adaptation  # last_state (r dropped)
    sampler = 3 * latent_bytes + scalars
    if algo == "NUTS":
        depth = getattr(kernel, "_max_tree_depth", 10)
        depth = max(depth) if isinstance(depth, tuple) else int(depth)
        tree = (2 * depth + 2 * 9 + 3) * dim * float_size
    else:
        tree = 3 * dim * float_size  # one velocity-verlet integrator state
    working = sampler + adaptation + tree
    temporaries = None
    try:
        temporaries = compiled_memory_analysis(kernel.model, model_args, shapes)["temp"]
        working += temporaries
    except Exception as e:
        unavailable.append(f"model and gradient temporaries ({type(e).__name__})")

    # --- phases ----------------------------------------------------------------
    samples_all = chains * draws * sample_draw
    loglik_all = chains * draws * loglik_draw
    # The log likelihood reads MCMC._get_states_flat(), a reshaped copy of
    # everything collected, on one device (the first, for parallel chains).
    conversion_copies = diag_all + (chains * collection if log_likelihood else 0)
    # jnp.stack first copies every chain of the array it is stacking.
    largest = chains * draws * max(sites + leaf_draw)
    stacked = method == "sequential" and chains > 1  # jnp.stack, last states too

    def device_phases(n_chains: int, concurrent: int, copies: int, first: bool):
        """Phases of one device holding ``n_chains`` chains, ``concurrent`` at a
        time, whose finalisation makes ``copies`` extra copies of its results."""
        run = (
            inputs(first)
            + n_chains * collection
            + concurrent * working
            + (n_chains - concurrent) * retained_state
        )
        held = inputs(first) + n_chains * (collection + retained_state)
        final = held + copies * n_chains * collection
        if stacked:
            final += n_chains * retained_state + largest
        return {
            "warmup": run,
            "sampling": run,
            "finalisation": final,
            "conversion": held,
        }

    if parallel:
        per_device = [device_phases(1, 1, 0, i == 0) for i in range(chains)]
        assumptions.append(
            "parallel chains are gathered onto the first device for the log likelihood"
        )
    else:
        concurrent = chains if method == "vectorized" else 1
        per_device = [device_phases(chains, concurrent, 1, True)]
    per_device[0]["conversion"] += conversion_copies + loglik_all
    if parallel and log_likelihood:  # shards are copied to one device, then joined
        per_device[0]["conversion"] += 2 * chains * collection

    # Host-side copies made by ArviZ: none for one CPU device (zero-copy views),
    # a gather for chains spread over devices, a transfer for GPU arrays.
    host_copy = 0
    if backend != "cpu":
        host_copy = samples_all + diag_all + loglik_all
    elif parallel:
        host_copy = samples_all + diag_all

    pools: Dict[str, Dict[str, int]] = {}
    retained: Dict[str, int] = {}
    if backend == "cpu":
        pools["host"] = {p: sum(d[p] for d in per_device) for p in PHASES}
        pools["host"]["conversion"] += host_copy
        retained["host"] = chains * collection + loglik_all + host_copy
    else:
        pools["host"] = dict.fromkeys(PHASES, 0)
        pools["host"]["conversion"] = host_copy
        retained["host"] = host_copy
        for device_id, phases in zip(device_ids, per_device, strict=True):
            pools[f"gpu:{device_id}"] = phases
            retained[f"gpu:{device_id}"] = (1 if parallel else chains) * collection

    running = 1 if method == "sequential" else chains
    values = (
        inputs_all,
        samples_all,
        diag_all,
        running * sampler,
        running * adaptation,
        running * tree,
        loglik_all,
        0
        if parallel
        else chains * collection + stacked * (chains * retained_state + largest),
        conversion_copies
        + host_copy
        + (2 * chains * collection if parallel and log_likelihood else 0),
    )
    components = dict(zip(_COMPONENTS, values, strict=True))
    if temporaries is not None:
        components[COMPILED_TEMPORARIES] = running * temporaries
    # Measured on CPU only, so no likely estimate is given for GPU fits.
    allowance = None
    if backend == "cpu":
        allowance = COMPILE_ALLOWANCE
        if method == "sequential":
            allowance += (chains - 1) * COMPILE_ALLOWANCE_PER_EXTRA_SEQUENTIAL_CHAIN
    return MemoryEstimate(
        **base,
        compile_allowance=allowance,
        components=components,
        pools=pools,
        retained=retained,
        assumptions=tuple(assumptions),
        unavailable=tuple(unavailable),
    )


_COMPONENTS = (
    "Input copies",
    "Posterior and collection",
    "Sampling diagnostics",
    "Sampler state",
    "Mass matrix and adaptation",
    "Trajectory buffers (NUTS tree / integrator)",
    "Log likelihood",
    "Chain-stacking copy (transient)",
    "Conversion copies",
)


# --------------------------------------------------------------------------- #
# machine statistics
# --------------------------------------------------------------------------- #


def _query_nvidia_smi() -> List[Dict[str, Any]]:
    """One row per physical NVIDIA GPU: index, uuid and memory in bytes."""
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=_NVIDIA_SMI_TIMEOUT,
        check=True,
    ).stdout
    rows = []
    for line in out.strip().splitlines():
        index, uuid, total, used, free = (part.strip() for part in line.split(","))
        rows.append(
            {
                "index": int(index),
                "uuid": uuid,
                "total": int(total) * MIB,
                "used": int(used) * MIB,
                "free": int(free) * MIB,
            }
        )
    return rows


def _match_gpu(device_id: int, rows: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    """The physical GPU behind a JAX device id, or None if it is ambiguous.

    JAX numbers the devices CUDA exposes. ``CUDA_VISIBLE_DEVICES`` selects and
    reorders them, and CUDA's default enumeration is fastest-first rather than
    ``nvidia-smi``'s PCI bus order, so an index is trusted only for a single
    GPU or with ``CUDA_DEVICE_ORDER=PCI_BUS_ID``; UUIDs are always trusted.
    """
    index_ok = len(rows) == 1 or os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        token = str(device_id)
    else:
        tokens = [t.strip() for t in visible.split(",") if t.strip()]
        if not 0 <= device_id < len(tokens):
            return None
        token = tokens[device_id]
    if token.isdigit():
        if not index_ok:
            return None
        return next((r for r in rows if r["index"] == int(token)), None)
    matches = [r for r in rows if r["uuid"].startswith(token)]
    return matches[0] if len(matches) == 1 else None


def _reusable_allocator_bytes(device_id: int) -> Tuple[int | None, int | None]:
    """``(reusable, headroom)`` of this process's JAX allocator on a device.

    ``reusable`` is memory the allocator already holds but is not using;
    ``headroom`` is how far live allocations are below its limit. Both are
    None when JAX does not report them.
    """
    device = next(d for d in jax.local_devices() if d.id == device_id)
    stats = device.memory_stats() or {}
    in_use, pool = stats.get("bytes_in_use"), stats.get("pool_bytes")
    if not isinstance(in_use, int) or not isinstance(pool, int):
        return None, None
    limit = stats.get("bytes_limit")
    headroom = max(limit - in_use, 0) if isinstance(limit, int) and limit > 0 else None
    return max(pool - in_use, 0), headroom


def _gpu_stats(device_id: int, rows: List[Dict[str, Any]] | None) -> PoolStats:
    row = _match_gpu(device_id, rows) if rows else None
    if row is None:
        return PoolStats(complete=False, note="unavailable")
    free = row["free"]
    try:
        reusable, headroom = _reusable_allocator_bytes(device_id)
    except Exception:
        reusable, headroom = None, None
    if reusable is not None:
        available = free + reusable
        if headroom is not None:
            available = min(available, headroom)
        return PoolStats(row["total"], row["used"], available)
    if os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") == "platform":
        return PoolStats(row["total"], row["used"], free)  # no pool to reuse
    return PoolStats(
        row["total"],
        row["used"],
        free,
        complete=False,
        note="memory reserved by this process's JAX allocator may be reusable",
    )


def get_memory_stats(device_ids: Sequence[int] = ()) -> MemoryStats:
    """Current host RAM and, for each given JAX GPU device id, VRAM.

    Never raises: anything that cannot be read is reported as unavailable.
    Host figures are for the whole machine (container limits are not read).
    """
    host, rss = PoolStats(note="unavailable"), None
    try:
        vm = psutil.virtual_memory()
        host = PoolStats(total=vm.total, used=vm.used, available=vm.available)
        rss = psutil.Process().memory_info().rss
    except Exception:
        pass

    devices: Dict[int, PoolStats] = {}
    if device_ids:
        try:
            rows = _query_nvidia_smi()
        except Exception:
            rows = None
        for device_id in device_ids:
            try:
                devices[device_id] = _gpu_stats(device_id, rows)
            except Exception:
                devices[device_id] = PoolStats(complete=False, note="unavailable")
    return MemoryStats(host=host, process_rss=rss, devices=devices)


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #


def _fmt(n: int | None) -> str:
    if n is None:
        return "unavailable"
    if n >= GIB / 10:
        return f"{n / GIB:.1f} GiB"
    return f"{n / MIB:.1f} MiB"


def _pool_label(pool: str) -> str:
    return "RAM" if pool == "host" else f"VRAM on {pool.replace(':', '')}"


def _warnings(estimate: MemoryEstimate, stats: MemoryStats) -> List[Tuple[str, str]]:
    """``(short, full)`` text per pool whose minimum or likely estimate exceeds
    its available memory."""
    out = []
    for pool in estimate.pools:
        if pool == "host":
            pool_stats = stats.host
        else:
            pool_stats = stats.devices.get(int(pool.split(":")[1]), PoolStats())
        peak = estimate.peak(pool)
        if peak is None or pool_stats.available is None:
            continue
        size, phase = peak
        likely = estimate.likely(pool)
        available, label = pool_stats.available, _pool_label(pool)
        also_likely = (
            f" The likely estimate {LIKELY_BASIS} is {_fmt(likely)}."
            if likely is not None
            else ""
        )
        if size > available and not pool_stats.complete:
            short = f"min. est. +{_fmt(size)} exceeds {_fmt(available)} free {label} (incomplete)"
            full = (
                f"Minimum estimate of additional memory ({_fmt(size)}) "
                f"exceeds free {label} ({_fmt(available)}) by approximately "
                f"{_fmt(size - available)}, but {pool_stats.note}: comparison incomplete."
            )
        elif estimate.retained.get(pool, 0) > available:
            short = f"results alone exceed {_fmt(available)} available {label}"
            full = (
                f"The fit's results alone ({_fmt(estimate.retained[pool])} held at once) "
                f"exceed available {label} ({_fmt(available)}) by approximately "
                f"{_fmt(estimate.retained[pool] - available)}; the minimum estimate "
                f"of additional memory is {_fmt(size)}." + also_likely
            )
        elif size > available:
            short = (
                f"min. est. +{_fmt(size)} exceeds {_fmt(available)} available {label}"
            )
            full = (
                f"Minimum estimate of additional memory ({_fmt(size)}) "
                f"exceeds available {label} ({_fmt(available)}) by approximately "
                f"{_fmt(size - available)}." + also_likely
            )
        elif likely is not None and likely > available:
            short = f"likely est. +{_fmt(likely)} exceeds {_fmt(available)} available {label}"
            full = (
                f"Likely estimate of additional memory {LIKELY_BASIS} ({_fmt(likely)}: "
                f"minimum estimate {_fmt(size)} plus compile allowance "
                f"{_fmt(estimate.compile_allowance)}) exceeds available {label} "
                f"({_fmt(available)}) by approximately {_fmt(likely - available)}."
            )
        else:
            continue
        out.append((short, full))
    return out


def _save_details(details: List[str], display: Any | None) -> None:
    """Keep the component breakdown out of the on-screen log but in the run's
    log file and the display's saved logs (its ``all_logs``)."""
    saved = getattr(display, "all_logs", None)
    if not isinstance(saved, list):
        for line in details:
            logger.debug(line)
        return
    for line in details:
        log_to_file(line)
    now = datetime.datetime.now().strftime("%H:%M:%S")
    saved.extend(f"[{now}] {now} - INFO - {line}" for line in details)


def _stats_line(s: PoolStats, free_word: str = "available") -> str:
    if s.total is None:
        return "unavailable"
    return f"{_fmt(s.available)} {free_word} of {_fmt(s.total)} ({_fmt(s.used)} used)"


def report_fit_memory(
    mcmc: Any,
    model_args: tuple = (),
    extra_fields: Sequence[str] = (),
    display: Any | None = None,
) -> None:
    """Log the memory preflight for a fit and pin a summary to the display.

    Advisory only: this never raises, never asks for input and changes nothing
    about the fit. The report goes through the normal logger (so it is captured
    with the stage logs); the per-component breakdown is not shown on screen and
    goes only into the display's saved logs; a compact summary is written to fixed fields of the
    display's statistics panel, overwriting those of any previous fit.
    """
    try:
        estimate = estimate_fit_memory(mcmc, model_args, extra_fields)
        gpu_ids = [int(p.split(":")[1]) for p in estimate.pools if p != "host"]
        stats = get_memory_stats([i for i in gpu_ids if i >= 0])
        warnings = _warnings(estimate, stats)
        lines, details, fields = _render(estimate, stats, warnings)
    except Exception as e:  # the preflight must never stop a fit
        logger.warning(f"Memory preflight unavailable ({e}). Continuing with the fit.")
        fields = {
            STAT_STATUS: "Preflight unavailable",
            STAT_ESTIMATE: "unavailable",
            STAT_HOST: "unavailable",
            STAT_DEVICES: "unavailable",
        }
        warnings, lines, details = [], [], []

    for line in lines:
        logger.info(line)
    _save_details(details, display)
    for _, warning in warnings:
        logger.warning(f"Memory preflight: {warning} Continuing automatically.")
    if display is not None:
        try:
            display.update_stats(fields)
        except Exception:
            pass


def _render(
    estimate: MemoryEstimate, stats: MemoryStats, warnings: List[Tuple[str, str]]
) -> Tuple[List[str], List[str], Dict[str, str]]:
    """Report lines shown in the log, the component breakdown that is only saved
    with the stage logs, and the compact statistics-panel fields."""
    gpu = estimate.backend != "cpu"
    lines = [
        f"Memory preflight | Backend: {estimate.backend.upper()} | "
        f"Chains: {estimate.num_chains} | {estimate.chain_method.capitalize()} | "
        f"Draws kept per chain: {estimate.draws}",
        f"  Host RAM: {_stats_line(stats.host)}"
        + (
            f"; this process uses {_fmt(stats.process_rss)}"
            if stats.process_rss
            else ""
        ),
    ]
    device_parts = []
    for device_id, s in stats.devices.items():
        text = _stats_line(s, "usable" if s.complete else "free")
        if s.note and s.total is not None:
            text += f" [{s.note}]"
        lines.append(f"  GPU {device_id} VRAM: {text}")
        device_parts.append(f"gpu{device_id}: {_stats_line(s, 'free')}")
    if gpu and not stats.devices:
        lines.append("  GPU VRAM: unavailable")

    details = ["  Estimated additional memory for the fit:"]
    for name, size in estimate.components.items():
        details.append(f"    {name}: {_fmt(size)}")
    estimate_parts = []
    for pool in estimate.pools:
        size, phase = estimate.peak(pool)
        label = _pool_label(pool)
        lines.append(f"  Minimum estimate ({label}): {_fmt(size)}")
        details.append(
            f"    Minimum estimate ({label}): dominant phase {PHASES[phase]}; "
            f"{_fmt(estimate.retained.get(pool))} of results held at the end"
        )
        likely = estimate.likely(pool)
        part = f"{pool.replace(':', '')} min +{_fmt(size)} ({phase})"
        if likely is not None:
            lines.append(f"  Likely estimate ({label}): {_fmt(likely)} {LIKELY_NOTE}")
            details.append(
                f"    Likely estimate ({label}): minimum estimate + compile "
                f"allowance of {_fmt(estimate.compile_allowance)} for JAX compilation"
            )
            part += f", likely +{_fmt(likely)}"
        estimate_parts.append(part)
    if not estimate.pools:
        lines.append("  Minimum estimate: unavailable")
    elif gpu:
        lines.append(f"  {GPU_PEAK_NOTE}")
    if estimate.unavailable:
        lines.append("  Unavailable: " + "; ".join(estimate.unavailable))
    if estimate.assumptions:
        lines.append("  Assumptions: " + "; ".join(estimate.assumptions))
    incomplete = gpu and (
        not stats.devices or any(not s.complete for s in stats.devices.values())
    )
    if warnings:
        status = "WARNING: " + "; ".join(short for short, _ in warnings)
    elif not estimate.pools:
        status = "Estimate unavailable"
    elif stats.host.available is None or incomplete:
        status = "Capacity comparison incomplete"
    else:
        status = "No estimated exceedance (not a guarantee)"
    fields = {
        STAT_STATUS: status,
        STAT_ESTIMATE: " | ".join(estimate_parts) or "unavailable",
        STAT_HOST: _stats_line(stats.host),
        STAT_DEVICES: " | ".join(device_parts)
        or ("unavailable" if gpu else "not used (CPU fit)"),
    }
    return lines, details, fields
