"""Incremental save of inference data detects content changes (issue #109).

Whether ``inference_data.nc`` was rewritten is asserted with a spy on
``InferenceData.to_netcdf`` and by reloading the file, never by modification
times. All files are real h5netcdf files.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
import xarray as xr
from arviz import InferenceData

from hibayes import _idata_fingerprint as fpmod
from hibayes._idata_fingerprint import (
    SIDECAR_NAME,
    FileIdentity,
    UnsupportedForFingerprint,
    fingerprint_idata,
    read_sidecar,
)
from hibayes.analysis_state import ModelAnalysisState
from hibayes.model import ModelConfig

NC = "inference_data.nc"
TMP_NC = "inference_data.tmp.nc"
SIDECAR_TMP = SIDECAR_NAME + ".tmp"


def _dummy_model(features):
    pass


def make_posterior(seed: int = 0, aux: bool = False) -> xr.Dataset:
    rng = np.random.default_rng(seed)
    ds = xr.Dataset(
        {
            "mu": (("chain", "draw"), rng.normal(size=(2, 6))),
            "sigma": (("chain", "draw"), rng.normal(size=(2, 6))),
            "count": (("draw",), np.arange(6)),
        },
        coords={"chain": [0, 1], "draw": np.arange(6)},
    )
    if aux:  # a non-index coordinate
        ds = ds.assign_coords(aux=("draw", np.arange(6) * 10.0))
    return ds


def make_idata(seed: int = 0, aux: bool = False) -> InferenceData:
    prior = xr.Dataset({"mu": (("chain", "draw"), np.zeros((1, 3)))})
    return InferenceData(posterior=make_posterior(seed, aux), prior=prior)


def make_state(idata: InferenceData | None = None, fitted: bool = True):
    return ModelAnalysisState(
        model=_dummy_model,
        model_config=ModelConfig(),
        inference_data=make_idata() if idata is None else idata,
        is_fitted=fitted,
    )


@pytest.fixture
def spy(monkeypatch) -> list:
    """Record every ``InferenceData.to_netcdf`` call."""
    calls: list = []
    original = InferenceData.to_netcdf

    def to_netcdf(self, *args, **kwargs):
        calls.append(args[0] if args else kwargs.get("filename"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(InferenceData, "to_netcdf", to_netcdf)
    return calls


def save(state, path: Path, spy: list, incremental: bool = True) -> int:
    """Save and return how many times the inference data was serialised."""
    before = len(spy)
    state.save(path, incremental=incremental)
    return len(spy) - before


def read_nc(path: Path) -> InferenceData:
    """Read the file on disk fully into memory, independent of any open state."""
    idata = InferenceData.from_netcdf(path / NC)
    for group in idata.groups():
        getattr(idata, group).load()
    return idata


def assert_same_data(actual: InferenceData, expected: InferenceData) -> None:
    assert sorted(actual.groups()) == sorted(expected.groups())
    for group in expected.groups():
        a, e = getattr(actual, group), getattr(expected, group)
        assert set(a.variables) == set(e.variables), group
        assert set(a.coords) == set(e.coords), group
        for name in e.variables:
            av, ev = a[name].values, e[name].values
            assert a[name].dims == e[name].dims, name
            if ev.dtype.kind in "OU":
                assert av.tolist() == ev.tolist(), name
            else:
                assert av.dtype == ev.dtype, name
                np.testing.assert_array_equal(av, ev, err_msg=name)


def assert_disk_matches(state, path: Path) -> None:
    assert_same_data(read_nc(path), state.inference_data)


def assert_stable(state, path: Path, spy: list) -> None:
    """The sidecar describes the file and a further incremental save skips."""
    baseline = read_sidecar(path / NC)
    assert baseline is not None
    assert baseline.fingerprint == fingerprint_idata(state.inference_data)
    assert state._idata_baseline == baseline
    assert save(state, path, spy) == 0


def assert_always_rewrites(state, path: Path, spy: list) -> None:
    """Unfingerprintable data: every incremental save rewrites, no sidecar."""
    with pytest.raises(UnsupportedForFingerprint):
        fingerprint_idata(state.inference_data)
    for _ in range(2):
        assert save(state, path, spy) == 1
        assert not (path / SIDECAR_NAME).exists()
        assert state._idata_baseline is None


@pytest.fixture
def saved(tmp_path, spy):
    """A state saved once, with its sidecar in place."""
    state = make_state()
    path = tmp_path / "model"
    assert save(state, path, spy, incremental=False) == 1
    assert (path / SIDECAR_NAME).exists()
    return state, path


# --------------------------------------------------------------------------- #
# Must rewrite
# --------------------------------------------------------------------------- #


def _refit(state):
    state.inference_data = make_idata(seed=1)


def _reassign_variable(state):
    post = state.inference_data.posterior
    post["mu"] = post["mu"] + 1.0


def _write_element_in_place(state):
    state.inference_data.posterior["mu"].values[1, 3] = 99.0


def _change_shape(state):
    idata = state.inference_data
    idata.posterior = idata.posterior.isel(draw=slice(0, 4))


def _change_dtype(state):
    post = state.inference_data.posterior
    post["count"] = post["count"].astype("int32")


def _change_variable_attr(state):
    state.inference_data.posterior["mu"].attrs["note"] = "changed"


def _change_group_attr(state):
    state.inference_data.posterior.attrs["note"] = "changed"


def _change_root_attr(state):
    state.inference_data.attrs["note"] = "changed"


def _add_group(state):
    state.inference_data.add_groups(
        predictions=xr.Dataset({"y": (("obs",), np.arange(3.0))})
    )


def _remove_group(state):
    del state.inference_data.prior


def _remove_variable(state):
    idata = state.inference_data
    idata.posterior = idata.posterior.drop_vars("sigma")


def _promote_coordinate(state):
    idata = state.inference_data
    idata.posterior = idata.posterior.set_coords("count")


MUTATIONS: list[Callable] = [
    _refit,
    _reassign_variable,
    _write_element_in_place,
    _change_shape,
    _change_dtype,
    _change_variable_attr,
    _change_group_attr,
    _change_root_attr,
    _add_group,
    _remove_group,
    _remove_variable,
    _promote_coordinate,
]


@pytest.mark.parametrize("mutate", MUTATIONS, ids=lambda f: f.__name__.lstrip("_"))
def test_change_forces_rewrite(saved, spy, mutate):
    state, path = saved
    before = fingerprint_idata(state.inference_data)
    mutate(state)
    assert fingerprint_idata(state.inference_data) != before

    assert save(state, path, spy) == 1
    assert_disk_matches(state, path)
    assert_stable(state, path, spy)


@pytest.mark.parametrize("mutate", MUTATIONS, ids=lambda f: f.__name__.lstrip("_"))
def test_change_on_a_reloaded_state_forces_rewrite(saved, spy, mutate):
    _, path = saved
    state = ModelAnalysisState.load(path)
    assert save(state, path, spy) == 0
    mutate(state)

    assert save(state, path, spy) == 1
    assert_disk_matches(state, path)
    assert_stable(state, path, spy)


def test_attr_changes_reach_the_file(saved, spy):
    state, path = saved
    _change_variable_attr(state)
    _change_group_attr(state)
    _change_root_attr(state)
    assert save(state, path, spy) == 1
    on_disk = read_nc(path)
    assert on_disk.posterior["mu"].attrs["note"] == "changed"
    assert on_disk.posterior.attrs["note"] == "changed"
    assert on_disk.attrs["note"] == "changed"


def test_demoted_coordinate_forces_rewrite(tmp_path, spy):
    state = make_state(make_idata(aux=True))
    path = tmp_path / "model"
    assert save(state, path, spy) == 1
    assert "aux" in read_nc(path).posterior.coords

    idata = state.inference_data
    idata.posterior = idata.posterior.reset_coords("aux")
    assert save(state, path, spy) == 1
    on_disk = read_nc(path).posterior
    assert "aux" in on_disk.data_vars and "aux" not in on_disk.coords
    assert_stable(state, path, spy)


def test_coordinates_encoding_change_forces_rewrite(tmp_path, spy):
    state = make_state(make_idata(aux=True))
    path = tmp_path / "model"
    assert save(state, path, spy) == 1
    state.inference_data.posterior["mu"].encoding["coordinates"] = "aux"
    assert save(state, path, spy) == 1
    assert_stable(state, path, spy)
    state.inference_data.posterior["mu"].encoding["coordinates"] = "chain aux"
    assert save(state, path, spy) == 1
    assert_stable(state, path, spy)


def test_non_index_coordinate_costs_one_rewrite_after_reload(tmp_path, spy):
    """xarray records non-index coordinates in a ``coordinates`` encoding on reload.

    That encoding is part of the fingerprint, so a fresh fit with such a
    coordinate fingerprints differently once reloaded: the first save after a
    reload rewrites (safe, never stale), and it is stable from then on.
    """
    state = make_state(make_idata(aux=True))
    path = tmp_path / "model"
    assert save(state, path, spy) == 1
    assert save(state, path, spy) == 0

    loaded = ModelAnalysisState.load(path)
    assert loaded.inference_data.posterior["mu"].encoding["coordinates"] == "aux"
    assert save(loaded, path, spy) == 1
    assert_stable(loaded, path, spy)
    again = ModelAnalysisState.load(path)
    assert save(again, path, spy) == 0
    np.testing.assert_array_equal(
        again.inference_data.posterior["aux"].values, np.arange(6) * 10.0
    )


def test_save_to_a_second_directory_rewrites(saved, spy, tmp_path):
    state, path_a = saved
    path_b = tmp_path / "other"
    assert save(state, path_b, spy) == 1
    assert_disk_matches(state, path_b)
    assert_stable(state, path_b, spy)
    # The baseline now describes B, so A is rewritten rather than trusted.
    assert save(state, path_a, spy) == 1


def test_stale_file_in_a_second_directory_is_replaced(saved, spy, tmp_path):
    state, path_a = saved
    path_b = tmp_path / "other"
    other = make_state(make_idata(seed=5))
    other.save(path_b)
    spy.clear()

    assert save(state, path_b, spy) == 1
    assert_disk_matches(state, path_b)


def test_deleted_target_is_rewritten(saved, spy):
    state, path = saved
    (path / NC).unlink()
    assert save(state, path, spy) == 1
    assert_disk_matches(state, path)
    assert_stable(state, path, spy)


def test_externally_replaced_target_is_rewritten(saved, spy, tmp_path):
    """Same size and restored mtime, different content: still rewritten."""
    state, path = saved
    target = path / NC
    st = os.stat(target)

    # A different fit with the same layout serialises to the same size.
    other_dir = tmp_path / "other"
    make_state(make_idata(seed=7)).save(other_dir)
    spy.clear()
    assert os.stat(other_dir / NC).st_size == st.st_size
    os.replace(other_dir / NC, target)
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(target).st_size == st.st_size
    assert os.stat(target).st_mtime_ns == st.st_mtime_ns

    assert save(state, path, spy) == 1
    assert_disk_matches(state, path)
    assert_stable(state, path, spy)


# --------------------------------------------------------------------------- #
# Must not rewrite
# --------------------------------------------------------------------------- #


def test_repeated_saves_do_not_rewrite(saved, spy):
    state, path = saved
    before = (path / NC).read_bytes()
    for _ in range(3):
        assert save(state, path, spy) == 0
    assert (path / NC).read_bytes() == before
    # A non-incremental save always writes.
    assert save(state, path, spy, incremental=False) == 1


def test_first_incremental_save_writes(tmp_path, spy):
    state = make_state()
    path = tmp_path / "model"
    assert save(state, path, spy) == 1
    assert_stable(state, path, spy)


def _dtype_values(dtype: str) -> np.ndarray:
    if dtype.startswith("float"):
        values = np.array([[0.5, np.nan, -1.25], [np.inf, 3.0, np.nan]])
        return values.astype(dtype)
    if dtype == "bool":
        return np.array([[True, False, True], [False, False, True]])
    if dtype == "U":
        return np.array([["é", "", "abc"], ["x", "yy", "日本"]])
    if dtype == "object_str":
        return np.array([["é", "", "abc"], ["x", "yy", "日本"]], dtype=object)
    info = np.iinfo(dtype)
    return np.array([[info.min, 0, info.max], [1, 2, 3]], dtype=dtype)


ALLOWED_DTYPES = [
    "float16",
    "float32",
    "float64",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "bool",
    "U",
    "object_str",
]


@pytest.mark.parametrize("dtype", ALLOWED_DTYPES)
def test_allowed_dtypes_round_trip_without_rewrite(tmp_path, spy, dtype):
    values = _dtype_values(dtype)
    ds = xr.Dataset(
        {"x": (("chain", "draw"), values), "scalar": ((), values[0, 0])},
        coords=None
        if dtype in ("bool", "float16")  # pandas indexes support neither
        else {"chain": [0, 1], "draw": values[0]},
    )
    state = make_state(InferenceData(posterior=ds))
    path = tmp_path / "model"
    assert save(state, path, spy) == 1

    loaded = ModelAnalysisState.load(path)
    sidecar = read_sidecar(path / NC)
    assert sidecar is not None
    assert fingerprint_idata(loaded.inference_data) == sidecar.fingerprint
    assert save(loaded, path, spy) == 0

    got = loaded.inference_data.posterior["x"].values
    if dtype in ("U", "object_str"):
        assert got.tolist() == values.tolist()
    else:
        assert got.dtype == values.dtype
        np.testing.assert_array_equal(got, values)
    # Reading the values does not make the next save rewrite either.
    assert save(loaded, path, spy) == 0


ATTR_VALUES = {
    "str": "hello é",
    "empty_str": "",
    "int": 3,
    "negative_int": -(2**40),
    "np_int32": np.int32(7),
    "float": 1.5,
    "nan": float("nan"),
    "np_float32": np.float32(0.1),
    "int_list": [1, 2, 3],
    "float_list": [1.5, float("inf")],
    "str_list": ["a", "bc"],
    "tuple": (4, 5),
    "array": np.array([1.0, 2.0]),
    "singleton_int": [7],
    "singleton_float": (2.5,),
    "singleton_str": ["only"],
    "singleton_array": np.array([9]),
}


@pytest.mark.parametrize("name", sorted(ATTR_VALUES))
def test_allowed_attrs_round_trip_without_rewrite(tmp_path, spy, name):
    value = ATTR_VALUES[name]
    idata = make_idata()
    idata.attrs["a"] = value
    idata.posterior.attrs["a"] = value
    idata.posterior["mu"].attrs["a"] = value
    state = make_state(idata)
    path = tmp_path / "model"
    assert save(state, path, spy) == 1

    loaded = ModelAnalysisState.load(path)
    assert (
        fingerprint_idata(loaded.inference_data) == read_sidecar(path / NC).fingerprint
    )
    assert save(loaded, path, spy) == 0

    expected = np.asarray(value)
    for got in (
        loaded.inference_data.attrs["a"],
        loaded.inference_data.posterior.attrs["a"],
        loaded.inference_data.posterior["mu"].attrs["a"],
    ):
        got = np.asarray(got)
        assert got.ravel().tolist() == expected.ravel().tolist() or (
            np.isnan(expected).all() and np.isnan(got).all()
        )


def test_default_arviz_group_attrs_round_trip(tmp_path, spy):
    import arviz as az

    idata = az.from_dict(
        posterior={"mu": np.random.default_rng(0).normal(size=(2, 10))},
        log_likelihood={"obs": np.zeros((2, 10, 3))},
        observed_data={"obs": np.array([0, 1, 1])},
    )
    state = make_state(idata)
    path = tmp_path / "model"
    assert save(state, path, spy) == 1
    loaded = ModelAnalysisState.load(path)
    assert loaded._idata_baseline is not None
    assert save(loaded, path, spy) == 0


def test_reading_a_lazy_variable_does_not_force_rewrite(saved, spy):
    _, path = saved
    loaded = ModelAnalysisState.load(path)
    var = loaded.inference_data.posterior["mu"].variable
    assert not var._in_memory
    expected = make_posterior()["mu"].values
    np.testing.assert_array_equal(
        loaded.inference_data.posterior["mu"].values, expected
    )
    assert save(loaded, path, spy) == 0


def test_storage_encoding_change_does_not_force_rewrite(saved, spy):
    state, path = saved
    state.inference_data.posterior["mu"].encoding["zlib"] = False
    assert save(state, path, spy) == 0

    loaded = ModelAnalysisState.load(path)
    assert loaded.inference_data.posterior["mu"].encoding["zlib"] is True
    loaded.inference_data.posterior["mu"].encoding["zlib"] = False
    loaded.inference_data.posterior["mu"].encoding["complevel"] = 1
    assert save(loaded, path, spy) == 0


def test_untouched_variables_stay_lazy_after_a_no_change_save(saved, spy):
    _, path = saved
    loaded = ModelAnalysisState.load(path)
    assert save(loaded, path, spy) == 0
    post = loaded.inference_data.posterior
    for name in ("mu", "sigma", "count"):
        assert not post[name].variable._in_memory, name


# --------------------------------------------------------------------------- #
# Lazy change detection
# --------------------------------------------------------------------------- #


def test_lazily_reversed_draws_are_detected(saved, spy):
    _, path = saved
    original = make_posterior()
    loaded = ModelAnalysisState.load(path)
    post = loaded.inference_data.posterior
    reversed_ = post.isel(draw=slice(None, None, -1)).assign_coords(
        draw=original["draw"].values
    )
    assert not reversed_["mu"].variable._in_memory
    loaded.inference_data.posterior = reversed_

    assert save(loaded, path, spy) == 1
    on_disk = read_nc(path).posterior
    np.testing.assert_array_equal(on_disk["mu"].values, original["mu"].values[:, ::-1])
    np.testing.assert_array_equal(on_disk["draw"].values, original["draw"].values)


def test_lazy_variable_swap_is_detected(saved, spy):
    _, path = saved
    original = make_posterior()
    loaded = ModelAnalysisState.load(path)
    post = loaded.inference_data.posterior
    swapped = post.assign(mu=post["sigma"].variable, sigma=post["mu"].variable)
    assert not swapped["mu"].variable._in_memory
    loaded.inference_data.posterior = swapped

    assert save(loaded, path, spy) == 1
    on_disk = read_nc(path).posterior
    np.testing.assert_array_equal(on_disk["mu"].values, original["sigma"].values)
    np.testing.assert_array_equal(on_disk["sigma"].values, original["mu"].values)


def test_element_assignment_on_a_lazy_variable_is_detected(saved, spy):
    _, path = saved
    original = make_posterior()
    loaded = ModelAnalysisState.load(path)
    assert not loaded.inference_data.posterior["mu"].variable._in_memory
    loaded.inference_data.posterior["mu"][0, 2] = 123.0

    assert save(loaded, path, spy) == 1
    expected = original["mu"].values.copy()
    expected[0, 2] = 123.0
    np.testing.assert_array_equal(read_nc(path).posterior["mu"].values, expected)


# --------------------------------------------------------------------------- #
# Lazy hash memo: unchanged lazy variables are not re-read on later saves
# --------------------------------------------------------------------------- #

LAZY_VARIABLES = 4  # posterior mu, sigma, count and prior mu; coords are indexes


@pytest.fixture
def lazy_reads(monkeypatch) -> list:
    """Record each data hash computed for a variable that is not in memory."""
    reads: list = []
    for name in ("_hash_raw", "_hash_strings"):
        original = getattr(fpmod, name)

        def hashed(var, dtype, _original=original):
            if not var._in_memory:
                reads.append(var.dims)
            return _original(var, dtype)

        monkeypatch.setattr(fpmod, name, hashed)
    return reads


@pytest.fixture
def memoised(saved, spy, lazy_reads):
    """A reloaded state saved once, so every lazy variable is in the memo."""
    _, path = saved
    loaded = ModelAnalysisState.load(path)
    assert save(loaded, path, spy) == 0
    assert len(lazy_reads) == LAZY_VARIABLES
    assert len(loaded._idata_hash_memo) == LAZY_VARIABLES
    lazy_reads.clear()
    return loaded, path


def test_later_saves_of_a_loaded_state_read_no_lazy_data(memoised, spy, lazy_reads):
    """Fails if an xarray change stops untouched lazy variables being recognised."""
    loaded, path = memoised
    for _ in range(3):
        assert save(loaded, path, spy) == 0
    assert lazy_reads == []
    assert len(loaded._idata_hash_memo) == LAZY_VARIABLES
    assert_disk_matches(loaded, path)


def test_memo_survives_a_rewrite(memoised, spy, lazy_reads):
    loaded, path = memoised
    loaded.inference_data.posterior.attrs["note"] = "changed"
    assert save(loaded, path, spy) == 1
    assert save(loaded, path, spy) == 0
    assert lazy_reads == []
    assert read_nc(path).posterior.attrs["note"] == "changed"
    assert_disk_matches(loaded, path)


def test_memoised_element_assignment_is_detected(memoised, spy):
    loaded, path = memoised
    loaded.inference_data.posterior["mu"][0, 2] = 123.0
    # The trap: xarray still reports the variable as not in memory.
    assert not loaded.inference_data.posterior["mu"].variable._in_memory

    assert save(loaded, path, spy) == 1
    expected = make_posterior()["mu"].values.copy()
    expected[0, 2] = 123.0
    np.testing.assert_array_equal(read_nc(path).posterior["mu"].values, expected)
    assert_stable(loaded, path, spy)


def test_memoised_variable_loaded_then_edited_is_detected(memoised, spy):
    loaded, path = memoised
    loaded.inference_data.posterior["mu"].values[1, 1] = -5.0

    assert save(loaded, path, spy) == 1
    expected = make_posterior()["mu"].values.copy()
    expected[1, 1] = -5.0
    np.testing.assert_array_equal(read_nc(path).posterior["mu"].values, expected)
    assert_stable(loaded, path, spy)


def test_memoised_variable_loaded_but_unchanged_is_not_rewritten(
    memoised, spy, lazy_reads
):
    loaded, path = memoised
    loaded.inference_data.posterior["mu"].values  # noqa: B018 - loads the data
    assert loaded.inference_data.posterior["mu"].variable._in_memory
    assert save(loaded, path, spy) == 0
    assert lazy_reads == []
    assert len(loaded._idata_hash_memo) == LAZY_VARIABLES - 1


def test_memoised_lazily_reversed_draws_are_detected(memoised, spy):
    loaded, path = memoised
    original = make_posterior()
    post = loaded.inference_data.posterior
    reversed_ = post.isel(draw=slice(None, None, -1)).assign_coords(
        draw=original["draw"].values
    )
    assert not reversed_["mu"].variable._in_memory
    loaded.inference_data.posterior = reversed_

    assert save(loaded, path, spy) == 1
    on_disk = read_nc(path).posterior
    np.testing.assert_array_equal(on_disk["mu"].values, original["mu"].values[:, ::-1])
    assert_stable(loaded, path, spy)


def test_memoised_lazy_variable_swap_is_detected(memoised, spy):
    loaded, path = memoised
    original = make_posterior()
    post = loaded.inference_data.posterior
    loaded.inference_data.posterior = post.assign(
        mu=post["sigma"].variable, sigma=post["mu"].variable
    )

    assert save(loaded, path, spy) == 1
    on_disk = read_nc(path).posterior
    np.testing.assert_array_equal(on_disk["mu"].values, original["sigma"].values)
    np.testing.assert_array_equal(on_disk["sigma"].values, original["mu"].values)
    assert_stable(loaded, path, spy)


def test_memo_drops_variables_no_longer_present(memoised, spy):
    loaded, path = memoised
    post = loaded.inference_data.posterior
    loaded.inference_data.posterior = post.drop_vars("sigma")
    assert save(loaded, path, spy) == 1
    assert len(loaded._idata_hash_memo) <= LAZY_VARIABLES - 1
    assert "sigma" not in read_nc(path).posterior


def test_memo_is_discarded_when_the_file_is_replaced(
    memoised, spy, lazy_reads, tmp_path
):
    loaded, path = memoised
    other_dir = tmp_path / "other"
    make_state(make_idata(seed=7)).save(other_dir)
    spy.clear()
    os.replace(other_dir / NC, path / NC)

    assert save(loaded, path, spy) == 1
    assert len(lazy_reads) == LAZY_VARIABLES
    assert_disk_matches(loaded, path)


def test_in_memory_state_does_not_use_the_memo(saved, spy):
    state, path = saved
    assert save(state, path, spy) == 0
    assert len(state._idata_hash_memo) == 0
    state.inference_data.posterior["mu"].values[0, 0] = 42.0
    assert save(state, path, spy) == 1
    assert_disk_matches(state, path)


# --------------------------------------------------------------------------- #
# Unsupported data: always rewritten, never a sidecar
# --------------------------------------------------------------------------- #

WRITABLE_UNSUPPORTED_ARRAYS = {
    "longdouble": np.arange(3, dtype=np.longdouble),
    "complex128": np.arange(3, dtype=np.complex128),
    "big_endian_f8": np.arange(3, dtype=">f8"),
    "datetime64": np.array(
        ["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]"
    ),
    "timedelta64": np.array([1, 2, 3], dtype="timedelta64[ns]"),
    "bytes_S": np.array([b"a", b"bc", b"d"]),
    "object_ints": np.array([1, 2, 3], dtype=object),
    "object_none": np.array([None, None, None], dtype=object),
    "object_bytes": np.array([b"a", b"b", b"c"], dtype=object),
}
if np.dtype(np.longdouble) == np.dtype(np.float64):
    # e.g. Apple Silicon: longdouble is plain float64 there, and supported
    del WRITABLE_UNSUPPORTED_ARRAYS["longdouble"]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", sorted(WRITABLE_UNSUPPORTED_ARRAYS))
def test_unsupported_dtype_always_rewrites(saved, spy, name):
    state, path = saved  # an earlier save left a sidecar behind
    state.inference_data.posterior["extra"] = (
        ("k",),
        WRITABLE_UNSUPPORTED_ARRAYS[name],
    )
    assert_always_rewrites(state, path, spy)


def test_mixed_object_array_cannot_be_saved_and_keeps_previous_file(saved, spy):
    state, path = saved
    nc_before = (path / NC).read_bytes()
    sidecar_before = (path / SIDECAR_NAME).read_bytes()
    baseline = state._idata_baseline
    state.inference_data.posterior["extra"] = (
        ("k",),
        np.array(["a", 1, None], dtype=object),
    )
    with pytest.raises(UnsupportedForFingerprint):
        fingerprint_idata(state.inference_data)
    with pytest.raises(ValueError, match="unable to infer dtype"):
        state.save(path, incremental=True)
    assert (path / NC).read_bytes() == nc_before
    assert (path / SIDECAR_NAME).read_bytes() == sidecar_before
    assert not (path / TMP_NC).exists()
    assert state._idata_baseline is baseline


UNSUPPORTED_ENCODINGS = {
    "scale_factor": ("mu", {"scale_factor": 2.0}),
    "add_offset": ("mu", {"add_offset": 1.0}),
    "least_significant_digit": ("mu", {"least_significant_digit": 2}),
    "missing_value": ("mu", {"missing_value": -1.0}),
    "mismatched_dtype": ("mu", {"dtype": "float32"}),
    "non_nan_fill_value": ("mu", {"_FillValue": -9.0}),
    "fill_value_on_int": ("count", {"_FillValue": -1}),
    "unknown_key": ("mu", {"not_a_real_encoding": 1}),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", sorted(UNSUPPORTED_ENCODINGS))
def test_unsupported_encoding_always_rewrites(saved, spy, name):
    state, path = saved
    var, encoding = UNSUPPORTED_ENCODINGS[name]
    state.inference_data.posterior[var].encoding.update(encoding)
    assert_always_rewrites(state, path, spy)


# ``_Encoding`` on a numeric variable cannot be written at all, so it is covered
# only by the fingerprint unit tests.
WRITABLE_DECODE_ATTRS = {
    "scale_factor": 2.0,
    "add_offset": 1.0,
    "missing_value": 2.0,
    "_FillValue": -1.0,
    "units_seconds": "seconds",
    "units_m": "m",
    "calendar": "noleap",
    "dtype": "bool",
    "_Unsigned": "true",
    "coordinates": "chain",
    "least_significant_digit": 2,
    "significant_digits": 3,
    "quantize_mode": "BitGroom",
}


def test_writable_decode_attrs_cover_the_constant():
    keys = {"units" if n.startswith("units") else n for n in WRITABLE_DECODE_ATTRS}
    assert keys | {"_Encoding"} == set(fpmod._DECODE_ATTRS)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", sorted(WRITABLE_DECODE_ATTRS))
def test_decode_attr_on_a_variable_always_rewrites(saved, spy, name):
    state, path = saved
    key = "units" if name.startswith("units") else name
    state.inference_data.posterior["mu"].attrs[key] = WRITABLE_DECODE_ATTRS[name]
    assert_always_rewrites(state, path, spy)


def test_coordinates_group_attr_always_rewrites(saved, spy):
    state, path = saved
    state.inference_data.posterior.attrs["coordinates"] = "chain"
    assert_always_rewrites(state, path, spy)


def test_decode_names_elsewhere_are_supported(tmp_path, spy):
    idata = make_idata()
    idata.attrs["units"] = "seconds"
    idata.posterior.attrs["units"] = "m"
    idata.posterior["scale_factor"] = (("draw",), np.arange(6.0))
    state = make_state(idata)
    path = tmp_path / "model"
    assert save(state, path, spy) == 1
    assert_stable(state, path, spy)
    loaded = ModelAnalysisState.load(path)
    assert save(loaded, path, spy) == 0
    np.testing.assert_array_equal(
        loaded.inference_data.posterior["scale_factor"].values, np.arange(6.0)
    )


@pytest.mark.parametrize("value", [b"raw", np.longdouble(1), 1j, [[1], [2]]], ids=repr)
def test_unsupported_attr_always_rewrites(saved, spy, value):
    state, path = saved
    state.inference_data.posterior.attrs["odd"] = value
    assert_always_rewrites(state, path, spy)


# --------------------------------------------------------------------------- #
# String encoding variants
# --------------------------------------------------------------------------- #

STRINGS = ["é", "", "abc", "日本語"]

STRING_ENCODINGS = {
    "absent": (None, {"U", "object"}),
    "str": (str, {"U", "object"}),
    "object": (object, {"U", "object"}),
    "exact_U": ("<U3", {"U"}),
    "wider_U": ("<U12", {"U"}),
    "narrower_U": ("<U1", set()),
    "S1": ("S1", set()),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind", ["U", "object"])
@pytest.mark.parametrize("variant", sorted(STRING_ENCODINGS))
def test_string_encoding_variants(tmp_path, spy, kind, variant):
    enc_dtype, accepted_for = STRING_ENCODINGS[variant]
    values = np.array(STRINGS, dtype=None if kind == "U" else object)
    if kind == "U":
        assert values.dtype == np.dtype("<U3")
    idata = make_idata()
    idata.posterior["label"] = (("k",), values)
    if enc_dtype is not None:
        idata.posterior["label"].encoding["dtype"] = enc_dtype
    state = make_state(idata)
    path = tmp_path / "model"

    if kind not in accepted_for:
        assert_always_rewrites(state, path, spy)
        return

    assert save(state, path, spy) == 1
    loaded = ModelAnalysisState.load(path)
    assert loaded.inference_data.posterior["label"].values.tolist() == STRINGS
    assert (
        fingerprint_idata(loaded.inference_data) == read_sidecar(path / NC).fingerprint
    )
    assert save(loaded, path, spy) == 0
    assert save(state, path, spy) == 0


# --------------------------------------------------------------------------- #
# unlimited_dims and _FillValue
# --------------------------------------------------------------------------- #


def test_unlimited_dims(saved, spy):
    state, path = saved
    state.inference_data.posterior.encoding["unlimited_dims"] = set()
    assert save(state, path, spy) == 0  # absent and empty are the same

    state.inference_data.posterior.encoding["unlimited_dims"] = {"draw"}
    assert save(state, path, spy) == 1
    assert save(state, path, spy) == 0

    loaded = ModelAnalysisState.load(path)
    assert set(loaded.inference_data.posterior.encoding["unlimited_dims"]) == {"draw"}
    assert save(loaded, path, spy) == 0

    loaded.inference_data.posterior.encoding["unlimited_dims"] = set()
    assert save(loaded, path, spy) == 1
    again = ModelAnalysisState.load(path)
    assert not again.inference_data.posterior.encoding.get("unlimited_dims")
    assert save(again, path, spy) == 0


def test_explicit_none_fill_value(saved, spy):
    state, path = saved
    absent = fingerprint_idata(state.inference_data)
    mu = state.inference_data.posterior["mu"]
    mu.encoding["_FillValue"] = float("nan")
    assert fingerprint_idata(state.inference_data) == absent
    assert save(state, path, spy) == 0

    mu.encoding["_FillValue"] = None
    with pytest.raises(UnsupportedForFingerprint):
        fingerprint_idata(state.inference_data)
    assert save(state, path, spy) == 1
    assert not (path / SIDECAR_NAME).exists()
    assert save(state, path, spy) == 1

    # On reload the fill value reads back as NaN, which is fingerprintable.
    loaded = ModelAnalysisState.load(path)
    assert loaded._idata_baseline is None
    fill = loaded.inference_data.posterior["mu"].encoding["_FillValue"]
    assert np.isnan(fill)
    assert save(loaded, path, spy) == 1
    assert (path / SIDECAR_NAME).exists()
    assert save(loaded, path, spy) == 0


# --------------------------------------------------------------------------- #
# None and empty inference data
# --------------------------------------------------------------------------- #


def test_none_inference_data_skips_the_write(saved, spy):
    """``None`` writes nothing and leaves the existing file and sidecar alone."""
    state, path = saved
    before = (path / NC).stat()
    state.inference_data = None
    assert state.inference_data is None
    assert state.is_fitted is True
    assert save(state, path, spy) == 0
    assert save(state, path, spy, incremental=False) == 0
    assert (path / NC).stat() == before
    assert (path / SIDECAR_NAME).exists()
    assert "posterior" in read_nc(path).groups()


def test_directory_without_nc_loads_empty_and_stabilises(saved, spy):
    state, path = saved
    state.is_fitted = False
    state.save(path)
    (path / NC).unlink()
    (path / SIDECAR_NAME).unlink()
    spy.clear()

    loaded = ModelAnalysisState.load(path)
    assert not loaded.inference_data
    assert loaded._idata_baseline is None
    assert save(loaded, path, spy) == 1
    assert (path / NC).exists()
    assert save(loaded, path, spy) == 0
    assert save(ModelAnalysisState.load(path), path, spy) == 0


def test_fitted_flag_without_nc_warns_and_is_kept(saved, caplog):
    _, path = saved
    (path / NC).unlink()
    with caplog.at_level(logging.WARNING):
        loaded = ModelAnalysisState.load(path)
    assert "no inference_data.nc" in caplog.text
    assert loaded.is_fitted is True
    assert not loaded.inference_data


def test_fit_ends_fitted(tmp_path, spy):
    """``fit`` assigns the inference data and then marks the state fitted."""
    from unittest.mock import patch

    from hibayes.model import fit

    state = ModelAnalysisState(
        model=_dummy_model,
        model_config=ModelConfig(),
        features={"obs": np.array([0, 1, 1])},
    )
    assert state.is_fitted is False

    with (
        patch("hibayes.model.fit.MCMC"),
        patch("hibayes.model.fit.NUTS"),
        patch("hibayes.model.fit.jax.random.PRNGKey"),
        patch("hibayes.model.fit.az.from_numpyro", return_value=make_idata()),
    ):
        fit(state)

    assert state.is_fitted is True
    assert "posterior" in state.inference_data.groups()
    path = tmp_path / "model"
    assert save(state, path, spy) == 1
    assert ModelAnalysisState.load(path).is_fitted is True
    assert_stable(state, path, spy)


# --------------------------------------------------------------------------- #
# Sidecar reading
# --------------------------------------------------------------------------- #


def _corrupt_not_json(sidecar: Path) -> None:
    sidecar.write_text("{oops")


def _edit(fn):
    def apply(sidecar: Path) -> None:
        payload = json.loads(sidecar.read_text())
        fn(payload)
        sidecar.write_text(json.dumps(payload))

    return apply


BAD_SIDECARS = {
    "missing": lambda sidecar: sidecar.unlink(),
    "not_json": _corrupt_not_json,
    "missing_key": _edit(lambda p: p.pop("nc_dev")),
    "wrong_type": _edit(lambda p: p.update(nc_size=str(p["nc_size"]))),
    "bad_hash_length": _edit(
        lambda p: p["fingerprint"]["groups"]["posterior"]["vars"]["mu"].update(
            hash="abc"
        )
    ),
    "wrong_version": _edit(lambda p: p.update(version=p["version"] + 1)),
    "stale_stat": _edit(lambda p: p.update(nc_mtime_ns=p["nc_mtime_ns"] - 1)),
}


@pytest.mark.parametrize("name", sorted(BAD_SIDECARS))
def test_unusable_sidecar_means_rewrite(saved, spy, name):
    _, path = saved
    BAD_SIDECARS[name](path / SIDECAR_NAME)
    assert read_sidecar(path / NC) is None

    loaded = ModelAnalysisState.load(path)
    assert loaded._idata_baseline is None
    assert save(loaded, path, spy) == 1
    assert_stable(loaded, path, spy)


def test_load_picks_up_a_valid_sidecar(saved, spy):
    state, path = saved
    loaded = ModelAnalysisState.load(path)
    assert loaded._idata_baseline == state._idata_baseline
    assert save(loaded, path, spy) == 0


# --------------------------------------------------------------------------- #
# Invalidation
# --------------------------------------------------------------------------- #


def _fail_path_method(
    monkeypatch, method: str, name: str, exc: BaseException, calls=None
):
    """Make ``Path.<method>`` raise ``exc`` for paths whose file name is ``name``."""
    original = getattr(Path, method)

    def patched(self, *args, **kwargs):
        if self.name == name:
            if calls is not None:
                calls.append(self)
            raise exc
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, method, patched)


def _no_leftovers(path: Path) -> None:
    assert not (path / TMP_NC).exists()
    assert not (path / SIDECAR_TMP).exists()


def test_to_netcdf_failure_leaves_everything_intact(saved, spy, monkeypatch):
    state, path = saved
    nc_before = (path / NC).read_bytes()
    sidecar_before = (path / SIDECAR_NAME).read_bytes()
    baseline = state._idata_baseline
    assert baseline is not None

    with monkeypatch.context() as patch:

        def failing_to_netcdf(self, filename, *args, **kwargs):
            Path(filename).write_bytes(b"partial")
            raise RuntimeError("serialisation failed")

        patch.setattr(InferenceData, "to_netcdf", failing_to_netcdf)
        with pytest.raises(RuntimeError, match="serialisation failed"):
            state.save(path, incremental=False)

    assert (path / NC).read_bytes() == nc_before
    assert (path / SIDECAR_NAME).read_bytes() == sidecar_before
    _no_leftovers(path)
    assert state._idata_baseline is baseline
    assert save(state, path, spy) == 0


def test_sidecar_unlink_failure_with_fingerprintable_data(
    saved, spy, monkeypatch, caplog
):
    state, path = saved
    _refit(state)
    attempts: list = []
    with monkeypatch.context() as patch:
        _fail_path_method(patch, "unlink", SIDECAR_NAME, OSError("busy"), attempts)
        with caplog.at_level(logging.WARNING):
            assert save(state, path, spy) == 1
    assert attempts
    assert "Could not remove stale fingerprint sidecar" in caplog.text

    assert_disk_matches(state, path)
    _no_leftovers(path)
    assert_stable(state, path, spy)


@pytest.mark.filterwarnings("ignore")
def test_sidecar_unlink_failure_with_unfingerprintable_data(
    saved, spy, monkeypatch, caplog
):
    state, path = saved
    old_sidecar = (path / SIDECAR_NAME).read_bytes()
    state.inference_data.posterior["mu"].encoding["scale_factor"] = 2.0
    state.inference_data.posterior["mu"].values[0, 0] = 42.0
    with monkeypatch.context() as patch:
        _fail_path_method(patch, "unlink", SIDECAR_NAME, OSError("busy"))
        with caplog.at_level(logging.WARNING):
            assert save(state, path, spy) == 1
    assert "Could not remove stale fingerprint sidecar" in caplog.text

    assert read_nc(path).posterior["mu"].values[0, 0] == 42.0
    assert state._idata_baseline is None
    # The leftover sidecar describes the previous file and is rejected.
    assert (path / SIDECAR_NAME).read_bytes() == old_sidecar
    assert read_sidecar(path / NC) is None
    loaded = ModelAnalysisState.load(path)
    assert loaded._idata_baseline is None
    assert save(loaded, path, spy) == 1
    assert save(state, path, spy) == 1


def test_nc_replace_failure(saved, spy, monkeypatch):
    state, path = saved
    nc_before = (path / NC).read_bytes()
    _refit(state)
    with monkeypatch.context() as patch:
        _fail_path_method(patch, "replace", TMP_NC, OSError("cannot replace"))
        with pytest.raises(OSError, match="cannot replace"):
            state.save(path, incremental=True)

    assert (path / NC).read_bytes() == nc_before
    assert not (path / SIDECAR_NAME).exists()
    _no_leftovers(path)
    assert state._idata_baseline is None

    assert save(state, path, spy) == 1
    assert_disk_matches(state, path)
    assert_stable(state, path, spy)


def _fail_for_file(patch):
    def for_file(cls, nc_path):
        raise OSError("stat failed")

    patch.setattr(FileIdentity, "for_file", classmethod(for_file))


def _fail_sidecar_tmp_write(patch):
    _fail_path_method(patch, "open", SIDECAR_TMP, OSError("disk full"))


def _fail_sidecar_replace(patch):
    _fail_path_method(patch, "replace", SIDECAR_TMP, OSError("cannot replace"))


@pytest.mark.parametrize(
    "inject",
    [_fail_for_file, _fail_sidecar_tmp_write, _fail_sidecar_replace],
    ids=lambda f: f.__name__.lstrip("_"),
)
@pytest.mark.parametrize("changed", [True, False], ids=["changed", "forced"])
def test_failure_after_the_replace_still_saves(
    saved, spy, monkeypatch, caplog, inject, changed
):
    state, path = saved
    if changed:
        _refit(state)
    with monkeypatch.context() as patch:
        inject(patch)
        with caplog.at_level(logging.WARNING):
            assert save(state, path, spy, incremental=changed) == 1
    assert "could not write its fingerprint sidecar" in caplog.text

    assert_disk_matches(state, path)
    assert not (path / SIDECAR_NAME).exists()
    _no_leftovers(path)
    assert state._idata_baseline is None

    assert save(state, path, spy) == 1
    assert_stable(state, path, spy)


@pytest.mark.parametrize(
    "method,name",
    [("replace", TMP_NC), ("replace", SIDECAR_TMP)],
    ids=["nc_replace", "inside_write_sidecar"],
)
def test_keyboard_interrupt_leaves_no_fingerprint(
    saved, spy, monkeypatch, method, name
):
    state, path = saved
    _refit(state)
    reached: list = []
    with monkeypatch.context() as patch:
        _fail_path_method(patch, method, name, KeyboardInterrupt(), reached)
        with pytest.raises(KeyboardInterrupt):
            state.save(path, incremental=True)
    assert reached

    assert not (path / SIDECAR_NAME).exists()
    _no_leftovers(path)
    assert state._idata_baseline is None
    assert (path / NC).exists()

    assert save(state, path, spy) == 1
    assert_disk_matches(state, path)
    assert_stable(state, path, spy)


def test_old_fingerprint_is_gone_before_the_nc_is_replaced(saved, spy, monkeypatch):
    state, path = saved
    _refit(state)
    observed: list = []
    original = Path.replace

    def replace(self, target):
        if self.name == TMP_NC:
            observed.append(
                ((path / SIDECAR_NAME).exists(), state._idata_baseline, self.exists())
            )
        return original(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    assert save(state, path, spy) == 1
    assert observed == [(False, None, True)]
    assert_stable(state, path, spy)
