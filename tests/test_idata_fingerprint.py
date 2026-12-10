"""Unit tests for the inference-data content fingerprint (issue #109)."""

from __future__ import annotations

import json
import os
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from arviz import InferenceData

from hibayes import _idata_fingerprint as fpmod
from hibayes._idata_fingerprint import (
    _DECODE_ATTRS,
    FINGERPRINT_VERSION,
    SIDECAR_NAME,
    Baseline,
    FileIdentity,
    LazyHashMemo,
    UnsupportedForFingerprint,
    _blocks,
    _normalise_attr,
    _untouched_lazy_data,
    fingerprint_idata,
    read_sidecar,
    write_sidecar,
)


def _idata(arr, dims=None, **ds_kwargs) -> InferenceData:
    arr = np.asarray(arr) if not isinstance(arr, np.ndarray) else arr
    dims = dims or tuple(f"d{i}" for i in range(arr.ndim))
    return InferenceData(posterior=xr.Dataset({"x": (dims, arr)}, **ds_kwargs))


def _var_fp(arr, dims=None) -> dict:
    return fingerprint_idata(_idata(arr, dims))["groups"]["posterior"]["vars"]["x"]


def _base_ds() -> xr.Dataset:
    rng = np.random.default_rng(0)
    return xr.Dataset(
        {
            "mu": (("chain", "draw"), rng.normal(size=(2, 5))),
            "n": (("draw",), np.arange(5)),
            "label": (("k",), np.array(["a", "é", ""])),
        },
        coords={"chain": [0, 1], "draw": np.arange(5)},
    )


def _fp_ds(ds: xr.Dataset) -> dict:
    return fingerprint_idata(InferenceData(posterior=ds))


# --------------------------------------------------------------------------- #
# _blocks
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "shape,itemsize,budget",
    [
        ((), 8, 64),
        ((7,), 8, 16),
        ((7,), 8, 1),  # budget below one element
        ((3, 5), 8, 8 * 5),
        ((3, 5), 8, 8 * 4),  # budget below the trailing dimension
        ((3, 5), 8, 8 * 11),
        ((2, 3, 4), 4, 4 * 5),
        ((2, 3, 4), 4, 4 * 12),
        ((2, 3, 4), 4, 10**6),
        ((4, 1, 3), 2, 6),
        ((0,), 8, 64),
        ((3, 0, 2), 8, 64),
    ],
)
def test_blocks_cover_each_index_exactly_once_in_c_order(shape, itemsize, budget):
    size = int(np.prod(shape, dtype=int))
    ref = np.arange(size).reshape(shape)
    counts = np.zeros(shape, dtype=int)
    seen = []
    for idx in _blocks(shape, itemsize, budget):
        counts[idx] += 1
        block = ref[idx]
        seen.append(np.ravel(block))
        assert block.size >= 1
        assert block.size == 1 or block.size * itemsize <= budget
    assert (counts == 1).all()
    flat = np.concatenate(seen) if seen else np.array([], dtype=int)
    assert np.array_equal(flat, ref.ravel())
    if size == 0:
        assert seen == []


# --------------------------------------------------------------------------- #
# Data hashing
# --------------------------------------------------------------------------- #


def test_string_hash_separates_element_boundaries():
    a = _var_fp(np.array(["ab", "c"]))["hash"]
    b = _var_fp(np.array(["a", "bc"]))["hash"]
    c = _var_fp(np.array(["a\x00b", ""]))["hash"]
    d = _var_fp(np.array(["a", "b"]))["hash"]
    assert len({a, b, c, d}) == 4


def test_unicode_and_object_string_arrays_hash_equal():
    values = ["é", "", "abc"]
    assert _var_fp(np.array(values)) == _var_fp(np.array(values, dtype=object))
    assert _var_fp(np.array(values))["dtype"] == "str"


def test_empty_arrays():
    one = _var_fp(np.zeros((0,)))
    two = _var_fp(np.zeros((0, 3)))
    assert one["shape"] == [0] and two["shape"] == [0, 3]
    assert one["hash"] == two["hash"]
    assert one != two
    assert _var_fp(np.array([], dtype=str))["dtype"] == "str"


def test_memory_layout_does_not_change_the_hash(monkeypatch):
    base = np.arange(60, dtype=np.float64).reshape(3, 4, 5)
    expected = _var_fp(base.copy())

    fortran = np.asfortranarray(base)
    assert not fortran.flags.c_contiguous
    assert _var_fp(fortran) == expected

    reversed_twice = base[::-1].copy()[::-1]
    assert reversed_twice.strides[0] < 0
    assert _var_fp(reversed_twice) == expected

    wide = np.zeros((3, 8, 5))
    wide[:, ::2, :] = base
    assert _var_fp(wide[:, ::2, :]) == expected

    # Different values through the same paths must differ.
    assert _var_fp(base[::-1]) != expected

    # Tiny blocks (below the trailing dimension) give the same answer.
    monkeypatch.setattr(fpmod, "_BLOCK_BYTES", 16)
    for arr in (base, fortran, reversed_twice, wide[:, ::2, :]):
        assert _var_fp(arr) == expected


def test_string_blocks_do_not_change_the_hash(monkeypatch):
    values = np.array([f"s{i}é" for i in range(24)]).reshape(2, 3, 4)
    expected = _var_fp(values)
    monkeypatch.setattr(fpmod, "_BLOCK_BYTES", 8)
    monkeypatch.setattr(fpmod, "_STRING_BUFFER_BYTES", 4)
    assert _var_fp(values) == expected
    assert _var_fp(values.astype(object)) == expected


@pytest.mark.parametrize("dtype", sorted(str(d) for d in fpmod._RAW_DTYPES))
def test_raw_dtype_token_and_value_sensitivity(dtype):
    arr = np.array([[0, 1, 1], [1, 0, 1]]).astype(dtype)
    fp = _var_fp(arr)
    assert fp["dtype"] == dtype
    other = arr.copy()
    other[1, 2] = 0
    assert _var_fp(other)["hash"] != fp["hash"]
    assert _var_fp(np.array(arr[()]).reshape(arr.shape)) == fp


def test_scalar_variable():
    assert _var_fp(np.float64(3.0)) == _var_fp(np.array(3.0))
    assert _var_fp(np.float64(3.0)) != _var_fp(np.array(4.0))


def test_lazy_and_in_memory_forms_hash_equal(tmp_path, monkeypatch):
    ds = _base_ds()
    ds["flag"] = (("draw",), np.array([True, False, True, True, False]))
    ds["obj"] = (("k",), np.array(["x", "yy", ""], dtype=object))
    InferenceData(posterior=ds).to_netcdf(tmp_path / "a.nc")

    lazy = InferenceData.from_netcdf(tmp_path / "a.nc")
    loaded = InferenceData.from_netcdf(tmp_path / "a.nc")
    loaded.posterior.load()
    assert not lazy.posterior["mu"].variable._in_memory
    assert loaded.posterior["mu"].variable._in_memory

    monkeypatch.setattr(fpmod, "_BLOCK_BYTES", 16)
    lazy_fp = fingerprint_idata(lazy)
    assert lazy_fp == fingerprint_idata(loaded)
    # Hashing must not load or cache the lazy variables.
    for name in ("mu", "n", "label", "flag", "obj"):
        assert not lazy.posterior[name].variable._in_memory, name
    # Values and structure match the fresh object.
    fresh = fingerprint_idata(InferenceData(posterior=ds))
    for name, var in fresh["groups"]["posterior"]["vars"].items():
        got = lazy_fp["groups"]["posterior"]["vars"][name]
        assert {k: got[k] for k in ("dims", "shape", "dtype", "hash")} == {
            k: var[k] for k in ("dims", "shape", "dtype", "hash")
        }


def test_fingerprint_structure():
    idata = InferenceData(posterior=_base_ds())
    fp = fingerprint_idata(idata)
    assert fp["version"] == FINGERPRINT_VERSION
    group = fp["groups"]["posterior"]
    assert group["coords"] == ["chain", "draw"]
    assert set(group["vars"]) == {"mu", "n", "label", "chain", "draw"}
    assert group["vars"]["mu"]["dims"] == ["chain", "draw"]
    assert group["vars"]["mu"]["shape"] == [2, 5]
    assert len(group["vars"]["mu"]["hash"]) == 32
    # JSON round trip gives an equal object (every leaf is str, list or int).
    assert json.loads(json.dumps(fp)) == fp
    assert fingerprint_idata(InferenceData())["groups"] == {}


# --------------------------------------------------------------------------- #
# Unsupported data types
# --------------------------------------------------------------------------- #

UNSUPPORTED_ARRAYS = {
    "longdouble": np.arange(3, dtype=np.longdouble),
    "complex128": np.arange(3, dtype=np.complex128),
    "big_endian_f8": np.arange(3, dtype=">f8"),
    "datetime64": np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]"),
    "timedelta64": np.array([1, 2, 3], dtype="timedelta64[ns]"),
    "bytes_S": np.array([b"a", b"bc"]),
    "object_ints": np.array([1, 2, 3], dtype=object),
    "object_none": np.array([None, None], dtype=object),
    "object_bytes": np.array([b"a", b"b"], dtype=object),
    "object_mixed": np.array(["a", 1, None], dtype=object),
}
if np.dtype(np.longdouble) == np.dtype(np.float64):
    # e.g. Apple Silicon: longdouble is plain float64 there, and supported
    del UNSUPPORTED_ARRAYS["longdouble"]


@pytest.mark.parametrize("name", sorted(UNSUPPORTED_ARRAYS))
def test_unsupported_dtypes_raise(name):
    with pytest.raises(UnsupportedForFingerprint):
        fingerprint_idata(_idata(UNSUPPORTED_ARRAYS[name]))


def test_string_dtype_raises():
    string_dtype = getattr(np.dtypes, "StringDType", None)
    if string_dtype is None:
        pytest.skip("numpy without StringDType")

    class FakeVar:
        dtype = string_dtype()
        attrs: dict = {}
        encoding: dict = {}

    with pytest.raises(UnsupportedForFingerprint):
        fpmod._fingerprint_variable(FakeVar())


def test_non_str_element_in_a_later_block_raises(monkeypatch):
    monkeypatch.setattr(fpmod, "_BLOCK_BYTES", 16)
    arr = np.array([f"s{i}" for i in range(20)] + [1], dtype=object)
    assert len(list(_blocks(arr.shape, arr.dtype.itemsize, 16))) > 1
    with pytest.raises(UnsupportedForFingerprint):
        fingerprint_idata(_idata(arr))


# --------------------------------------------------------------------------- #
# Lazy hash memo
# --------------------------------------------------------------------------- #


@pytest.fixture
def lazy_idata(tmp_path):
    path = tmp_path / "idata.nc"
    InferenceData(posterior=_base_ds()).to_netcdf(path)
    idata = InferenceData.from_netcdf(path)
    yield idata
    idata.close()


def _count_hashing(monkeypatch) -> list:
    calls: list = []
    for name in ("_hash_raw", "_hash_strings"):
        original = getattr(fpmod, name)

        def hashed(var, dtype, _original=original, _name=name):
            calls.append(_name)
            return _original(var, dtype)

        monkeypatch.setattr(fpmod, name, hashed)
    return calls


def test_memo_gives_the_same_fingerprint_without_rehashing(lazy_idata, monkeypatch):
    plain = fingerprint_idata(lazy_idata)
    memo = LazyHashMemo()
    assert fingerprint_idata(lazy_idata, memo) == plain
    # mu, n and the string variable label; chain and draw are in-memory indexes.
    assert len(memo) == 3

    calls = _count_hashing(monkeypatch)
    assert fingerprint_idata(lazy_idata, memo) == plain
    assert sorted(calls) == ["_hash_raw", "_hash_raw"]  # chain and draw only
    assert len(memo) == 3


def test_untouched_lazy_data_recognises_only_untouched_file_reads(lazy_idata):
    post = lazy_idata.posterior
    mu = post.variables["mu"]
    data = _untouched_lazy_data(mu)
    assert data is not None and data is mu._data
    assert _untouched_lazy_data(post.variables["label"]) is not None

    # Index coordinates and plain numpy data are in memory.
    assert _untouched_lazy_data(post.variables["draw"]) is None
    assert _untouched_lazy_data(_base_ds().variables["mu"]) is None
    # Objects that are not xarray variables at all.
    assert _untouched_lazy_data(object()) is None

    # Indexing stays lazy but is a different object.
    reversed_mu = post.isel(draw=slice(None, None, -1)).variables["mu"]
    assert not reversed_mu._in_memory
    assert _untouched_lazy_data(reversed_mu) is not data

    # Assignment edits a private copy while the variable still looks lazy.
    post["mu"][0, 0] = 1.0
    assert not mu._in_memory
    assert _untouched_lazy_data(mu) is None

    # Reading the values caches them.
    n = post.variables["n"]
    assert _untouched_lazy_data(n) is not None
    n.values  # noqa: B018
    assert _untouched_lazy_data(n) is None


def test_memo_entry_is_not_used_once_the_variable_is_touched(lazy_idata):
    memo = LazyHashMemo()
    before = fingerprint_idata(lazy_idata, memo)
    lazy_idata.posterior["mu"][0, 0] = 1.0
    after = fingerprint_idata(lazy_idata, memo)
    assert after == fingerprint_idata(lazy_idata)
    mu_before = before["groups"]["posterior"]["vars"]["mu"]["hash"]
    assert after["groups"]["posterior"]["vars"]["mu"]["hash"] != mu_before
    assert len(memo) == 2


def test_memo_keeps_its_entries_when_a_pass_fails(lazy_idata):
    memo = LazyHashMemo()
    fingerprint_idata(lazy_idata, memo)
    lazy_idata.posterior.attrs["bad"] = True
    with pytest.raises(UnsupportedForFingerprint):
        fingerprint_idata(lazy_idata, memo)
    assert len(memo) == 3
    memo.clear()
    assert len(memo) == 0


def test_memo_is_disabled_without_the_xarray_internals(lazy_idata, monkeypatch):
    monkeypatch.setattr(fpmod, "MemoryCachedArray", None)
    memo = LazyHashMemo()
    assert fingerprint_idata(lazy_idata, memo) == fingerprint_idata(lazy_idata)
    assert len(memo) == 0


# --------------------------------------------------------------------------- #
# Attributes
# --------------------------------------------------------------------------- #


def test_attr_type_collisions_differ():
    forms = [1, "1", 1.0, [1, 2], "[1, 2]", [1.0, 2.0], ["1", "2"]]
    normalised = [json.dumps(_normalise_attr(v)) for v in forms]
    assert len(set(normalised)) == len(forms)

    hashes = set()
    for value in forms:
        ds = _base_ds()
        ds.attrs["a"] = value
        hashes.add(_fp_ds(ds)["groups"]["posterior"]["attrs"])
    assert len(hashes) == len(forms)


def test_attr_forms_that_reload_differently_normalise_equal():
    assert _normalise_attr([7]) == _normalise_attr(7) == _normalise_attr(np.int64(7))
    assert _normalise_attr((1.5,)) == _normalise_attr(np.float64(1.5))
    assert _normalise_attr(np.array(["x"])) == _normalise_attr("x")
    assert _normalise_attr([1, 2]) == _normalise_attr(np.array([1, 2]))
    assert _normalise_attr(float("nan")) == ["f", "float64", "nan"]
    assert _normalise_attr(2**63 - 1) == ["i", "int64", 2**63 - 1]
    assert _normalise_attr(2**64 - 1) == ["i", "uint64", 2**64 - 1]
    assert _normalise_attr(2**63) == _normalise_attr(np.uint64(2**63))


@pytest.mark.parametrize(
    "first, second",
    [
        (np.int8(3), np.int64(3)),
        (np.int8(3), 3),
        (3, np.uint64(3)),
        (np.int32(3), np.uint32(3)),
        (np.float32(0.5), 0.5),
        (np.float16(0.5), np.float32(0.5)),
        (np.array([1, 2], dtype="int8"), [1, 2]),
        (np.array([0.5, 1.5], dtype="float32"), [0.5, 1.5]),
    ],
    ids=repr,
)
def test_attr_numeric_type_changes_differ(first, second):
    assert _normalise_attr(first) != _normalise_attr(second)
    hashes = set()
    for value in (first, second):
        ds = _base_ds()
        ds.attrs["a"] = value
        hashes.add(_fp_ds(ds)["groups"]["posterior"]["attrs"])
    assert len(hashes) == 2


@pytest.mark.parametrize(
    "value",
    [
        3,
        2**63,
        0.5,
        np.int8(3),
        np.uint16(3),
        np.uint64(3),
        np.float16(0.5),
        np.float32(0.5),
        [1, 2],
        [np.int8(1)],
        np.array([1, 2], dtype="int8"),
        np.array([0.5, 1.5], dtype="float32"),
    ],
    ids=repr,
)
def test_numeric_attr_normalises_the_same_after_reload(tmp_path, value):
    ds = _base_ds()
    ds.attrs["a"] = value
    ds["mu"].attrs["a"] = value
    path = tmp_path / "idata.nc"
    InferenceData(posterior=ds).to_netcdf(path)
    reloaded = InferenceData.from_netcdf(path)
    try:
        assert _normalise_attr(reloaded.posterior.attrs["a"]) == _normalise_attr(value)
        assert _normalise_attr(reloaded.posterior["mu"].attrs["a"]) == _normalise_attr(
            value
        )
    finally:
        reloaded.close()


@pytest.mark.parametrize(
    "value",
    [[np.int8(1), 2], [np.float32(0.5), 1.5], [np.int32(1), np.int64(2)]],
    ids=repr,
)
def test_mixed_width_sequence_attr_raises(value):
    with pytest.raises(UnsupportedForFingerprint):
        _normalise_attr(value)


@pytest.mark.parametrize(
    "value",
    [
        True,
        np.bool_(False),
        b"x",
        None,
        {"a": 1},
        np.longdouble(1),
        1j,
        [1, "a"],
        [1, 2.0],
        [[1], [2]],
        np.zeros((2, 2)),
        [True, False],
        [],
        2**64,
        -(2**63) - 1,
        object(),
    ],
    ids=repr,
)
def test_unsupported_attrs_raise(value):
    if isinstance(value, np.longdouble) and np.longdouble is np.float64:
        pytest.skip("longdouble is float64 on this platform")
    with pytest.raises(UnsupportedForFingerprint):
        _normalise_attr(value)
    for place in ("root", "group", "var"):
        idata = InferenceData(posterior=_base_ds())
        if place == "root":
            idata.attrs["a"] = value
        elif place == "group":
            idata.posterior.attrs["a"] = value
        else:
            idata.posterior["mu"].attrs["a"] = value
        with pytest.raises(UnsupportedForFingerprint):
            fingerprint_idata(idata)


DECODE_ATTR_VALUES = {
    "scale_factor": 2.0,
    "add_offset": 1.0,
    "missing_value": 2.0,
    "_FillValue": -1.0,
    "units": "seconds",
    "calendar": "noleap",
    "dtype": "bool",
    "_Unsigned": "true",
    "_Encoding": "utf-8",
    "coordinates": "chain",
    "least_significant_digit": 2,
    "significant_digits": 3,
    "quantize_mode": "BitGroom",
}


def test_decode_attr_values_cover_the_constant():
    assert set(DECODE_ATTR_VALUES) == set(_DECODE_ATTRS)


@pytest.mark.parametrize("key", sorted(_DECODE_ATTRS))
def test_decode_attrs_on_a_variable_raise(key):
    ds = _base_ds()
    ds["mu"].attrs[key] = DECODE_ATTR_VALUES[key]
    with pytest.raises(UnsupportedForFingerprint):
        _fp_ds(ds)


def test_units_rejected_whatever_its_value():
    ds = _base_ds()
    ds["mu"].attrs["units"] = "m"
    with pytest.raises(UnsupportedForFingerprint):
        _fp_ds(ds)


def test_coordinates_in_group_attrs_raises():
    ds = _base_ds()
    ds.attrs["coordinates"] = "chain"
    with pytest.raises(UnsupportedForFingerprint):
        _fp_ds(ds)


def test_decode_names_are_fine_elsewhere():
    ds = _base_ds()
    ds["scale_factor"] = (("draw",), np.arange(5.0))
    ds["units"] = (("draw",), np.arange(5.0))
    ds.attrs["units"] = "m"
    ds.attrs["scale_factor"] = 2.0
    idata = InferenceData(posterior=ds)
    idata.attrs["units"] = "seconds"
    idata.attrs["coordinates"] = "chain"
    fingerprint_idata(idata)


# --------------------------------------------------------------------------- #
# Encodings
# --------------------------------------------------------------------------- #


def _with_encoding(var: str, **enc) -> xr.Dataset:
    ds = _base_ds()
    ds[var].encoding.update(enc)
    return ds


@pytest.mark.parametrize(
    "var,enc",
    [
        ("mu", {"scale_factor": 2.0}),
        ("mu", {"add_offset": 1.0}),
        ("mu", {"least_significant_digit": 2}),
        ("mu", {"significant_digits": 3}),
        ("mu", {"quantize_mode": "BitGroom"}),
        ("mu", {"missing_value": -1.0}),
        ("mu", {"units": "seconds"}),
        ("mu", {"calendar": "noleap"}),
        ("mu", {"dtype": "float32"}),
        ("mu", {"dtype": None}),
        ("mu", {"dtype": "not a dtype"}),
        ("mu", {"_FillValue": -9.0}),
        ("mu", {"_FillValue": None}),
        ("n", {"_FillValue": -1}),
        ("n", {"_FillValue": float("nan")}),
        ("label", {"_FillValue": float("nan")}),
        ("mu", {"coordinates": ["chain"]}),
        ("mu", {"some_unknown_key": 1}),
    ],
    ids=lambda v: (
        v if isinstance(v, str) else "-".join(f"{k}={x!r}" for k, x in v.items())
    ),
)
def test_unsupported_variable_encodings_raise(var, enc):
    with pytest.raises(UnsupportedForFingerprint):
        _fp_ds(_with_encoding(var, **enc))


def test_storage_encodings_are_ignored():
    base = _fp_ds(_base_ds())
    ds = _with_encoding(
        "mu",
        zlib=True,
        complevel=9,
        shuffle=True,
        fletcher32=False,
        chunksizes=(1, 5),
        preferred_chunks={"chain": 1},
        source="/somewhere/else.nc",
        original_shape=(2, 5),
        contiguous=False,
        compression="gzip",
        compression_opts=4,
        dtype=np.dtype("float64"),
    )
    assert _fp_ds(ds) == base


def test_fill_value_absent_equals_nan_on_floats():
    base = _fp_ds(_base_ds())
    assert _fp_ds(_with_encoding("mu", _FillValue=float("nan"))) == base
    assert _fp_ds(_with_encoding("mu", _FillValue=np.float64("nan"))) == base
    ds = _base_ds()
    ds["half"] = (("draw",), np.arange(5, dtype=np.float16))
    plain = _fp_ds(ds)
    ds["half"].encoding["_FillValue"] = np.float16("nan")
    assert _fp_ds(ds) == plain


def test_coordinates_encoding_is_hashed():
    base = _fp_ds(_base_ds())
    one = _fp_ds(_with_encoding("mu", coordinates="chain draw"))
    two = _fp_ds(_with_encoding("mu", coordinates="chain"))
    enc = lambda fp: fp["groups"]["posterior"]["vars"]["mu"]["encoding"]  # noqa: E731
    assert len({enc(base), enc(one), enc(two)}) == 3


@pytest.mark.parametrize("values_dtype", ["U", object])
@pytest.mark.parametrize(
    "enc_dtype,accepted_for",
    [
        (str, {"U", object}),
        (object, {"U", object}),
        ("O", {"U", object}),
        ("<U3", {"U"}),
        ("<U10", {"U"}),
        ("<U1", set()),
        ("S1", set()),
        ("float64", set()),
    ],
)
def test_string_dtype_encoding_rule(values_dtype, enc_dtype, accepted_for):
    ds = _base_ds()
    ds["s"] = (("k",), np.array(["é", "", "abc"], dtype=values_dtype))
    plain = _fp_ds(ds)
    ds["s"].encoding["dtype"] = enc_dtype
    if values_dtype in accepted_for:
        assert _fp_ds(ds) == plain
    else:
        with pytest.raises(UnsupportedForFingerprint):
            _fp_ds(ds)


def test_group_encoding():
    base = _fp_ds(_base_ds())

    ds = _base_ds()
    ds.encoding["unlimited_dims"] = set()
    ds.encoding["source"] = "/x/y.nc"
    assert _fp_ds(ds) == base

    ds.encoding["unlimited_dims"] = {"draw"}
    with_draw = _fp_ds(ds)
    assert with_draw != base
    ds.encoding["unlimited_dims"] = ["draw"]
    assert _fp_ds(ds) == with_draw
    ds.encoding["unlimited_dims"] = "draw"
    assert _fp_ds(ds) == with_draw

    ds.encoding["something_else"] = 1
    with pytest.raises(UnsupportedForFingerprint):
        _fp_ds(ds)


# --------------------------------------------------------------------------- #
# Sidecar and file identity
# --------------------------------------------------------------------------- #


@pytest.fixture
def saved(tmp_path) -> tuple[Path, Baseline]:
    nc = tmp_path / "inference_data.nc"
    idata = InferenceData(posterior=_base_ds())
    idata.to_netcdf(nc)
    baseline = Baseline(FileIdentity.for_file(nc), fingerprint_idata(idata))
    write_sidecar(nc, baseline)
    return nc, baseline


def _edit_sidecar(nc: Path, edit) -> None:
    sidecar = nc.parent / SIDECAR_NAME
    payload = json.loads(sidecar.read_text())
    edit(payload)
    sidecar.write_text(json.dumps(payload))


def test_sidecar_round_trip(saved):
    nc, baseline = saved
    assert (nc.parent / SIDECAR_NAME).exists()
    assert not (nc.parent / (SIDECAR_NAME + ".tmp")).exists()
    assert read_sidecar(nc) == baseline
    assert baseline.identity.matches(nc)
    payload = json.loads((nc.parent / SIDECAR_NAME).read_text())
    assert set(payload) == {
        "version",
        "nc_size",
        "nc_mtime_ns",
        "nc_ctime_ns",
        "nc_ino",
        "nc_dev",
        "fingerprint",
    }


def test_read_sidecar_missing_or_not_json(saved, tmp_path):
    nc, _ = saved
    sidecar = nc.parent / SIDECAR_NAME
    sidecar.write_text("{not json")
    assert read_sidecar(nc) is None
    sidecar.write_bytes(b"\xff\xfe\x00")
    assert read_sidecar(nc) is None
    sidecar.write_text("[1, 2]")
    assert read_sidecar(nc) is None
    sidecar.unlink()
    assert read_sidecar(nc) is None
    assert read_sidecar(tmp_path / "nowhere" / "inference_data.nc") is None


def _first_var(payload):
    return payload["fingerprint"]["groups"]["posterior"]["vars"]["mu"]


@pytest.mark.parametrize(
    "edit",
    [
        lambda p: p.pop("nc_ino"),
        lambda p: p.update(extra=1),
        lambda p: p.update(version=FINGERPRINT_VERSION + 1),
        lambda p: p.update(version=str(FINGERPRINT_VERSION)),
        lambda p: p.update(version=True),
        lambda p: p.update(nc_size=str(p["nc_size"])),
        lambda p: p.update(nc_size=float(p["nc_size"])),
        lambda p: p.update(nc_size=p["nc_size"] + 1),
        lambda p: p.update(nc_mtime_ns=p["nc_mtime_ns"] + 1),
        lambda p: p.update(nc_ctime_ns=p["nc_ctime_ns"] - 1),
        lambda p: p.update(nc_ino=p["nc_ino"] + 1),
        lambda p: p.update(nc_dev=p["nc_dev"] + 1),
        lambda p: p.update(fingerprint=[]),
        lambda p: p["fingerprint"].pop("attrs"),
        lambda p: p["fingerprint"].update(version=FINGERPRINT_VERSION + 1),
        lambda p: p["fingerprint"].update(groups=[]),
        lambda p: p["fingerprint"]["groups"]["posterior"].pop("coords"),
        lambda p: p["fingerprint"]["groups"]["posterior"].update(coords=[1]),
        lambda p: p["fingerprint"]["groups"]["posterior"].update(attrs=1),
        lambda p: p["fingerprint"]["groups"]["posterior"].update(encoding=None),
        lambda p: p["fingerprint"]["groups"]["posterior"].update(vars=[]),
        lambda p: p["fingerprint"]["groups"]["posterior"].update(extra=1),
        lambda p: _first_var(p).pop("dtype"),
        lambda p: _first_var(p).update(dims="chain"),
        lambda p: _first_var(p).update(dims=[1, 2]),
        lambda p: _first_var(p).update(shape=[2, -5]),
        lambda p: _first_var(p).update(shape=[2, "5"]),
        lambda p: _first_var(p).update(shape=[2, True]),
        lambda p: _first_var(p).update(dtype=1),
        lambda p: _first_var(p).update(attrs=None),
        lambda p: _first_var(p).update(encoding=3),
        lambda p: _first_var(p).update(hash=_first_var(p)["hash"][:-1]),
        lambda p: _first_var(p).update(hash=_first_var(p)["hash"] + "0"),
        lambda p: _first_var(p).update(hash="z" * 32),
        lambda p: _first_var(p).update(hash=123),
        lambda p: _first_var(p).update(extra=1),
    ],
)
def test_read_sidecar_rejects_bad_content(saved, edit):
    nc, _ = saved
    _edit_sidecar(nc, edit)
    assert read_sidecar(nc) is None


def test_read_sidecar_rejects_a_replaced_file(saved, tmp_path):
    nc, baseline = saved
    st = os.stat(nc)
    copy = tmp_path / "copy.nc"
    copy.write_bytes(nc.read_bytes())
    os.replace(copy, nc)
    os.utime(nc, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(nc).st_size == st.st_size
    assert os.stat(nc).st_mtime_ns == st.st_mtime_ns
    assert read_sidecar(nc) is None
    assert not baseline.identity.matches(nc)

    nc.unlink()
    assert read_sidecar(nc) is None
    assert not baseline.identity.matches(nc)


def test_identity_is_path_specific(saved, tmp_path):
    nc, baseline = saved
    other = tmp_path / "other"
    other.mkdir()
    os.link(nc, other / "inference_data.nc")
    assert not baseline.identity.matches(other / "inference_data.nc")


@pytest.mark.parametrize("fail_at", ["open", "replace"])
def test_write_sidecar_failure_removes_tmp_and_reraises(saved, monkeypatch, fail_at):
    nc, baseline = saved
    sidecar = nc.parent / SIDECAR_NAME
    before = sidecar.read_bytes()
    tmp = nc.parent / (SIDECAR_NAME + ".tmp")

    if fail_at == "open":

        def boom(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(fpmod.json, "dump", boom)
    else:
        real_replace = Path.replace

        def replace(self, target):
            if self.name.endswith(".fingerprint.json.tmp"):
                assert tmp.exists()
                raise OSError("cannot replace")
            return real_replace(self, target)

        monkeypatch.setattr(Path, "replace", replace)

    with pytest.raises(OSError):
        write_sidecar(nc, baseline)
    assert not tmp.exists()
    assert sidecar.read_bytes() == before


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #


def test_hashing_a_lazy_variable_uses_bounded_memory(tmp_path, monkeypatch):
    block = 1024 * 1024
    n_bytes = 50 * block
    data = np.arange(n_bytes // 8, dtype=np.float64).reshape(4, -1)
    # Uncompressed and contiguous so the file is written and read quickly.
    xr.Dataset({"big": (("chain", "draw"), data)}).to_netcdf(
        tmp_path / "big.nc", group="posterior", engine="h5netcdf"
    )
    expected = fingerprint_idata(
        InferenceData(posterior=xr.Dataset({"big": (("chain", "draw"), data)}))
    )["groups"]["posterior"]["vars"]["big"]["hash"]
    del data

    idata = InferenceData.from_netcdf(tmp_path / "big.nc")
    var = idata.posterior["big"].variable
    assert not var._in_memory

    monkeypatch.setattr(fpmod, "_BLOCK_BYTES", block)
    tracemalloc.start()
    try:
        fp = fingerprint_idata(idata)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert fp["groups"]["posterior"]["vars"]["big"]["hash"] == expected
    assert not var._in_memory
    assert peak < 6 * block, f"peak traced memory {peak / block:.1f} MB"
