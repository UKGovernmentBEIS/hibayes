"""Content fingerprint of an ArviZ ``InferenceData`` for incremental saves.

``ModelAnalysisState.save(incremental=True)`` skips rewriting
``inference_data.nc`` only when the fingerprint of the in-memory data equals
the fingerprint recorded for the file on disk. That is only sound if a saved
and reloaded object fingerprints the same as the object that was saved, so a
fingerprint is produced only for data types, attributes and encodings on an
allow-list of forms verified to round-trip exactly through
``InferenceData.to_netcdf`` / ``from_netcdf`` (h5netcdf). Everything else
raises :class:`UnsupportedForFingerprint` and the caller rewrites the file on
every save.

Two supported forms fingerprint differently once reloaded, because the reload
adds an encoding that is part of the fingerprint: variables with non-index
coordinates (a ``coordinates`` encoding) and zero-length dimensions (reloaded
as ``unlimited_dims``). Each costs one extra rewrite on the first incremental
save after a load and is stable from then on.

Hashing a variable that is still lazy means reading it from the file, so a
:class:`LazyHashMemo` remembers the data hash of each lazy variable for as long
as that variable is provably untouched. Repeated saves of unchanged, unloaded
data then read nothing.

The baseline fingerprint is persisted in a sidecar file next to the ``.nc``
together with the ``os.stat`` identity of the ``.nc`` it describes. A sidecar
whose recorded identity differs from the current file is ignored.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import xxhash

try:  # xarray internals, used only to recognise untouched lazy variables
    from xarray.core.indexing import CopyOnWriteArray, MemoryCachedArray
except ImportError:  # pragma: no cover - memoisation is then disabled
    CopyOnWriteArray = MemoryCachedArray = None  # type: ignore[assignment,misc]

FINGERPRINT_VERSION = 1
SIDECAR_NAME = "inference_data.fingerprint.json"
_BLOCK_BYTES = 64 * 1024 * 1024
_STRING_BUFFER_BYTES = 1024 * 1024

# Native-byte-order dtypes whose values and dtype survive a round trip exactly.
# A non-native dtype (e.g. ">f8") does not compare equal to any of these.
_RAW_DTYPES = frozenset(
    np.dtype(name)
    for name in (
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
    )
)
_FLOAT_DTYPES = frozenset(np.dtype(name) for name in ("float16", "float32", "float64"))

# Attribute names that xarray applies or consumes when decoding a file. A
# variable carrying one of these as a plain attribute does not reload as it was
# saved, whatever the value.
_DECODE_ATTRS = frozenset(
    {
        "scale_factor",
        "add_offset",
        "missing_value",
        "_FillValue",
        "units",
        "calendar",
        "dtype",
        "_Unsigned",
        "_Encoding",
        "coordinates",
        "least_significant_digit",
        "significant_digits",
        "quantize_mode",
    }
)
_DECODE_GROUP_ATTRS = frozenset({"coordinates"})

# Storage-only encoding keys: they change how bytes are laid out on disk, not
# what is read back.
_IGNORED_VAR_ENCODINGS = frozenset(
    {
        "source",
        "original_shape",
        "chunksizes",
        "preferred_chunks",
        "zlib",
        "complevel",
        "shuffle",
        "fletcher32",
        "contiguous",
        "compression",
        "compression_opts",
        "szip",
        "zstd",
        "bzip2",
        "blosc",
    }
)

_INT_MIN = -(2**63)
_INT_MAX = 2**64 - 1
_HEX32 = re.compile(r"[0-9a-f]{32}\Z")


class UnsupportedForFingerprint(Exception):
    """The inference data has a form that is not on the fingerprint allow-list."""


# --------------------------------------------------------------------------- #
# File identity and baseline
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FileIdentity:
    """Resolved path plus the ``os.stat`` fields identifying one file version."""

    path: Path
    size: int
    mtime_ns: int
    ctime_ns: int
    ino: int
    dev: int

    @classmethod
    def for_file(cls, nc_path: Path | str) -> "FileIdentity":
        path = Path(nc_path).resolve()
        st = os.stat(path)
        return cls(
            path=path,
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            ctime_ns=st.st_ctime_ns,
            ino=st.st_ino,
            dev=st.st_dev,
        )

    def matches(self, nc_path: Path | str) -> bool:
        """True if ``nc_path`` is the same path and still the same file version."""
        try:
            return self == FileIdentity.for_file(nc_path)
        except OSError:
            return False


@dataclass(frozen=True)
class Baseline:
    """Fingerprint of the data last written to the file with this identity."""

    identity: FileIdentity
    fingerprint: dict


# --------------------------------------------------------------------------- #
# Hash helpers
# --------------------------------------------------------------------------- #


def _hash_json(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, allow_nan=False)
    return xxhash.xxh3_128(text.encode("utf-8")).hexdigest()


def _blocks(
    shape: Tuple[int, ...], itemsize: int, budget: int
) -> Iterator[Tuple[Any, ...]]:
    """Yield index tuples that cover an array of ``shape`` once, in C order.

    Each block holds at most ``budget`` bytes, except that a block never holds
    less than one element. Zero-size arrays yield nothing; a 0-d array yields
    the empty index ``()``.
    """
    shape = tuple(int(s) for s in shape)
    if any(s == 0 for s in shape):
        return
    ndim = len(shape)
    per_block = max(1, budget // max(1, itemsize))

    # Largest trailing run of dimensions that fits whole in one block.
    k = ndim
    inner = 1
    while k > 0 and inner * shape[k - 1] <= per_block:
        k -= 1
        inner *= shape[k]

    if k == 0:
        yield (slice(None),) * ndim
        return

    axis = k - 1
    step = max(1, per_block // inner)
    tail = (slice(None),) * (ndim - k)
    for lead in np.ndindex(*shape[:axis]):
        for start in range(0, shape[axis], step):
            yield (*lead, slice(start, min(start + step, shape[axis])), *tail)


def _update_raw(hasher: Any, arr: np.ndarray) -> None:
    """Feed the bytes of a C-contiguous array to ``hasher`` in bounded slices."""
    if arr.size == 0:
        return
    view = memoryview(arr).cast("B")
    step = max(1, _BLOCK_BYTES)
    for start in range(0, len(view), step):
        hasher.update(view[start : start + step])


def _hash_raw(var: Any, dtype: np.dtype) -> str:
    hasher = xxhash.xxh3_128()
    arr: Optional[np.ndarray] = None
    # ``Variable._in_memory`` is an xarray internal; this is its only use. It
    # tells us whether touching ``.values`` would load (and cache) lazy data.
    if var._in_memory:
        arr = np.asarray(var.values)
        if arr.flags.c_contiguous:
            _update_raw(hasher, arr)
            return hasher.hexdigest()
    for idx in _blocks(var.shape, dtype.itemsize, _BLOCK_BYTES):
        # ``var[idx]`` is a new Variable, so loading it leaves ``var`` lazy.
        block = arr[idx] if arr is not None else var[idx].values
        _update_raw(hasher, np.ascontiguousarray(block))
    return hasher.hexdigest()


def _hash_strings(var: Any, dtype: np.dtype) -> str:
    hasher = xxhash.xxh3_128()
    arr = np.asarray(var.values) if var._in_memory else None
    buf = bytearray()
    for idx in _blocks(var.shape, max(1, dtype.itemsize), _BLOCK_BYTES):
        block = np.asarray(arr[idx] if arr is not None else var[idx].values)
        for item in block.ravel().tolist():
            if not isinstance(item, str):
                raise UnsupportedForFingerprint(
                    f"object array element of type {type(item).__name__}"
                )
            try:
                data = item.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise UnsupportedForFingerprint("string is not valid UTF-8") from exc
            buf += len(data).to_bytes(8, "little")
            buf += data
            if len(buf) >= _STRING_BUFFER_BYTES:
                hasher.update(bytes(buf))
                buf.clear()
    if buf:
        hasher.update(bytes(buf))
    return hasher.hexdigest()


def _untouched_lazy_data(var: Any) -> Optional[Any]:
    """Return the lazy data object of ``var`` if nothing has altered it, else None.

    A variable opened from a file holds a ``MemoryCachedArray`` wrapping a
    ``CopyOnWriteArray`` wrapping the lazy file read. That object can change
    in place in exactly two ways: reading ``.values`` caches the data (after
    which the array can be edited freely, and ``_in_memory`` is True), and
    assigning into the variable copies the data privately and edits the copy
    (``_copied`` becomes True while ``_in_memory`` stays False). Everything
    else, such as indexing or replacing the variable, makes a new object.
    So the same object with neither flag set still reads what it read before.

    These are xarray internals. Anything unrecognised returns None, which
    only costs a re-read.
    """
    if MemoryCachedArray is None:
        return None
    try:
        if var._in_memory:
            return None
        data = var._data
        if type(data) is not MemoryCachedArray:
            return None
        inner = data.array
        if type(inner) is not CopyOnWriteArray or inner._copied is not False:
            return None
        return data
    except AttributeError:
        return None


class LazyHashMemo:
    """Data hashes of lazy variables, valid while each stays untouched.

    Entries are keyed by the identity of a variable's lazy data object and
    hold a reference to it, so an id cannot be reused by another object while
    its entry exists. An entry is used only if :func:`_untouched_lazy_data`
    still returns that same object.

    The memo assumes the files behind the lazy data do not change. The owner
    must :meth:`clear` it when that can no longer be assumed.
    """

    def __init__(self) -> None:
        self._entries: Dict[int, Tuple[Any, str, str]] = {}
        self._seen: Dict[int, Tuple[Any, str, str]] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries = {}
        self._seen = {}

    def _lookup(self, data: Any) -> Optional[Tuple[str, str]]:
        entry = self._entries.get(id(data))
        if entry is None or entry[0] is not data:
            return None
        self._seen[id(data)] = entry
        return entry[1], entry[2]

    def _store(self, data: Any, token: str, data_hash: str) -> None:
        entry = (data, token, data_hash)
        self._entries[id(data)] = entry
        self._seen[id(data)] = entry

    def _start_pass(self) -> None:
        self._seen = {}

    def _finish_pass(self) -> None:
        """Keep only entries used or added since ``_start_pass``."""
        self._entries = self._seen
        self._seen = {}


def _hash_variable_data(
    var: Any, memo: Optional[LazyHashMemo] = None
) -> Tuple[str, str]:
    """Return ``(dtype token, data hash)`` or raise UnsupportedForFingerprint."""
    dtype = var.dtype
    if not isinstance(dtype, np.dtype):
        raise UnsupportedForFingerprint(f"dtype {dtype!r}")
    if not (dtype in _RAW_DTYPES or dtype.kind in ("U", "O")):
        raise UnsupportedForFingerprint(f"dtype {dtype!r}")

    lazy = _untouched_lazy_data(var) if memo is not None else None
    if lazy is not None:
        cached = memo._lookup(lazy)
        if cached is not None:
            return cached

    if dtype in _RAW_DTYPES:
        result = str(dtype), _hash_raw(var, dtype)
    else:
        result = "str", _hash_strings(var, dtype)

    # Hashing must itself have left the variable untouched.
    if lazy is not None and _untouched_lazy_data(var) is lazy:
        memo._store(lazy, *result)
    return result


# --------------------------------------------------------------------------- #
# Attributes
# --------------------------------------------------------------------------- #


def _normalise_scalar(value: Any) -> List[Any]:
    """Return ``[kind, stored dtype, value]`` for one attribute scalar.

    The dtype is the one netCDF stores and a reload returns: numpy scalars
    keep their own, a Python int becomes int64 (uint64 above the int64 range)
    and a Python float becomes float64.
    """
    # bool first: it is an int subclass and h5netcdf cannot write it.
    if isinstance(value, (bool, np.bool_)):
        raise UnsupportedForFingerprint("bool attribute")
    if isinstance(value, str):
        return ["s", "str", str(value)]
    if isinstance(value, (int, np.integer)):
        if isinstance(value, np.integer) and value.dtype.itemsize > 8:
            raise UnsupportedForFingerprint("integer attribute wider than 64 bits")
        as_int = int(value)
        if not _INT_MIN <= as_int <= _INT_MAX:
            raise UnsupportedForFingerprint("integer attribute out of 64-bit range")
        if isinstance(value, np.integer):
            stored = value.dtype.name
        else:
            stored = "int64" if as_int < 2**63 else "uint64"
        return ["i", stored, as_int]
    if isinstance(value, (float, np.float16, np.float32, np.float64)):
        as_float = float(value)
        # np.float64 subclasses float, so check for a numpy scalar first.
        stored = value.dtype.name if isinstance(value, np.floating) else "float64"
        return ["f", stored, "nan" if math.isnan(as_float) else as_float.hex()]
    raise UnsupportedForFingerprint(f"attribute of type {type(value).__name__}")


def _normalise_attr(value: Any) -> List[Any]:
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise UnsupportedForFingerprint("attribute array is not 1-D")
        items = list(value)
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return _normalise_scalar(value)

    if not items:
        raise UnsupportedForFingerprint("empty sequence attribute")
    normalised = [_normalise_scalar(item) for item in items]
    # A sequence is stored as one array with one dtype, so elements of
    # different kinds or widths do not reload as they were given.
    if len({(kind, stored) for kind, stored, _ in normalised}) != 1:
        raise UnsupportedForFingerprint("mixed-type sequence attribute")
    if len(normalised) == 1:
        # One-element sequences come back from the file as scalars.
        return normalised[0]
    return ["l", normalised]


def _hash_attrs(attrs: Any, forbidden: frozenset = frozenset()) -> str:
    normalised: Dict[str, Any] = {}
    for key, value in attrs.items():
        if not isinstance(key, str):
            raise UnsupportedForFingerprint("non-string attribute name")
        if key in forbidden:
            raise UnsupportedForFingerprint(
                f"attribute {key!r} is interpreted when the file is decoded"
            )
        normalised[key] = _normalise_attr(value)
    return _hash_json(normalised)


# --------------------------------------------------------------------------- #
# Encodings
# --------------------------------------------------------------------------- #


def _as_dtype(value: Any) -> np.dtype:
    if value is None:  # np.dtype(None) is float64
        raise UnsupportedForFingerprint("encoding dtype None")
    try:
        return np.dtype(value)
    except Exception as exc:
        raise UnsupportedForFingerprint(f"encoding dtype {value!r}") from exc


def _check_dtype_encoding(var: Any, value: Any) -> None:
    dtype = var.dtype
    if dtype in _RAW_DTYPES:
        if _as_dtype(value) != dtype:
            raise UnsupportedForFingerprint(
                f"encoding dtype {value!r} differs from {dtype!r}"
            )
        return
    # String variables.
    if value is str:
        return
    enc = _as_dtype(value)
    if enc == np.dtype(object):
        return
    if dtype.kind == "U" and enc.kind == "U" and enc.itemsize >= dtype.itemsize:
        return
    raise UnsupportedForFingerprint(f"encoding dtype {value!r} on a string variable")


def _is_nan(value: Any) -> bool:
    return isinstance(value, (float, np.floating)) and bool(value != value)


def _hash_var_encoding(var: Any) -> str:
    encoding = var.encoding
    hashed: Dict[str, Any] = {}
    for key in encoding:
        if key in _IGNORED_VAR_ENCODINGS:
            continue
        if key == "dtype":
            _check_dtype_encoding(var, encoding[key])
        elif key == "_FillValue":
            # Absent and NaN-on-float are the same on disk. An explicit None
            # asks for no fill value, which does not survive a reload.
            if not (var.dtype in _FLOAT_DTYPES and _is_nan(encoding[key])):
                raise UnsupportedForFingerprint(
                    f"encoding _FillValue={encoding[key]!r} on dtype {var.dtype!r}"
                )
        elif key == "coordinates":
            if not isinstance(encoding[key], str):
                raise UnsupportedForFingerprint("non-string coordinates encoding")
            hashed["coordinates"] = str(encoding[key])
        else:
            raise UnsupportedForFingerprint(f"encoding key {key!r}")
    return _hash_json(hashed)


def _hash_group_encoding(encoding: Any) -> str:
    unlimited: List[str] = []
    for key, value in encoding.items():
        if key == "source":
            continue
        if key == "unlimited_dims":
            if value is None:
                raise UnsupportedForFingerprint("unlimited_dims=None")
            if isinstance(value, str):
                value = [value]
            unlimited = sorted(str(d) for d in value)
        else:
            raise UnsupportedForFingerprint(f"group encoding key {key!r}")
    return _hash_json({"unlimited_dims": unlimited})


# --------------------------------------------------------------------------- #
# Fingerprint
# --------------------------------------------------------------------------- #


def _fingerprint_variable(var: Any, memo: Optional[LazyHashMemo] = None) -> dict:
    # Cheap metadata checks first, so unsupported forms fail before any hashing.
    attrs = _hash_attrs(var.attrs, _DECODE_ATTRS)
    dtype = var.dtype
    if not isinstance(dtype, np.dtype) or not (
        dtype in _RAW_DTYPES or dtype.kind in ("U", "O")
    ):
        raise UnsupportedForFingerprint(f"dtype {dtype!r}")
    encoding = _hash_var_encoding(var)
    token, data_hash = _hash_variable_data(var, memo)
    return {
        "dims": [str(d) for d in var.dims],
        "shape": [int(s) for s in var.shape],
        "dtype": token,
        "attrs": attrs,
        "encoding": encoding,
        "hash": data_hash,
    }


def fingerprint_idata(idata: Any, memo: Optional[LazyHashMemo] = None) -> dict:
    """Fingerprint every group, variable, attribute and relevant encoding.

    Args:
        idata: The inference data.
        memo: If given, data hashes of untouched lazy variables are taken from
            it instead of re-reading them, and newly computed ones are added.
            After a completed pass it holds only variables still in ``idata``.

    Raises:
        UnsupportedForFingerprint: if any part of ``idata`` is not on the
            allow-list of forms that round-trip exactly through netCDF.
    """
    if memo is not None:
        memo._start_pass()
    groups: Dict[str, Any] = {}
    for group in idata.groups():
        ds = getattr(idata, group)
        variables = {}
        for name, var in ds.variables.items():
            variables[str(name)] = _fingerprint_variable(var, memo)
        if len(variables) != len(ds.variables):
            raise UnsupportedForFingerprint("variable names collide as strings")
        groups[str(group)] = {
            "attrs": _hash_attrs(ds.attrs, _DECODE_GROUP_ATTRS),
            "encoding": _hash_group_encoding(ds.encoding),
            "coords": sorted(str(c) for c in ds.coords),
            "vars": variables,
        }
    result = {
        "version": FINGERPRINT_VERSION,
        "attrs": _hash_attrs(idata.attrs),
        "groups": groups,
    }
    if memo is not None:
        # Only after a completed pass: one cut short by an exception has not
        # seen every variable, and its existing entries are still valid.
        memo._finish_pass()
    return result


# --------------------------------------------------------------------------- #
# Sidecar
# --------------------------------------------------------------------------- #

_STAT_FIELDS = (
    ("nc_size", "size"),
    ("nc_mtime_ns", "mtime_ns"),
    ("nc_ctime_ns", "ctime_ns"),
    ("nc_ino", "ino"),
    ("nc_dev", "dev"),
)


def _sidecar_path(nc_path: Path | str) -> Path:
    return Path(nc_path).parent / SIDECAR_NAME


def write_sidecar(nc_path: Path | str, baseline: Baseline) -> None:
    """Write the sidecar for ``nc_path`` via a tmp file and ``replace``.

    Nothing is fsynced: the replace makes the new sidecar visible atomically
    but gives no guarantee across power loss or an OS crash.
    """
    sidecar = _sidecar_path(nc_path)
    tmp = sidecar.with_name(sidecar.name + ".tmp")
    payload: Dict[str, Any] = {"version": FINGERPRINT_VERSION}
    for key, field in _STAT_FIELDS:
        payload[key] = getattr(baseline.identity, field)
    payload["fingerprint"] = baseline.fingerprint
    try:
        with tmp.open("w", encoding="utf-8") as fp:
            json.dump(payload, fp, allow_nan=False)
        tmp.replace(sidecar)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _valid_variable(var: Any) -> bool:
    return (
        isinstance(var, dict)
        and set(var) == {"dims", "shape", "dtype", "attrs", "encoding", "hash"}
        and _is_str_list(var["dims"])
        and isinstance(var["shape"], list)
        and all(_is_int(s) and s >= 0 for s in var["shape"])
        and isinstance(var["dtype"], str)
        and isinstance(var["attrs"], str)
        and isinstance(var["encoding"], str)
        and isinstance(var["hash"], str)
        and _HEX32.match(var["hash"]) is not None
    )


def _valid_group(group: Any) -> bool:
    return (
        isinstance(group, dict)
        and set(group) == {"attrs", "encoding", "coords", "vars"}
        and isinstance(group["attrs"], str)
        and isinstance(group["encoding"], str)
        and _is_str_list(group["coords"])
        and isinstance(group["vars"], dict)
        and all(_valid_variable(v) for v in group["vars"].values())
    )


def _valid_fingerprint(fp: Any) -> bool:
    return (
        isinstance(fp, dict)
        and set(fp) == {"version", "attrs", "groups"}
        and _is_int(fp["version"])
        and fp["version"] == FINGERPRINT_VERSION
        and isinstance(fp["attrs"], str)
        and isinstance(fp["groups"], dict)
        and all(_valid_group(g) for g in fp["groups"].values())
    )


def read_sidecar(nc_path: Path | str) -> Optional[Baseline]:
    """Return the baseline recorded for ``nc_path``, or None. Never raises.

    None is returned unless the sidecar parses, has the current version and
    schema, and its recorded stat fields equal those of ``nc_path`` now.
    """
    try:
        with _sidecar_path(nc_path).open("r", encoding="utf-8") as fp:
            payload = json.load(fp)
        if not isinstance(payload, dict):
            return None
        expected = {"version", "fingerprint"} | {key for key, _ in _STAT_FIELDS}
        if set(payload) != expected:
            return None
        if not _is_int(payload["version"]) or payload["version"] != FINGERPRINT_VERSION:
            return None
        if not all(_is_int(payload[key]) for key, _ in _STAT_FIELDS):
            return None
        if not _valid_fingerprint(payload["fingerprint"]):
            return None
        identity = FileIdentity.for_file(nc_path)
        for key, field in _STAT_FIELDS:
            if payload[key] != getattr(identity, field):
                return None
        return Baseline(identity=identity, fingerprint=payload["fingerprint"])
    except Exception:
        return None
