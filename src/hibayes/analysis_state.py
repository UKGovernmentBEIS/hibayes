from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Iterable,
    List,
    Optional,
    TYPE_CHECKING,
    Tuple,
)

import dill as pickle  # type: ignore # dill is used to pickle numpyro models as created dynamically
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arviz import InferenceData
from xarray import DataArray, Dataset, open_dataset

import arviz as az

from ._idata_fingerprint import (
    SIDECAR_NAME,
    Baseline,
    FileIdentity,
    LazyHashMemo,
    UnsupportedForFingerprint,
    fingerprint_idata,
    read_sidecar,
    write_sidecar,
)

try:  # xarray internals, used only to recognise untransformed lazy variables
    from xarray.backends.common import BackendArray
    from xarray.core.indexing import (
        CopyOnWriteArray,
        LazilyIndexedArray,
        MemoryCachedArray,
    )
except ImportError:  # pragma: no cover - every lazy variable is then loaded
    BackendArray = CopyOnWriteArray = LazilyIndexedArray = MemoryCachedArray = None  # type: ignore[assignment,misc]

try:  # xarray's cache of open files, used only to release handles on a file
    from xarray.backends.file_manager import FILE_CACHE as _XARRAY_FILE_CACHE
except ImportError:  # pragma: no cover - handles are then left as they are
    _XARRAY_FILE_CACHE = None  # type: ignore[assignment]

from .model import Model, ModelConfig
from .model.model_config import model_name
from .platform import PlatformConfig
from .utils import init_logger
from .utils.logger import (
    copy_session_log,
    log_to_file,
    stage_logs_requested,
)

if TYPE_CHECKING:
    from .process import Coords, Dims, Features


logger = init_logger()


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _json_default(obj: Any) -> Any:
    """JSON fallback: arrays and numpy scalars keep their values; anything else
    (figures, tables, ...) is written as its string form, as before.

    Without this an array diagnostic (r_hat, ess_bulk, bfmi ...) or a numpy
    coordinate value came back from a saved state as a string.
    """
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray) or type(obj).__module__.split(".")[0] in (
        "jax",
        "jaxlib",
    ):
        try:
            return np.asarray(obj).tolist()
        except Exception:
            return str(obj)
    return str(obj)


def _dump_json(obj: Dict[str, Any], fname: Path) -> None:
    if is_dataclass(obj):
        obj = asdict(obj)
    with fname.open("w", encoding="utf-8") as fp:
        json.dump(obj, fp, indent=2, default=_json_default)


def _load_json(fname: Path) -> Dict[str, Any]:
    with fname.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _reads_file_unchanged(var: Any, name: Hashable | None = None) -> bool:
    """True only if ``var`` is provably a plain, untransformed lazy read of a file.

    With ``name``, the variable must also read the file variable of that name:
    a lazy variable stored under another name (e.g. two variables swapped with
    ``assign``) would read someone else's values from the rewritten file.

    A variable opened from a netCDF file holds a chain of xarray wrappers ending
    in the backend array. It is "unchanged" when every lazy index in that chain
    selects everything. Anything unrecognised returns False, which only costs
    loading the variable. These are xarray internals: see `_load_transformed_lazy`.
    """
    if BackendArray is None:
        return False
    try:
        data = var._data
        for _ in range(32):
            if isinstance(data, BackendArray):
                return name is None or getattr(data, "variable_name", None) == name
            kind = type(data)
            if kind is LazilyIndexedArray:
                if not all(
                    isinstance(k, slice) and k == slice(None) for k in data.key.tuple
                ):
                    return False
            elif kind not in (MemoryCachedArray, CopyOnWriteArray) and not (
                # decoding wrappers (bool, string, mask/scale ...) are reapplied
                # identically to the rewritten file
                kind.__module__.startswith("xarray.coding.")
                or kind.__module__ == "xarray.conventions"
            ):
                return False
            data = data.array
    except AttributeError:
        return False
    return False


def _load_transformed_lazy(datasets: Iterable[Dataset], target: Path) -> None:
    """Load lazily transformed variables before ``target`` is overwritten. See #112.

    Data loaded from a netCDF file stays lazy, and xarray reopens the file by
    path whenever it reads. A lazy transformation (e.g. ``isel`` to thin or
    reorder draws) is stored as "read the file, then index", so once ``target``
    has been replaced by a file which already holds the transformed values, the
    live variable applies the transformation a second time.

    Variables which read the file untransformed are left lazy: they read the
    same values from the rewritten file. Only transformed variables are loaded,
    so this costs no more memory than the transformed data itself. A variable
    known to be backed by a different file is left alone.
    """
    if not target.exists():
        return
    target = _resolved(target)
    for ds in datasets:
        for name, var in ds.variables.items():
            try:
                if var._in_memory:
                    continue
            except AttributeError:
                pass  # cannot tell: load() is a no-op for in-memory data
            source = var.encoding.get("source")
            try:
                if source is not None and _resolved(Path(source)) != target:
                    continue
            except (TypeError, ValueError, OSError):
                pass
            if not _reads_file_unchanged(var, name):
                var.load()


def _release_file_handles(target: Path) -> None:
    """Close the handles xarray holds open on ``target`` before it is replaced.

    xarray keeps the files behind lazily loaded data open in a cache, and
    recent versions share one handle between everything in the process that
    reads the same path. A handle left open across ``replace`` keeps pointing
    at the old file, so a later ``load`` or ``open_dataset`` of the path would
    read the contents from before the save.

    Dropping a file from the cache is what xarray itself does when the cache
    is full: lazy data reopens the path the next time it is read. Untransformed
    lazy variables then read the same values from the new file; transformed
    ones were loaded by `_load_transformed_lazy`. The cache is an xarray
    internal, so any surprise here leaves the handles alone.
    """
    if _XARRAY_FILE_CACHE is None:
        return
    try:
        target = _resolved(target)
        for key in list(_XARRAY_FILE_CACHE):
            # key is (opener, args, mode, kwargs, manager_id); the path is in args
            if any(
                isinstance(arg, (str, os.PathLike)) and _resolved(Path(arg)) == target
                for arg in key[1]
            ):
                handle = _XARRAY_FILE_CACHE.pop(key, None)
                if handle is not None:
                    handle.close()
    except Exception:
        logger.debug("Could not release open handles on %s", target, exc_info=True)


def _idata_datasets(idata: InferenceData) -> List[Dataset]:
    names = list(getattr(idata, "_groups_all", None) or idata.groups())
    return [ds for ds in (getattr(idata, n, None) for n in names) if ds is not None]


# figure formats a plot style can ask for; never loaded back into a state
_FIGURE_SUFFIXES = {
    ".png",
    ".pdf",
    ".svg",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".eps",
    ".ps",
    ".webp",
}


def _save_figure(
    fig: plt.Figure,
    target: Path,
    written: Dict[Path, Any],
    incremental: bool,
    dpi: int = 300,
) -> None:
    """Save ``fig`` to ``target`` unless an incremental save already wrote it. See #110.

    ``written`` maps each file a state has written to what it wrote. A figure is
    skipped only if that very figure object was written to ``target`` by this
    state and the file is still there; a new figure under the same name is saved.
    """
    key = _resolved(target)
    if not (incremental and written.get(key) is fig and target.exists()):
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
        written[key] = fig
    plt.close(fig)  # free memory in long pipelines


def _save_csv(
    obj: pd.DataFrame | pd.Series,
    target: Path,
    written: Dict[Path, Any],
    incremental: bool,
) -> None:
    """Write ``obj`` to ``target`` as csv unless an incremental save already wrote
    exactly this content. Tables are compared by content, so one edited in place
    is rewritten. See #110."""
    text = obj.to_csv()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    key = _resolved(target)
    if incremental and written.get(key) == digest and target.exists():
        return
    with target.open("w", encoding="utf-8", newline="") as fp:
        fp.write(text)
    written[key] = digest


def _resolved(path: Path) -> Path:
    return Path(path).resolve()


# What a saved AnalysisState consists of. A directory can hold models and
# tables left by an earlier run with a different config; nothing is ever
# deleted, so the manifest is what says which of them belong to the state.
MANIFEST_NAME = "manifest.json"

# az.loo / az.waic results stored by the checkers, by the elpd diagnostic
# derived from them.
_ELPD_SOURCES = {"elpd_waic": "waic", "elpd_loo": "loo"}
# ArviZ reports elpd as elpd * factor on each scale.
_ELPD_SCALE_FACTORS = {"log": 1.0, "negative_log": -1.0, "deviance": -2.0}


def _elpd_entry(result: Any, key: str) -> Any:
    """Entry ``key`` of an az.loo / az.waic result: an ELPDData (a Series), or
    the one-column table it becomes when a saved state is loaded."""
    if isinstance(result, pd.Series):
        return result[key] if key in result.index else None
    if isinstance(result, pd.DataFrame) and result.shape[1] >= 1:
        return result.iloc[:, 0][key] if key in result.index else None
    return None


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _remove_sidecar(sidecar: Path) -> None:
    try:
        sidecar.unlink(missing_ok=True)
    except OSError:
        logger.warning(
            "Could not remove stale fingerprint sidecar %s", sidecar, exc_info=True
        )


class ModelAnalysisState:
    """State of the model analysis. This class is used to store the model, model configuration, inference data, and diagnostics."""

    def __init__(
        self,
        model: Model,  # the model function to be fitted
        model_config: "ModelConfig",  # model configuration
        platform_config: Optional[PlatformConfig] = None,  # platform configuration
        features: Optional["Features"] = None,
        test_features: Optional["Features"] = None,  # features for test data
        coords: Optional["Coords"] = None,
        dims: Optional["Dims"] = None,
        inference_data: Optional[
            InferenceData
        ] = None,  # inference data re the statistical model fit
        diagnostics: Optional[
            Dict[str, Any]
        ] = None,  # outcomes of the checkers e.g. rhat
        is_fitted: bool = False,
    ) -> None:
        self._model: Model = model
        self._model_config: "ModelConfig" = model_config
        self._platform_config: PlatformConfig = platform_config or PlatformConfig()
        self._features: "Features" = features or {}
        self._test_features: "Features" = test_features or {}
        self._coords: "Coords" | None = coords
        self._dims: "Dims" | None = dims

        self._inference_data: InferenceData = (
            inference_data
            if inference_data
            else InferenceData()  # now that checks can happenbefore fitting, smoother to merge inferencedata rather than override
        )
        self._diagnostics: Dict[str, Any] = diagnostics or {}
        self._is_fitted: bool = is_fitted
        # The log file of the run which fitted the model (see
        # utils.logger.active_log_file), set by fit() and kept with the model.
        self.log_file: str | None = None
        # Fingerprint of the inference data in the .nc file we last wrote or
        # loaded, used to detect changes for incremental saves.
        self._idata_baseline: Optional[Baseline] = None
        # Hashes of inference-data variables that are still unloaded, so that
        # repeated saves do not re-read them from disk.
        self._idata_hash_memo = LazyHashMemo()
        # Directories this object has saved to or been loaded from. Incremental
        # saves only trust existing files in these directories; files left by
        # another run (or another state) are always overwritten. See #94.
        self._synced_dirs: set[Path] = set()
        # Output files this object has written and what it wrote there, so an
        # incremental save does not render and write them again. See #110.
        self._written_outputs: Dict[Path, Any] = {}

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return model_name(self.model, self.model_config)

    @property
    def model(self) -> Callable:
        """Get the callable model function."""
        return self._model

    @property
    def story(self) -> str | None:
        """The model's story: the data generating process it assumes.

        Set with ``@model(story="...")``; None if the model has none.
        """
        return getattr(self.model, "story", None)

    @property
    def model_config(self) -> "ModelConfig":
        """Get the model configuration."""
        return self._model_config

    @model_config.setter
    def model_config(self, model_config: "ModelConfig") -> None:
        """Set the model configuration."""
        self._model_config = model_config

    @property
    def platform_config(self) -> PlatformConfig:
        """Get the platform configuration."""
        return self._platform_config

    @platform_config.setter
    def platform_config(self, platform_config: PlatformConfig) -> None:
        """Set the platform configuration."""
        self._platform_config = platform_config

    @property
    def inference_data(self) -> InferenceData | None:
        """Get the inference_data."""
        return self._inference_data

    @inference_data.setter
    def inference_data(self, inference_data: InferenceData) -> None:
        """Set the inference_data."""
        self._inference_data = inference_data

    @property
    def diagnostics(self) -> Dict[str, Any] | None:
        """Get the diagnostics."""
        return self._diagnostics

    @diagnostics.setter
    def diagnostics(self, diagnostics: Dict[str, Any]) -> None:
        """Set the diagnostics."""
        self._diagnostics = diagnostics

    def add_diagnostic(self, name: str, diagnostic: Any) -> None:
        """Add a diagnostic."""
        if self._diagnostics is None:
            self._diagnostics = {}
        self._diagnostics[name] = diagnostic

    def diagnostic(self, var: str) -> Any:
        """Get a specific result."""
        return self._diagnostics.get(var, None)

    def get_summary(self, **kwargs) -> pd.DataFrame:
        """
        Get or compute the ArviZ summary for this model's inference data.

        This method caches the full summary in diagnostics["summary"] to avoid
        redundant expensive computations. Both checkers and communicators should
        use this method instead of calling az.summary() directly.

        The summary is cached and returned at full precision, so checkers
        compare exact values against their thresholds. Pass round_to to get a
        rounded copy for display.

        Args:
            **kwargs: Additional keyword arguments passed to az.summary() when
                computing the summary (e.g., var_names, round_to). Note that the
                cached summary is computed without these kwargs; they are applied
                to filter/format the returned result.

        Returns:
            pd.DataFrame: The ArviZ summary, optionally filtered by var_names.
        """
        # Compute and cache full summary if not already present. ArviZ rounds
        # by default (r_hat to 2 decimals); round_to="none" keeps full precision.
        if "summary" not in self._diagnostics or self._diagnostics["summary"] is None:
            self._diagnostics["summary"] = az.summary(
                self.inference_data, round_to="none"
            )

        summary = self._diagnostics["summary"]

        # If var_names specified, filter the cached summary
        var_names = kwargs.get("var_names")
        if var_names is not None and isinstance(summary, pd.DataFrame):
            # Rows of exactly these variables: "accuracy" and "accuracy[...]",
            # but not another variable which merely starts with the same name
            # (e.g. "accuracy_difference").
            matching_rows = []
            for var in var_names:
                matching_rows.extend(
                    [
                        idx
                        for idx in summary.index
                        if idx == var or str(idx).startswith(f"{var}[")
                    ]
                )
            summary = summary.loc[summary.index.isin(matching_rows)]

        # Apply rounding if specified ("none" means unrounded, as in az.summary)
        round_to = kwargs.get("round_to")
        if (
            round_to is not None
            and round_to not in ("none", "None")
            and isinstance(summary, pd.DataFrame)
        ):
            summary = summary.round(round_to)

        return summary

    @property
    def is_fitted(self) -> bool:
        """Get the fitted status."""
        return self._is_fitted

    @is_fitted.setter
    def is_fitted(self, is_fitted: bool) -> None:
        """Set the fitted status."""
        self._is_fitted = is_fitted

    @property
    def link_function(self) -> Callable:
        """Get the link function."""
        return self.model_config.link_function

    @property
    def features(self) -> Dict[str, Any]:
        """Get the features."""
        return self._features

    @features.setter
    def features(self, features: "Features") -> None:
        """Set the features."""
        self._features = features

    @property
    def coords(self) -> "Coords" | None:
        """Get the coordinates."""
        return self._coords

    @coords.setter
    def coords(self, coords: "Coords") -> None:
        """Set the coordinates."""
        self._coords = coords

    @property
    def dims(self) -> "Dims" | None:
        """Get the dimensions."""
        return self._dims

    @dims.setter
    def dims(self, dims: "Dims") -> None:
        """Set the dimensions."""
        self._dims = dims

    @property
    def prior_features(self) -> Dict[str, Optional[Any]]:
        """Get the prior features. Basically all bar observables."""
        features: Dict[str, Optional[Any]] = {
            k: v for k, v in self._features.items() if k != "obs"
        }
        features["obs"] = None
        return features

    @property
    def test_features(self) -> "Features":
        """Get the test features."""
        return self._test_features

    @test_features.setter
    def test_features(self, test_features: "Features") -> None:
        """Set the test features."""
        self._test_features = test_features

    @property
    def prior_test_features(self) -> Dict[str, Optional[Any]]:
        """Get the prior test features. Basically all bar observables."""
        if not self._test_features:
            return {}
        features: Dict[str, Optional[Any]] = {
            k: v for k, v in self._test_features.items() if k != "obs"
        }
        features["obs"] = None
        return features

    def save(self, path: Path, incremental: bool = False) -> None:
        """
        save the model state

        Folder layout:

            <path>/
              ├── diagnostics/
              │     ├── <figures>.png
              │     └── inference_data_<computed diagnostic statistics>.csv/.nc
              ├── metadata.json  (is_fitted, and log_file: the log of the
              │     run which fitted the model, in that run's logs/)
              ├── model_config.json
              ├── features.pkl
              ├── coords.json
              ├── diagnostics.json
              ├── inference_data.nc native netcdf - see arviz for more info
              └── inference_data.fingerprint.json content fingerprint of the .nc

        Args:
            path: Directory to save the model state to.
            incremental: If True, skip saving heavy immutable data (features, model.pkl)
                         if this object already wrote them to (or was loaded from)
                         ``path``. Files in ``path`` left by anything else are
                         overwritten. Diagnostics may change during communicate, so
                         they are still saved, but a figure this object already
                         wrote to ``path`` and a table whose content is unchanged
                         are not written again.
                         inference_data.nc is skipped only when, in addition, a
                         content fingerprint of the inference data (values, dtypes,
                         dims, attributes and relevant encodings) equals the one
                         recorded for the file on disk in
                         ``inference_data.fingerprint.json``.

        Inference data with unsupported dtypes, attributes or encodings (including
        lossy encodings such as ``scale_factor``) cannot be fingerprinted and is
        rewritten on every save.

        Fingerprinting reads variables that are still lazily loaded from disk.
        Their hashes are remembered for as long as they stay unloaded and
        unmodified, so only the first save after a load pays for that read.

        The fingerprint file is written whenever ``inference_data.nc`` is
        written, incremental or not, and is only trusted while the size,
        timestamps and inode of ``inference_data.nc`` are the ones it recorded.
        """
        _ensure_dir(path)
        incremental = incremental and _resolved(path) in self._synced_dirs

        _dump_json(
            {
                "is_fitted": self.is_fitted,
                "story": self.story,
                "log_file": self.log_file,
            },
            path / "metadata.json",
        )

        self.model_config.save(path / "model_config.json")

        # Save platform config
        _dump_json(self.platform_config, path / "platform_config.json")

        # These don't change after initial model setup - skip if incremental and exists
        if self.features:
            features_path = path / "features.pkl"
            if not incremental or not features_path.exists():
                with features_path.open("wb") as fp:
                    pickle.dump(self.features, fp)

        if self.test_features:
            test_features_path = path / "test_features.pkl"
            if not incremental or not test_features_path.exists():
                with test_features_path.open("wb") as fp:
                    pickle.dump(self.test_features, fp)

        if self.coords is not None:
            coords_path = path / "coords.json"
            if not incremental or not coords_path.exists():
                _dump_json(self.coords, coords_path)

        if self.dims is not None:
            dims_path = path / "dims.json"
            if not incremental or not dims_path.exists():
                _dump_json(self.dims, dims_path)

        # Model function doesn't change - skip if incremental and exists
        model_path = path / "model.pkl"
        if not incremental or not model_path.exists():
            with model_path.open("wb") as fp:
                pickle.dump(self.model, fp)

        # Diagnostics can change during communicate - always save
        if self.diagnostics:
            _ensure_dir(path / "diagnostics")
            _dump_json(self.diagnostics, path / "diagnostics" / "diagnostics.json")
            # if any objects save them separately (strings are skipped)
            for name, obj in self.diagnostics.items():
                # save any figures separately as pngs
                if isinstance(obj, plt.Figure):
                    _save_figure(
                        obj,
                        path / "diagnostics" / f"{name}.png",
                        self._written_outputs,
                        incremental,
                    )
                # if any dataframes/series save as .csv
                # az.summary returns pd.DataFrame or xarray.Dataset
                # az.loo, az.waic return ELPDData objects, which inherit from pd.Series
                elif isinstance(obj, pd.DataFrame) or isinstance(obj, pd.Series):
                    _save_csv(
                        obj,
                        path / "diagnostics" / f"inference_data_{name}.csv",
                        self._written_outputs,
                        incremental,
                    )
                # xarray.DataArray (e.g. loo_i, pareto_k, waic_i): save as .csv
                # so per-observation values are recoverable. See issue #77.
                elif isinstance(obj, DataArray):
                    _save_csv(
                        obj.to_dataframe(),
                        path / "diagnostics" / f"inference_data_{name}.csv",
                        self._written_outputs,
                        incremental,
                    )
                # if any xarray.Dataset objects, save as .nc
                # az.summary returns pd.DataFrame or xarray.Dataset
                elif isinstance(obj, Dataset):
                    target = path / "diagnostics" / f"inference_data_{name}.nc"
                    tmp = target.with_suffix(
                        ".tmp.nc"
                    )  # arviz lazily load the inf data so it remains open. This seems to be the best approach to saving the file
                    _load_transformed_lazy([obj], target)
                    obj.to_netcdf(tmp)
                    _release_file_handles(target)
                    tmp.replace(target)

        wrote_inference_data = self._save_inference_data(path, incremental)

        self._synced_dirs.add(_resolved(path))
        # not for an incremental save which had nothing new to write
        if wrote_inference_data or not incremental:
            logger.info(f"Saved model {self.model_name} to {path}")

    def _save_inference_data(self, path: Path, incremental: bool) -> bool:
        """Write inference_data.nc unless an incremental save can prove it is current.

        The .nc is written to a tmp file and moved into place with ``replace``
        (arviz loads lazily, so the existing file may still be open). The
        in-memory baseline is cleared and the old sidecar removed before the
        replace, so a fingerprint never outlives the file it describes; writing
        the inference data always takes priority over the fingerprint cache.
        These guarantees cover exceptions and ordinary process crashes only:
        nothing is fsynced.

        The fingerprint is computed on every call, since a non-incremental save
        still records it for later ones. ``_idata_hash_memo`` keeps that cheap
        for lazy variables, and is cleared whenever the file on disk is not the
        one the baseline describes.

        Returns:
            True if inference_data.nc was written.
        """
        target = path / "inference_data.nc"
        sidecar = path / SIDECAR_NAME
        idata = self._inference_data
        if idata is None:
            # Nothing to write; any existing file is left as it is.
            return False

        baseline = self._idata_baseline
        if baseline is not None and not baseline.identity.matches(target):
            baseline = None
        if baseline is None:
            # The file is not the one we last wrote or loaded, so lazy
            # variables may no longer read what they read when hashed.
            self._idata_hash_memo.clear()

        try:
            current = fingerprint_idata(idata, self._idata_hash_memo)
        except UnsupportedForFingerprint:
            logger.debug("Inference data not fingerprintable; rewriting", exc_info=True)
            current = None
        except Exception:
            logger.warning(
                "Fingerprinting inference data failed; rewriting", exc_info=True
            )
            current = None

        if (
            incremental
            and baseline is not None
            and current is not None
            and baseline.fingerprint == current
        ):
            return False

        tmp = target.with_suffix(".tmp.nc")
        try:
            # Replacing the file under lazily transformed data corrupts it, so
            # load that part first. See #112.
            _load_transformed_lazy(_idata_datasets(idata), target)
            idata.to_netcdf(tmp)
            # Invalidate before the replace: from here until a new sidecar has
            # been written, nothing may claim to describe the file on disk.
            self._idata_baseline = None
            _remove_sidecar(sidecar)
            _release_file_handles(target)
            tmp.replace(target)
        except BaseException:
            _unlink_quietly(tmp)
            raise

        if current is None:
            # Retry in case the removal above failed. A sidecar that still
            # survives no longer matches the new file's identity.
            _remove_sidecar(sidecar)
            return True
        try:
            new_baseline = Baseline(FileIdentity.for_file(target), current)
            write_sidecar(target, new_baseline)
            self._idata_baseline = new_baseline
        except Exception:
            logger.warning(
                "Saved inference data but could not write its fingerprint sidecar",
                exc_info=True,
            )
            _remove_sidecar(sidecar)
        return True

    @classmethod
    def load(cls, path: Path) -> "ModelAnalysisState":
        """Recreate ModelAnalysisState from path."""
        if not path.exists():
            raise FileNotFoundError(path)

        meta = _load_json(path / "metadata.json")
        is_fitted: bool = meta.get("is_fitted", False)

        with (path / "model.pkl").open("rb") as fp:
            model: "Model" = pickle.load(fp)

        features = None
        if (path / "features.pkl").exists():
            with (path / "features.pkl").open("rb") as fp:
                features: "Features" = pickle.load(fp)
        test_features = None
        if (path / "test_features.pkl").exists():
            with (path / "test_features.pkl").open("rb") as fp:
                test_features: "Features" = pickle.load(fp)
        coords = None
        if (path / "coords.json").exists():
            coords = _load_json(path / "coords.json")

        dims = None
        if (path / "dims.json").exists():
            dims = _load_json(path / "dims.json")

        model_config = ModelConfig.from_dict(_load_json(path / "model_config.json"))

        # Load platform config
        platform_config = None
        if (path / "platform_config.json").exists():
            platform_config = PlatformConfig.from_dict(
                _load_json(path / "platform_config.json")
            )

        diagnostics = None
        if (path / "diagnostics" / "diagnostics.json").exists():
            diagnostics = _load_json(path / "diagnostics" / "diagnostics.json")
        elif (path / "diagnostics.json").exists():  # For backward compatibility
            diagnostics = _load_json(path / "diagnostics.json")

        if diagnostics is not None:
            diag_dir = path / "diagnostics"
            for name in list(diagnostics.keys()):
                csv_path = diag_dir / f"inference_data_{name}.csv"
                nc_path = diag_dir / f"inference_data_{name}.nc"
                if csv_path.exists():
                    diagnostics[name] = pd.read_csv(csv_path, index_col=0)
                elif nc_path.exists():
                    diagnostics[name] = open_dataset(nc_path)

        inference_data = None
        if (path / "inference_data.nc").exists():
            inference_data = InferenceData.from_netcdf(path / "inference_data.nc")
        elif is_fitted:
            logger.warning("%s is marked as fitted but has no inference_data.nc", path)

        state = cls(
            model=model,
            model_config=model_config,
            platform_config=platform_config,
            features=features,
            test_features=test_features,
            coords=coords,
            dims=dims,
            inference_data=inference_data,
            diagnostics=diagnostics,
            is_fitted=is_fitted,
        )
        state.log_file = meta.get("log_file")
        state._synced_dirs.add(_resolved(path))
        state._idata_baseline = read_sidecar(path / "inference_data.nc")
        return state


class AnalysisState:
    """State of the analysis. This class is used to store, data, features, model,
    results and configuration of the analysis.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        processed_data: Optional[pd.DataFrame] = None,  # processed data
        features: Optional[
            "Features"
        ] = None,  # extracted features and to be shared with the models
        test_features: Optional[
            "Features"
        ] = None,  # features for test data if separate from training
        coords: Optional[
            "Coords"
        ] = None,  # map dimensinos to coordinates - used for nice plotting vars
        dims: Optional[
            "Dims"
        ] = None,  # variable names to coordinates - used for nice plotting vars
        models: Optional[List[ModelAnalysisState]] = None,
        communicate: Optional[Dict[str, plt.Figure | pd.DataFrame]] = None,
        logs: Optional[Dict[str, List[str]]] = None,  # logs keyed by stage name
        display_stats: Optional[Dict[str, Any]] = None,  # persistent display statistics
    ) -> None:
        self._data: pd.DataFrame = (
            data  # extracted data from inspect eval logs see hibayes.load for details
        )
        self._processed_data: pd.DataFrame | None = (
            processed_data  # processed data, e.g. grouping, filtering etc
        )
        self._features: "Features" = features if features is not None else {}
        self._test_features: "Features" = (
            test_features if test_features is not None else {}
        )
        self._coords: "Coords" | None = coords
        self._dims: "Dims" | None = dims
        self._models: List[ModelAnalysisState] = models if models is not None else []
        self._communicate: Dict[str, plt.Figure | pd.DataFrame] = (
            communicate if communicate is not None else {}  # plots of findings
        )
        # per-plot save settings (file formats, dpi), keyed like _communicate
        self._plot_save_options: Dict[str, Dict[str, Any]] = {}
        self._logs: Dict[str, List[str]] = logs if logs is not None else {}
        self._display_stats: Dict[str, Any] = (
            display_stats if display_stats is not None else {}
        )
        # Directories this state has saved to or been loaded from; see
        # ModelAnalysisState._synced_dirs and #94.
        self._synced_dirs: set[Path] = set()
        # See ModelAnalysisState._written_outputs and #110.
        self._written_outputs: Dict[Path, Any] = {}
        # Names of communicate tables which were read from a saved state and
        # have not been produced again since. A communicator run again on a
        # loaded state writes its table over the loaded one, rather than next
        # to it under a "_1" name.
        self._loaded_tables: set[str] = set()

    @property
    def data(self) -> pd.DataFrame:
        """Get the data."""
        return self._data

    @data.setter
    def data(self, data: pd.DataFrame) -> None:
        """Set the data."""
        self._data = data

    @property
    def processed_data(self) -> pd.DataFrame | None:
        """Get the processed data."""
        return self._processed_data

    @processed_data.setter
    def processed_data(self, processed_data: pd.DataFrame) -> None:
        """Set the processed data."""
        self._processed_data = processed_data

    @property
    def features(self) -> Dict[str, Any]:
        """Get the features."""
        return self._features

    @features.setter
    def features(self, features: "Features") -> None:
        """Set the features."""
        self._features = features

    @property
    def prior_features(self) -> Dict[str, Optional[Any]]:
        """Get the prior features. Bascally all bar observables."""
        features: Dict[str, Optional[Any]] = {
            k: v for k, v in self._features.items() if k != "obs"
        }
        features["obs"] = None  # add obs as None for numpyro

        return features

    def feature(self, feature_name: str) -> Any:
        """Get a specific feature."""
        return self._features.get(feature_name, None)

    @property
    def test_features(self) -> "Features":
        """Get the test features."""
        return self._test_features

    @test_features.setter
    def test_features(self, features: "Features") -> None:
        """Set the test features."""
        self._test_features = features

    def test_feature(self, feature_name: str) -> Any:
        """Get a specific test feature."""
        return self._test_features.get(feature_name, None)

    @property
    def prior_test_features(self) -> Dict[str, Optional[Any]]:
        """Get the prior test features. Bascally all bar observables."""
        features: Dict[str, Optional[Any]] = {
            k: v for k, v in self._test_features.items() if k != "obs"
        }
        features["obs"] = None  # add obs as None for numpyro

        return features

    @property
    def coords(self) -> "Coords" | None:
        """Get the coordinates."""
        return self._coords

    @coords.setter
    def coords(self, coords: "Coords") -> None:
        """Set the coordinates."""
        self._coords = coords

    def coord(self, coord_name: str) -> list | None:
        """Get a specific coordinate."""
        return self._coords[coord_name] if self._coords else None

    @property
    def dims(self) -> "Dims" | None:
        """Get the dimensions."""
        return self._dims

    @dims.setter
    def dims(self, dims: "Dims") -> None:
        """Set the dimensions."""
        self._dims = dims

    def dim(self, dim_name: str) -> list | None:
        """Get a specific dimension."""
        return self._dims[dim_name] if self._dims else None

    @property
    def communicate(self) -> Dict[str, plt.Figure | pd.DataFrame] | None:
        """Get the communicate."""
        return self._communicate

    def communicate_item(self, item_name: str) -> plt.Figure | pd.DataFrame:
        """Get a specific communicate item."""
        if self._communicate is None:
            raise ValueError("Communicate is not set.")

        return self._communicate[item_name]

    def _name_is_taken(self, name: str) -> bool:
        """Whether this run has already produced a communicate item called ``name``.

        A table loaded from a saved state does not count: see ``_loaded_tables``.
        """
        return (
            self._communicate is not None
            and name in self._communicate
            and name not in self._loaded_tables
        )

    def _get_unique_name(self, base_name: str) -> str:
        """Get a unique name by adding a counter if the base name already exists."""
        if not self._name_is_taken(base_name):
            return base_name

        counter = 1
        while self._name_is_taken(f"{base_name}_{counter}"):
            counter += 1
        return f"{base_name}_{counter}"

    def add_plot(
        self,
        plot: plt.Figure,
        plot_name: str,
        *,
        formats: List[str] | None = None,
        dpi: int | None = None,
    ) -> None:
        """Add a plot to the communicate.

        Args:
            plot: The figure.
            plot_name: File name stem the figure is saved under.
            formats: File formats to save, e.g. ``["png", "pdf"]``. Defaults to
                the plot style in effect (see ``hibayes.communicate.style``).
            dpi: Resolution for raster formats. Defaults to the style in effect.
        """
        from .communicate.style import PlotStyle, active_style

        # validates formats/dpi; unset values fall back to the active style
        save_style = active_style().merge(PlotStyle(formats=formats, dpi=dpi))

        # limit max len of plot_name
        if len(plot_name) > 100:
            plot_name = plot_name[:100]
            logger.warning(
                f"Plot name too long, truncated to 100 characters: {plot_name}"
            )
        if self._communicate is None:
            self._communicate = {}
        unique_name = self._get_unique_name(plot_name)
        self._loaded_tables.discard(unique_name)
        self._communicate[unique_name] = plot
        self._plot_save_options[unique_name] = {
            "formats": list(save_style.formats),
            "dpi": save_style.dpi,
        }

    def add_table(self, table: pd.DataFrame, table_name: str) -> None:
        """Add a table to the communicate."""
        if len(table_name) > 100:
            table_name = table_name[:100]
            logger.warning(
                f"Table name too long, truncated to 100 characters: {table_name}"
            )
        if self._communicate is None:
            self._communicate = {}
        unique_name = self._get_unique_name(table_name)
        self._loaded_tables.discard(unique_name)
        self._communicate[unique_name] = table

    @property
    def logs(self) -> Dict[str, List[str]]:
        """Get all logs (dict keyed by stage name)."""
        return self._logs

    @logs.setter
    def logs(self, logs: Dict[str, List[str]]) -> None:
        """Set the logs."""
        self._logs = logs

    def get_stage_logs(self, stage: str) -> List[str]:
        """Get logs for a specific stage."""
        return self._logs.get(stage, [])

    def add_log(self, log_entry: str, stage: str, level: int = logging.INFO) -> None:
        """Add a log entry for a specific stage (and to the persistent log file,
        at the given logging level)."""
        log_to_file(f"[{stage}] {log_entry}", level)
        if stage not in self._logs:
            self._logs[stage] = []
        self._logs[stage].append(log_entry)

    @property
    def models(self) -> List[ModelAnalysisState]:
        """Get the models."""
        return self._models

    @models.setter
    def models(self, models: List[ModelAnalysisState]) -> None:
        """Set the models."""
        self._models = models

    @property
    def display_stats(self) -> Dict[str, Any]:
        """Get the display statistics."""
        return self._display_stats

    @display_stats.setter
    def display_stats(self, display_stats: Dict[str, Any]) -> None:
        """Set the display statistics."""
        self._display_stats = display_stats

    def add_model(self, model: ModelAnalysisState) -> None:
        """Add a model to the analysis state."""
        if not model.features:
            model.features = self.features
        if not model.test_features:
            model.test_features = self.test_features
        if not model.coords:
            model.coords = self.coords
        if not model.dims:
            model.dims = self.dims

        # Models are saved to models/<model_name>/, so two with one name would
        # share a directory. A model added under a name already in the state
        # (e.g. the model stage run again on a state it has already fitted)
        # replaces the earlier one, as it does on disk.
        for i, existing in enumerate(self._models):
            if existing is not model and existing.model_name == model.model_name:
                logger.warning(
                    f"Model {model.model_name!r} is already in the analysis state; "
                    "replacing it. Set distinct tags to keep several fits of one "
                    "model."
                )
                self._models[i] = model
                return
        if not any(existing is model for existing in self._models):
            self._models.append(model)

    def get_model(self, model_name: str) -> ModelAnalysisState:
        """Get a model by name."""
        for model in self.models:
            if model.model_name == model_name:
                return model
        raise ValueError(f"Model {model_name} not found in analysis state.")

    @staticmethod
    def _selection_value(model: ModelAnalysisState, with_respect_to: str) -> Any:
        """The value of a diagnostic to rank models by.

        ``elpd_waic`` / ``elpd_loo`` are returned on the log scale (higher is
        better) whatever scale the checker was run with: where the az.waic /
        az.loo result is stored alongside, the elpd is read from it together
        with its scale, so "deviance" (-2 * elpd) or "negative_log" (-elpd)
        does not turn the ranking upside down. Anything else is returned as
        stored.
        """
        val = model.diagnostic(with_respect_to)
        source = _ELPD_SOURCES.get(with_respect_to)
        if source is not None:
            result = model.diagnostic(source)
            try:
                raw = _elpd_entry(result, with_respect_to)
                scale = _elpd_entry(result, "scale")
                factor = _ELPD_SCALE_FACTORS.get(str(scale))
                if raw is not None and factor is not None:
                    return float(raw) / factor
            except (TypeError, ValueError, KeyError):
                pass
        if isinstance(val, str):
            # a value an older save wrote as text
            try:
                return float(val)
            except ValueError:
                return val
        return val

    def get_best_model(
        self, with_respect_to: str = "elpd_waic", minimum: bool = False
    ) -> ModelAnalysisState:
        """
        Get the best model based on a diagnostic metric (higher is better by default).

        Args:
            with_respect_to (str): The diagnostic metric to use for comparison. This needs
            to be an attribute calculated by the checkers and added to diagnoistics.
            ``elpd_waic`` and ``elpd_loo`` are compared on the log scale whatever
            scale the checker reported them on (see ``_selection_value``).
            minimum (bool): If True, the model with the minimum value of the diagnostic is
            returned. Use this for lower-is-better metrics; by default the model with the
            maximum value is returned (appropriate for e.g. elpd_waic where higher is better).

        """
        # Collect models that have the specified diagnostic
        candidates: List[Tuple[float, ModelAnalysisState]] = []
        for model in self.models:
            if model.diagnostic(with_respect_to) is not None:
                candidates.append(
                    (self._selection_value(model, with_respect_to), model)
                )

        if not candidates:
            raise ValueError(f"No models have diagnostic '{with_respect_to}'.")

        # Select the model with best metric
        best_value, best_model = (
            min(candidates, key=lambda x: x[0])
            if minimum
            else max(candidates, key=lambda x: x[0])
        )
        return best_model

    def save(self, path: Path, incremental: bool = False) -> None:
        """
        save the analysis state

        Folder layout:

            <path>/
              ├── data.parquet
              ├── manifest.json  (the models and communicate tables which
              │     make up this state; ``load`` reads only those, so what an
              │     earlier run left in the directory is not picked up)
              ├── logs/
              │     ├── {timestamp}_{command}_{id}.log  (the run's log, see
              │     │     utils.logger.file_logging)
              │     └── logs_<stage>.txt  (only with HIBAYES_LOG_FORMAT=txt)
              ├── communicate/
              │     ├── <name>.png
              │     └── <name>.parquet
              └── models/
                    └── <model_name>/ then see ModelAnalysisState.save

        Args:
            path: Directory to save the analysis state to.
            incremental: If True, skip saving heavy immutable data (data.parquet,
                         processed_data.parquet, features.pkl) if this state already
                         wrote them to (or was loaded from) ``path``. Files in
                         ``path`` left by another run are overwritten. Communicate
                         outputs and model states are still saved, except a figure
                         this state already wrote to ``path`` and a table whose
                         content is unchanged, which are not written again; see
                         ``ModelAnalysisState.save`` for what an incremental save
                         of a model state skips.
        """
        _ensure_dir(path)
        # Each model decides for itself whether its directory is in sync.
        models_incremental = incremental
        incremental = incremental and _resolved(path) in self._synced_dirs

        data_path = path / "data.parquet"
        if not incremental or not data_path.exists():
            self.data.to_parquet(
                data_path,
                engine="pyarrow",  # auto might result in different engines in different setups)
                compression="snappy",
            )

        if self.processed_data is not None:
            processed_data_path = path / "processed_data.parquet"
            if not incremental or not processed_data_path.exists():
                self.processed_data.to_parquet(
                    processed_data_path,
                    engine="pyarrow",  # auto might result in different engines in different setups)
                    compression="snappy",
                )

        if self.features:
            features_path = path / "features.pkl"
            if not incremental or not features_path.exists():
                with features_path.open("wb") as fp:
                    pickle.dump(self.features, fp)

        if self.test_features:
            test_features_path = path / "test_features.pkl"
            if not incremental or not test_features_path.exists():
                with test_features_path.open("wb") as fp:
                    pickle.dump(self.test_features, fp)

        if self.coords is not None:
            coords_path = path / "coords.json"
            if not incremental or not coords_path.exists():
                _dump_json(self.coords, coords_path)

        if self.dims is not None:
            dims_path = path / "dims.json"
            if not incremental or not dims_path.exists():
                _dump_json(self.dims, dims_path)

        # Save display stats
        if self._display_stats:
            _dump_json(self._display_stats, path / "display_stats.json")

        if self._communicate:
            comm_path = path / "communicate"
            _ensure_dir(comm_path)

            for name, obj in self._communicate.items():
                if isinstance(obj, plt.Figure):
                    options = self._plot_save_options.get(name, {})
                    for fmt in options.get("formats") or ["png"]:
                        _save_figure(
                            obj,
                            comm_path / f"{name}.{fmt}",
                            self._written_outputs,
                            incremental,
                            dpi=options.get("dpi") or 300,
                        )
                elif isinstance(obj, pd.DataFrame):
                    _save_csv(
                        obj,
                        comm_path / f"{name}.csv",
                        self._written_outputs,
                        incremental,
                    )
                else:
                    raise TypeError(
                        f"Unsupported communicate object type for '{name}': {type(obj)}"
                    )

        models_root = path / "models"
        _ensure_dir(models_root)

        for model_state in self._models:
            model_dir = models_root / model_state.model_name
            # Defence in depth for #96: ModelConfig rejects tags with path
            # separators, but never write a model outside models/.
            if model_dir.resolve().parent != models_root.resolve():
                raise ValueError(
                    f"Model name {model_state.model_name!r} would be saved outside "
                    f"{models_root}; model names must be plain directory names."
                )
            model_state.save(model_dir, incremental=models_incremental)

        # Written last, once everything it names is on disk.
        _dump_json(
            {
                "version": 1,
                "models": [m.model_name for m in self._models],
                "tables": [
                    name
                    for name, obj in (self._communicate or {}).items()
                    if isinstance(obj, pd.DataFrame)
                ],
            },
            path / MANIFEST_NAME,
        )

        self._synced_dirs.add(_resolved(path))

        # Last, and best effort: a logging problem must not lose the results.
        # The persistent log file is written as the run goes (see
        # utils.logger.file_logging); here it is only put next to the results.
        logs_dir = path / "logs"
        try:
            if stage_logs_requested():
                self._write_stage_logs(logs_dir)
            else:
                copy_session_log(logs_dir)
        except OSError as e:
            logger.warning(f"Could not save the logs to {logs_dir}: {e}")

    def _write_stage_logs(self, logs_dir: Path) -> None:
        """Write logs/logs_<stage>.txt for each stage (HIBAYES_LOG_FORMAT=txt)."""
        stage_logs = {stage: logs for stage, logs in self._logs.items() if logs}
        if not stage_logs:
            return
        _ensure_dir(logs_dir)
        for stage_name, log_entries in stage_logs.items():
            log_file = logs_dir / f"logs_{stage_name}.txt"
            with log_file.open("w", encoding="utf-8") as fp:
                for log_entry in log_entries:
                    fp.write(f"{log_entry}\n")

    @classmethod
    def load(cls, path: Path) -> "AnalysisState":
        """load AnalysisState from path."""
        if not path.exists():
            raise FileNotFoundError(path)

        data = pd.read_parquet(path / "data.parquet")

        processed_data = None
        if (path / "processed_data.parquet").exists():
            processed_data = pd.read_parquet(path / "processed_data.parquet")

        # Features
        features = None
        test_features = None
        if (path / "features.pkl").exists():
            with (path / "features.pkl").open("rb") as fp:
                features: "Features" = pickle.load(fp)

        if (path / "test_features.pkl").exists():
            with (path / "test_features.pkl").open("rb") as fp:
                test_features: "Features" = pickle.load(fp)

        if (path / "coords.json").exists():
            coords: "Coords" = _load_json(path / "coords.json")
        else:
            coords = None
        if (path / "dims.json").exists():
            dims: "Dims" = _load_json(path / "dims.json")
        else:
            dims = None

        # Load display stats
        display_stats = {}
        if (path / "display_stats.json").exists():
            display_stats = _load_json(path / "display_stats.json")

        # Which models and tables belong to this state. A state saved before
        # there was a manifest has none: everything in the directory is loaded.
        manifest_models, manifest_tables = cls._read_manifest(path)

        # figures and tables!
        communicate: Dict[str, plt.Figure | pd.DataFrame] = {}
        comm_path = path / "communicate"
        if comm_path.exists():
            for p in sorted(comm_path.iterdir()):
                stem, suffix = p.stem, p.suffix.lower()
                if suffix in _FIGURE_SUFFIXES:
                    continue  # skip loading figures to save memory
                elif suffix == ".csv":
                    if manifest_tables is not None and stem not in manifest_tables:
                        logger.info(
                            f"Not loading {p}: it is not part of the saved state "
                            f"(not listed in {MANIFEST_NAME})."
                        )
                        continue
                    # tables are written with their index as the first column
                    communicate[stem] = pd.read_csv(p, index_col=0)
                else:
                    logger.warning(
                        f"Unsupported file type in communicate directory: {p}. Supported types are .png and .parquet."
                    )
                    continue

        models_root = path / "models"
        models: List[ModelAnalysisState] = []
        if models_root.exists():
            if manifest_models is None:
                model_dirs = sorted(d for d in models_root.iterdir() if d.is_dir())
            else:
                # in the order the models were added, which is the config's
                model_dirs = []
                for name in manifest_models:
                    model_dir = models_root / name
                    if model_dir.resolve().parent != models_root.resolve():
                        logger.warning(
                            f"Ignoring model {name!r} listed in {MANIFEST_NAME}: "
                            f"it is not a directory name inside {models_root}."
                        )
                    elif not model_dir.is_dir():
                        logger.warning(
                            f"Model {name!r} is listed in {MANIFEST_NAME} but "
                            f"{model_dir} does not exist; it is not loaded."
                        )
                    else:
                        model_dirs.append(model_dir)
                ignored = sorted(
                    d.name
                    for d in models_root.iterdir()
                    if d.is_dir() and d.name not in manifest_models
                )
                if ignored:
                    logger.info(
                        f"Not loading models {ignored} from {models_root}: they "
                        f"are not part of the saved state (not listed in "
                        f"{MANIFEST_NAME})."
                    )
            for model_dir in model_dirs:
                models.append(ModelAnalysisState.load(model_dir))

        state = cls(
            data=data,
            processed_data=processed_data,
            models=models,
            features=features,
            test_features=test_features,
            coords=coords,
            dims=dims,
            communicate=communicate,
            display_stats=display_stats,
        )
        state._loaded_tables = set(communicate)
        state._synced_dirs.add(_resolved(path))
        return state

    @staticmethod
    def _read_manifest(
        path: Path,
    ) -> Tuple[Optional[List[str]], Optional[set[str]]]:
        """The model names (in order) and table names listed in the manifest
        of the state saved in ``path``; ``None`` for each if there is no
        usable manifest, in which case everything found is loaded."""
        manifest_path = path / MANIFEST_NAME
        if not manifest_path.exists():
            return None, None
        try:
            manifest = _load_json(manifest_path)
            models, tables = manifest["models"], manifest["tables"]
            if not (
                isinstance(models, list)
                and isinstance(tables, list)
                and all(isinstance(name, str) for name in models + tables)
            ):
                raise ValueError("'models' and 'tables' must be lists of names")
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning(
                f"Could not read {manifest_path} ({e}); loading every model and "
                "table found in the directory."
            )
            return None, None
        return models, set(tables)
