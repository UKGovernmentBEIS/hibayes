"""Regression tests for issues #110 and #112."""

from __future__ import annotations

import time
from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.figure import Figure

from hibayes.analysis_state import (
    AnalysisState,
    ModelAnalysisState,
    _reads_file_unchanged,
)
from hibayes.model import ModelConfig


def _model(features):
    pass


def _fig(i: int = 1) -> Figure:
    fig, ax = plt.subplots()
    ax.plot(range(5), [i * x for x in range(5)])
    return fig


def _model_state(idata: az.InferenceData | None = None) -> ModelAnalysisState:
    if idata is None:
        idata = az.from_dict(posterior={"mu": np.arange(12.0).reshape(2, 6)})
    return ModelAnalysisState(
        model=_model, model_config=ModelConfig(tag="m"), inference_data=idata
    )


def _mtimes(root: Path) -> dict[Path, int]:
    return {
        p: p.stat().st_mtime_ns for p in root.rglob("*") if p.suffix in (".png", ".csv")
    }


@pytest.fixture
def savefig_calls(monkeypatch):
    calls: list[str] = []
    original = Figure.savefig

    def counting(self, fname, *args, **kwargs):
        calls.append(Path(fname).name)
        return original(self, fname, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", counting)
    return calls


# -------------------------------------------------------------------------- #110
def _analysis_state() -> tuple[AnalysisState, ModelAnalysisState]:
    model_state = _model_state()
    for i in range(3):
        model_state.add_diagnostic(f"diag_plot_{i}", _fig(i))
    model_state.add_diagnostic("summary", pd.DataFrame({"a": [1.0, 2.0]}))
    state = AnalysisState(data=pd.DataFrame({"x": [1, 2, 3]}))
    state.add_model(model_state)
    for i in range(2):
        state.add_plot(_fig(i), f"comm_plot_{i}")
    state.add_table(pd.DataFrame({"a": [1]}), "comm_table")
    return state, model_state


def test_incremental_save_leaves_existing_outputs_untouched(tmp_path, savefig_calls):
    """An unchanged incremental save renders and writes nothing again."""
    state, _ = _analysis_state()
    state.save(tmp_path)
    assert len(savefig_calls) == 5
    before = _mtimes(tmp_path)
    assert len(before) == 7
    savefig_calls.clear()
    time.sleep(0.02)

    state.save(tmp_path, incremental=True)

    assert savefig_calls == []
    assert _mtimes(tmp_path) == before


def test_incremental_save_writes_only_new_outputs(tmp_path, savefig_calls):
    state, model_state = _analysis_state()
    state.save(tmp_path)
    before = _mtimes(tmp_path)
    savefig_calls.clear()
    time.sleep(0.02)

    model_state.add_diagnostic("diag_plot_new", _fig(9))
    state.add_plot(_fig(9), "comm_plot_new")
    state.add_table(pd.DataFrame({"b": [2]}), "comm_table_new")
    state.save(tmp_path, incremental=True)

    assert sorted(savefig_calls) == ["comm_plot_new.png", "diag_plot_new.png"]
    after = _mtimes(tmp_path)
    assert {p: after[p] for p in before} == before
    assert len(after) == len(before) + 3


def test_incremental_save_rewrites_replaced_and_modified_outputs(
    tmp_path, savefig_calls
):
    """A new figure under an old name, and a table edited in place, are written."""
    state, model_state = _analysis_state()
    state.save(tmp_path)
    savefig_calls.clear()

    model_state.add_diagnostic("diag_plot_0", _fig(7))  # same name, new figure
    model_state.diagnostics["summary"].loc[0, "a"] = 99.0  # edited in place
    state.communicate["comm_table"].loc[0, "a"] = 42  # edited in place
    state.save(tmp_path, incremental=True)

    assert savefig_calls == ["diag_plot_0.png"]
    diag = tmp_path / "models" / model_state.model_name / "diagnostics"
    assert pd.read_csv(diag / "inference_data_summary.csv", index_col=0).a[0] == 99.0
    comm = pd.read_csv(tmp_path / "communicate" / "comm_table.csv", index_col=0)
    assert comm.a[0] == 42


def test_incremental_save_restores_deleted_output(tmp_path):
    state, _ = _analysis_state()
    state.save(tmp_path)
    png = tmp_path / "communicate" / "comm_plot_0.png"
    csv = tmp_path / "communicate" / "comm_table.csv"
    png.unlink()
    csv.unlink()

    state.save(tmp_path, incremental=True)

    assert png.exists() and csv.exists()


def test_full_save_and_other_directory_still_write_everything(tmp_path, savefig_calls):
    """Skipping is per directory and only for incremental saves (see #94)."""
    state, _ = _analysis_state()
    state.save(tmp_path / "a")
    savefig_calls.clear()

    state.save(tmp_path / "a")  # full save
    assert len(savefig_calls) == 5
    savefig_calls.clear()

    state.save(tmp_path / "b", incremental=True)  # never saved there
    assert len(savefig_calls) == 5
    assert len(_mtimes(tmp_path / "b")) == 7


def test_csv_output_is_unchanged_by_the_content_check(tmp_path):
    """The csv written is what DataFrame.to_csv(path) writes."""
    state, _ = _analysis_state()
    table = pd.DataFrame({"name": ["é", "b,c"], "v": [1.5, np.nan]})
    state.add_table(table, "t")
    state.save(tmp_path)
    table.to_csv(tmp_path / "expected.csv")
    written = (tmp_path / "communicate" / "t.csv").read_bytes()
    assert written == (tmp_path / "expected.csv").read_bytes()


# -------------------------------------------------------------------------- #112
def _disk(path: Path, var: str = "mu", group: str = "posterior") -> np.ndarray:
    with xr.open_dataset(path / "inference_data.nc", group=group) as ds:
        return ds[var].load().values


def _lazy_state(tmp_path: Path) -> tuple[ModelAnalysisState, Path, np.ndarray]:
    path = tmp_path / "m"
    idata = az.from_dict(
        posterior={"mu": np.arange(12.0).reshape(2, 6), "b": np.ones((2, 6, 3))},
        sample_stats={"diverging": np.zeros((2, 6), dtype=bool)},
        coords={"g": ["a", "bb", "c"]},
        dims={"b": ["g"]},
    )
    _model_state(idata).save(path)
    state = ModelAnalysisState.load(path)
    assert not state.inference_data.posterior["mu"].variable._in_memory
    return state, path, _disk(path)


@pytest.mark.parametrize(
    "index",
    [
        {"draw": slice(None, None, -1)},  # reorder
        {"draw": slice(None, None, 2)},  # thin
        {"draw": [4, 0, 2]},  # pick
    ],
    ids=["reverse", "thin", "pick"],
)
@pytest.mark.parametrize("incremental", [False, True])
def test_saving_over_lazy_backing_file_keeps_live_data(tmp_path, index, incremental):
    """#112: a lazy transformation must not be applied twice after a save."""
    state, path, original = _lazy_state(tmp_path)
    expected = original[:, index["draw"]]
    state.inference_data.posterior = state.inference_data.posterior.isel(index)

    state.save(path, incremental=incremental)
    np.testing.assert_array_equal(_disk(path), expected)
    np.testing.assert_array_equal(state.inference_data.posterior["mu"].values, expected)

    state.save(path)
    np.testing.assert_array_equal(_disk(path), expected)
    np.testing.assert_array_equal(
        ModelAnalysisState.load(path).inference_data.posterior["mu"].values, expected
    )


def test_untransformed_lazy_data_stays_lazy_across_saves(tmp_path):
    """Saving must not pull the whole inference data into memory."""
    state, path, original = _lazy_state(tmp_path)
    state.inference_data.posterior = state.inference_data.posterior.isel(
        draw=slice(None, None, -1)
    )

    state.save(path)
    state.save(path)

    stats = state.inference_data.sample_stats
    assert not stats["diverging"].variable._in_memory
    np.testing.assert_array_equal(stats["diverging"].values, np.zeros((2, 6), bool))
    np.testing.assert_array_equal(
        state.inference_data.posterior["mu"].values, original[:, ::-1]
    )


def test_transformed_lazy_data_is_not_loaded_when_saving_elsewhere(tmp_path):
    """Only the file being replaced matters; another directory is no hazard."""
    state, _, original = _lazy_state(tmp_path)
    state.inference_data.posterior = state.inference_data.posterior.isel(
        draw=slice(None, None, -1)
    )

    other = tmp_path / "other"
    state.save(other)
    state.save(other)

    assert not state.inference_data.posterior["mu"].variable._in_memory
    np.testing.assert_array_equal(_disk(other), original[:, ::-1])


def test_reads_file_unchanged_recognises_only_plain_lazy_reads(tmp_path):
    """Guards the xarray internals `_reads_file_unchanged` relies on."""
    state, _, _ = _lazy_state(tmp_path)
    post = state.inference_data.posterior
    stats = state.inference_data.sample_stats

    assert _reads_file_unchanged(post.variables["mu"])
    assert _reads_file_unchanged(stats.variables["diverging"])  # decoded bool
    assert _reads_file_unchanged(post.isel(draw=slice(None)).variables["mu"])

    assert not _reads_file_unchanged(post.isel(draw=slice(None, None, -1))["mu"])
    assert not _reads_file_unchanged(post.isel(draw=[0, 2]).variables["mu"])
    assert not _reads_file_unchanged(post.transpose("draw", ...).variables["mu"])
    assert not _reads_file_unchanged(xr.Variable(("x",), np.arange(3.0)))
    assert not _reads_file_unchanged(object())


def test_lazy_diagnostics_dataset_survives_saves(tmp_path):
    """The diagnostics datasets use the same replace-the-file save. See #112."""
    path = tmp_path / "m"
    state = _model_state()
    state.add_diagnostic("ds", xr.Dataset({"v": ("i", np.arange(6.0))}))
    state.save(path)
    state = ModelAnalysisState.load(path)
    state.diagnostics["ds"] = state.diagnostics["ds"].isel(i=slice(None, None, -1))

    for _ in range(3):
        state.save(path, incremental=True)
        np.testing.assert_array_equal(
            state.diagnostics["ds"]["v"].values, np.arange(6.0)[::-1]
        )
    with xr.open_dataset(path / "diagnostics" / "inference_data_ds.nc") as ds:
        np.testing.assert_array_equal(ds["v"].values, np.arange(6.0)[::-1])


MU = np.arange(12.0).reshape(2, 6)
SIGMA = MU + 100


def _two_variable_state() -> ModelAnalysisState:
    return _model_state(
        az.from_dict(posterior={"mu": MU.copy(), "sigma": SIGMA.copy()})
    )


def test_reload_after_resave_reads_the_new_file(tmp_path):
    """A state saved over the file it was loaded from reads back what was saved.

    xarray keeps the file behind lazily loaded data open, and recent versions
    share that handle with every later open of the same path. Left open across
    the replace, it serves the old contents to the next load in this process.
    """
    path = tmp_path / "m"
    _two_variable_state().save(path)
    state = ModelAnalysisState.load(path)
    # mu stays lazy, so the handle on the file stays open
    state.inference_data.posterior = state.inference_data.posterior.drop_vars("sigma")

    state.save(path, incremental=True)

    reloaded = ModelAnalysisState.load(path)
    assert "sigma" not in reloaded.inference_data.posterior
    np.testing.assert_array_equal(reloaded.inference_data.posterior["mu"].values, MU)
    # the state that was saved still reads its own data
    np.testing.assert_array_equal(state.inference_data.posterior["mu"].values, MU)


def test_lazy_variable_under_another_name_is_not_left_lazy(tmp_path):
    """Swapped lazy variables must not read each other's values after a save."""
    path = tmp_path / "m"
    _two_variable_state().save(path)
    state = ModelAnalysisState.load(path)
    post = state.inference_data.posterior

    assert _reads_file_unchanged(post.variables["mu"], "mu")
    assert not _reads_file_unchanged(post.variables["mu"], "sigma")

    state.inference_data.posterior = post.assign(
        mu=post["sigma"].variable, sigma=post["mu"].variable
    )
    for _ in range(2):
        state.save(path, incremental=True)
        np.testing.assert_array_equal(
            state.inference_data.posterior["mu"].values, SIGMA
        )
        np.testing.assert_array_equal(
            state.inference_data.posterior["sigma"].values, MU
        )
    np.testing.assert_array_equal(_disk(path, "mu"), SIGMA)
    np.testing.assert_array_equal(_disk(path, "sigma"), MU)
