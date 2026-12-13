"""Tests for the shared plot style options of the built-in plot communicators."""

from __future__ import annotations

import arviz as az
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.colors import to_hex

from hibayes.analysis_state import AnalysisState, ModelAnalysisState
from hibayes.communicate import CommunicateConfig, communicate
from hibayes.communicate.plots.plots import forest_plot, pair_plot, trace_plot
from hibayes.communicate.style import (
    DEFAULT_STYLE,
    THEMES,
    PlotStyle,
    active_style,
    use_style,
)
from hibayes.model import ModelConfig


def _dummy_model(features):
    pass


def _state() -> AnalysisState:
    rng = np.random.default_rng(0)
    posterior = xr.Dataset(
        {
            "theta": (["chain", "draw"], rng.normal(size=(2, 50))),
            "group_effects": (
                ["chain", "draw", "group"],
                rng.normal(size=(2, 50, 2)),
            ),
        },
        coords={"group": ["a", "b"]},
    )
    state = AnalysisState(data=pd.DataFrame({"score": [0.1, 0.2]}))
    state.add_model(
        ModelAnalysisState(
            model=_dummy_model,
            model_config=ModelConfig(),
            inference_data=az.InferenceData(posterior=posterior),
            is_fitted=True,
        )
    )
    return state


def _only_plot(state: AnalysisState) -> plt.Figure:
    (fig,) = state.communicate.values()
    return fig


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class TestPlotStyle:
    def test_from_config_accepts_theme_name(self):
        assert PlotStyle.from_config("hibayes-dark").theme == "hibayes-dark"

    def test_unknown_key_suggests_fix(self):
        with pytest.raises(ValueError, match="did you mean 'font_size'"):
            PlotStyle.from_config({"fontsize": 12})

    def test_unknown_theme_lists_themes(self):
        with pytest.raises(ValueError, match="hibayes-dark"):
            PlotStyle(theme="nope")

    def test_unsupported_format_rejected(self):
        with pytest.raises(ValueError, match="Unsupported plot formats"):
            PlotStyle(formats=["docx"])

    def test_unknown_rc_param_rejected(self):
        with pytest.raises(ValueError, match="not.a.param"):
            PlotStyle(rc={"not.a.param": 1})

    def test_merge_keeps_unset_fields_and_combines_rc(self):
        base = PlotStyle(theme="hibayes", dpi=300, rc={"lines.linewidth": 3})
        merged = base.merge(PlotStyle(dpi=150, rc={"grid.alpha": 0.5}))
        assert (merged.theme, merged.dpi) == ("hibayes", 150)
        assert merged.rc == {"lines.linewidth": 3, "grid.alpha": 0.5}

    def test_use_style_restores_rcparams(self):
        before = dict(plt.rcParams)
        with use_style({"theme": "hibayes-dark", "font_size": 20}):
            assert plt.rcParams["font.size"] == 20
            assert to_hex(plt.rcParams["figure.facecolor"]) == "#191919"
        assert dict(plt.rcParams) == before
        assert active_style() == DEFAULT_STYLE

    def test_nested_theme_none_drops_outer_theme(self):
        before = plt.rcParams["axes.grid"]
        with use_style("hibayes"):
            assert plt.rcParams["axes.grid"] is True
            with use_style("none"):
                assert plt.rcParams["axes.grid"] == before


class TestPlotCommunicators:
    def test_default_theme_colours_the_marks(self):
        state, _ = forest_plot(vars=["theta"], combined=True)(_state())
        line = _only_plot(state).axes[0].lines[0]
        palette = THEMES["hibayes"]["rc"]["axes.prop_cycle"].by_key()["color"]
        assert to_hex(line.get_color()) == palette[0]

    def test_theme_none_keeps_matplotlib_defaults(self):
        state, _ = forest_plot(vars=["theta"], combined=True, style="none")(_state())
        line = _only_plot(state).axes[0].lines[0]
        assert to_hex(line.get_color()) == "#1f77b4"

    def test_palette_override(self):
        state, _ = forest_plot(
            vars=["theta"], combined=True, style={"palette": ["#ff0000"]}
        )(_state())
        assert to_hex(_only_plot(state).axes[0].lines[0].get_color()) == "#ff0000"

    def test_title_and_axis_labels(self):
        state, _ = forest_plot(
            vars=["theta"], title="My title", xlabel="log-odds", ylabel="parameter"
        )(_state())
        ax = _only_plot(state).axes[0]
        assert (ax.get_title(loc="left"), ax.get_xlabel(), ax.get_ylabel()) == (
            "My title",
            "log-odds",
            "parameter",
        )

    def test_labels_rename_variables_and_coords(self):
        state, _ = forest_plot(
            vars=["group_effects"],
            combined=True,
            labels={"group_effects": "Task"},
            coord_labels={"group": {"a": "Coding", "b": "Reasoning"}},
        )(_state())
        tick_text = " ".join(
            t.get_text() for t in _only_plot(state).axes[0].get_yticklabels()
        )
        assert "Task" in tick_text and "Coding" in tick_text
        assert "group_effects" not in tick_text

    def test_vertical_line_kwargs(self):
        state, _ = forest_plot(
            vars=["theta"],
            combined=True,
            vertical_line=0,
            vertical_line_kwargs={"color": "#00ff00"},
        )(_state())
        colours = {to_hex(line.get_color()) for line in _only_plot(state).axes[0].lines}
        assert "#00ff00" in colours

    def test_font_size_reaches_arviz(self):
        state, _ = forest_plot(vars=["theta"], style={"font_size": 7})(_state())
        ax = _only_plot(state).axes[0]
        assert ax.get_yticklabels()[0].get_fontsize() == 7

    @pytest.mark.parametrize("plot", [trace_plot, pair_plot])
    def test_other_plots_accept_style_options(self, plot):
        state, outcome = plot(
            title="Title", labels={"theta": "Theta"}, style="hibayes-dark"
        )(_state())
        assert outcome == "pass"
        fig = _only_plot(state)
        assert fig.get_suptitle() == "Title"
        assert to_hex(fig.get_facecolor()) == "#191919"


class TestSaving:
    def test_formats_and_dpi_from_style(self, tmp_path):
        state, _ = forest_plot(
            vars=["theta"], style={"formats": ["png", "pdf"], "dpi": 50}
        )(_state())
        state.save(tmp_path)
        saved = sorted(p.suffix for p in (tmp_path / "communicate").iterdir())
        assert saved == [".pdf", ".png"]
        png = next((tmp_path / "communicate").glob("*.png"))
        assert plt.imread(png).shape[1] < 1000  # 10in wide at 50 dpi, not 300

    def test_default_is_png_only(self, tmp_path):
        state, _ = forest_plot(vars=["theta"])(_state())
        state.save(tmp_path)
        assert [p.suffix for p in (tmp_path / "communicate").iterdir()] == [".png"]

    def test_add_plot_explicit_formats(self, tmp_path):
        state = _state()
        fig, _ = plt.subplots()
        state.add_plot(fig, "mine", formats=["svg"])
        state.save(tmp_path)
        assert (tmp_path / "communicate" / "mine.svg").exists()


class TestSectionStyle:
    def test_config_parses_section_style(self):
        config = CommunicateConfig.from_dict(
            {
                "style": {"theme": "hibayes-dark", "formats": ["pdf"]},
                "communicators": [],
            }
        )
        assert config.style.theme == "hibayes-dark"
        assert config.style.formats == ["pdf"]

    def test_config_rejects_bad_style(self):
        with pytest.raises(ValueError, match="Unknown plot theme"):
            CommunicateConfig.from_dict({"style": "nope"})

    def test_custom_communicator_inherits_section_style(self, tmp_path):
        @communicate
        def _custom_plot():
            def run(state, display=None):
                fig, ax = plt.subplots()
                ax.plot([0, 1])
                state.add_plot(fig, "custom")
                return state, "pass"

            return run

        with use_style({"theme": "hibayes-dark", "formats": ["svg"]}):
            state, _ = _custom_plot()(_state())
        assert to_hex(state.communicate["custom"].get_facecolor()) == "#191919"
        state.save(tmp_path)
        assert (tmp_path / "communicate" / "custom.svg").exists()

    def test_communicator_style_overrides_section_style(self):
        with use_style({"theme": "hibayes-dark", "font_size": 9}):
            state, _ = forest_plot(vars=["theta"], style="hibayes")(_state())
        fig = _only_plot(state)
        assert to_hex(fig.get_facecolor()) == "#ffffff"
        assert fig.axes[0].get_yticklabels()[0].get_fontsize() == 9
