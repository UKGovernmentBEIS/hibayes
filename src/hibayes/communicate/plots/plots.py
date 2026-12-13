from typing import Tuple

import arviz as az
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

from ...analysis_state import AnalysisState
from ...ui import ModellingDisplay
from .._communicate import CommunicateResult, communicate
from ..style import annotate_figure, make_labeller, use_style, with_text_size
from ..utils import drop_not_present_vars, resolve_models_to_run


def _first_cycle_colour() -> str:
    """First colour of the active colour cycle, as a hex string.

    A cycle entry can be an RGB tuple (matplotlib >= 3.11's default cycle),
    which ArviZ would read as one colour per model.
    """
    return to_hex(plt.rcParams["axes.prop_cycle"].by_key()["color"][0])


def _plot_kwargs(
    plot_func,
    kwargs: dict,
    labels: dict[str, str] | None,
    coord_labels: dict[str, dict] | None,
) -> dict:
    """ArviZ kwargs with the style's font size and display labels filled in.

    Anything the user passed explicitly (``textsize``, ``labeller``) wins.
    """
    kwargs = with_text_size(plot_func, kwargs)
    labeller = make_labeller(labels, coord_labels)
    if labeller is not None and "labeller" not in kwargs:
        kwargs = {**kwargs, "labeller": labeller}
    return kwargs


@communicate
def forest_plot(
    vars: list[str] | None = None,
    vertical_line: float | None = None,
    best_model: bool = True,
    figsize: tuple[float, float] | None = (10, 5),
    transform: bool = False,
    *args,
    vertical_line_kwargs: dict | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    labels: dict[str, str] | None = None,
    coord_labels: dict[str, dict] | None = None,
    style: dict | str | None = None,
    **kwargs,
):
    def communicate(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> Tuple[AnalysisState, CommunicateResult]:
        """
        Communicate the results of a model analysis.
        """
        nonlocal vars
        models_to_run = resolve_models_to_run(state, best_model, display)

        for model_analysis in models_to_run:
            model_vars = vars
            if model_analysis.is_fitted:
                model_vars, dropped = (
                    drop_not_present_vars(model_vars, model_analysis.inference_data)
                    if model_vars
                    else (None, None)
                )
                if dropped and display:
                    display.logger.warning(
                        f"Variables {dropped} were not found in the model {model_analysis.model_name} inference data."
                    )
                if model_vars is None:
                    model_vars = model_analysis.model_config.get_plot_params()

                # gridlines only along the value axis: one row per parameter
                # already separates the rows
                with (
                    use_style(style) as plot_style,
                    plt.rc_context({"axes.grid.axis": "x"}),
                ):
                    ax = az.plot_forest(
                        model_analysis.inference_data,
                        var_names=model_vars,
                        figsize=figsize,
                        transform=model_analysis.link_function if transform else None,
                        *args,
                        **{
                            # a concrete colour: ArviZ's default "C0" would be
                            # resolved at save time, after the style is gone
                            "colors": _first_cycle_colour(),
                            **_plot_kwargs(
                                az.plot_forest, kwargs, labels, coord_labels
                            ),
                        },
                    )

                    if vertical_line is not None:
                        ax[0].axvline(
                            x=vertical_line,
                            **{
                                "color": plot_style.reference_color,
                                "linestyle": "--",
                                "linewidth": 1.5,
                                "zorder": 0,
                                **(vertical_line_kwargs or {}),
                            },
                        )
                    fig = ax[0].get_figure()
                    annotate_figure(fig, title=title, xlabel=xlabel, ylabel=ylabel)
                    # add plot to analysis state
                    state.add_plot(
                        plot=fig,
                        plot_name=f"model_{model_analysis.model_name}_{'-'.join(model_vars) if model_vars else ''}_forest",
                    )
        return state, "pass"

    return communicate


@communicate
def trace_plot(
    vars: list[str] | None = None,
    best_model: bool = True,
    figsize: tuple[float, float] | None = None,
    transform: bool = False,
    *args,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    labels: dict[str, str] | None = None,
    coord_labels: dict[str, dict] | None = None,
    style: dict | str | None = None,
    **kwargs,
):
    def communicate(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> Tuple[AnalysisState, CommunicateResult]:
        """
        Communicate the trace plots for each model's inference data.
        """
        nonlocal vars

        models_to_run = resolve_models_to_run(state, best_model, display)

        for model_analysis in models_to_run:
            model_vars = vars
            model_vars, dropped = (
                drop_not_present_vars(model_vars, model_analysis.inference_data)
                if model_vars
                else (None, None)
            )

            if dropped and display:
                display.logger.warning(
                    f"Variables {dropped} were not found in the model {model_analysis.model_name} inference data."
                )
            if model_vars is None:
                # best to get all the parameter from the model for the trace plot
                model_vars = list(model_analysis.inference_data.posterior.data_vars)
            if model_analysis.is_fitted:
                with use_style(style):
                    axes = az.plot_trace(
                        model_analysis.inference_data,
                        var_names=model_vars,
                        figsize=figsize,
                        transform=model_analysis.link_function if transform else None,
                        *args,
                        **{
                            # stops titles colliding with the row above
                            "backend_kwargs": {"layout": "constrained"},
                            **_plot_kwargs(az.plot_trace, kwargs, labels, coord_labels),
                        },
                    )
                    fig = axes.ravel()[0].get_figure()
                    annotate_figure(fig, title=title, xlabel=xlabel, ylabel=ylabel)

                    state.add_plot(
                        plot=fig,
                        plot_name=f"model_{model_analysis.model_name}_{'-'.join(model_vars) if model_vars else ''}_trace",
                    )
        return state, "pass"

    return communicate


@communicate
def pair_plot(
    vars: list[str] | None = None,
    best_model: bool = True,
    figsize: tuple[float, float] | None = (10, 10),
    *args,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    labels: dict[str, str] | None = None,
    coord_labels: dict[str, dict] | None = None,
    style: dict | str | None = None,
    **kwargs,
):
    def communicate(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> Tuple[AnalysisState, CommunicateResult]:
        """
        Communicate pairwise relationships (e.g., KDE) among variables.
        """
        nonlocal vars
        models_to_run = resolve_models_to_run(state, best_model, display)

        for model_analysis in models_to_run:
            model_vars = vars
            if model_analysis.is_fitted:
                model_vars, dropped = (
                    drop_not_present_vars(model_vars, model_analysis.inference_data)
                    if model_vars
                    else (None, None)
                )

                if dropped and display:
                    display.logger.warning(
                        f"Variables {dropped} were not found in the model {model_analysis.model_name} inference data."
                    )
                if model_vars is None:
                    model_vars = model_analysis.model_config.get_plot_params()
                with use_style(style):
                    az.plot_pair(
                        model_analysis.inference_data,
                        var_names=model_vars,
                        figsize=figsize,
                        *args,
                        **{
                            "kind": "kde",
                            **_plot_kwargs(az.plot_pair, kwargs, labels, coord_labels),
                        },
                    )
                    fig = plt.gcf()
                    annotate_figure(fig, title=title, xlabel=xlabel, ylabel=ylabel)
                    state.add_plot(
                        plot=fig,
                        plot_name=f"model_{model_analysis.model_name}_{'-'.join(model_vars) if model_vars else ''}_pair",
                    )
        return state, "pass"

    return communicate


@communicate
def model_comparison_plot(
    *args,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    style: dict | str | None = None,
    **kwargs,
):
    def communicate(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> Tuple[AnalysisState, CommunicateResult]:
        """
        Compare models using specified method (e.g., LOO, WAIC) and plot results.
        """

        # Gather inference data for all fitted models
        data_dict = {
            ma.model_name: ma.inference_data for ma in state.models if ma.is_fitted
        }
        if not data_dict:
            display.logger.warning(
                "No fitted models available for comparison. Please fit models first."
            )
            return state, "Error"

        if len(data_dict) == 1:
            display.logger.warning(
                "Only one model available for comparison. No comparison will be made."
            )
            return state, "Error"

        comparisons = az.compare(
            data_dict,
            *args,
            **kwargs,
        )
        # ic is for az.compare only
        plot_kwargs = {k: v for k, v in kwargs.items() if k != "ic"}

        with use_style(style):
            ax = az.plot_compare(
                comparisons, *args, **with_text_size(az.plot_compare, plot_kwargs)
            )
            fig = ax.get_figure()
            annotate_figure(fig, title=title, xlabel=xlabel, ylabel=ylabel)
            state.add_plot(
                plot=fig,
                plot_name="model_comparison",
            )
        return state, "pass"

    return communicate
