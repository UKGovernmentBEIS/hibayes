import inspect
from typing import Callable, List, Tuple

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex

from ...analysis_state import AnalysisState
from ...ui import ModellingDisplay
from .._communicate import CommunicateResult, communicate
from ..style import annotate_figure, make_labeller, use_style, with_text_size
from ..utils import drop_not_present_vars, resolve_models_to_run

# Deterministic sites the built-in models already report as probabilities.
_PROBABILITY_SCALE_VARS = frozenset(
    {"accuracy", "accuracy_difference", "mean_accuracy_difference"}
)

# Positive dispersion parameters on built-in models (e.g. group_beta_binomial).
_DISPERSION_SCALE_VARS = frozenset({"concentration"})


def _on_linear_predictor_scale(name: str) -> bool:
    """Whether the inverse link can sensibly be applied to variable ``name``.

    ``transform=True`` maps a linear-predictor value (e.g. log-odds) to the
    response scale (e.g. a probability). That is meaningless, and silently
    wrong, for variables that are not linear-predictor values. Going by the
    names the built-in models use, these are left untransformed:

    - standard deviations: any name with a ``sigma`` part (``sigma_group``,
      ``item_sigma``);
    - standardised (non-centred) latents: names starting ``z_`` or ending
      ``_z`` (``z_group``, ``item_z``);
    - ordinal cutpoints: any name part starting ``cutpoint`` (``cutpoints``,
      ``first_cutpoint``, ``cutpoint_diffs``);
    - dispersion parameters: ``concentration`` (from ``group_beta_binomial``);
    - quantities already on the probability scale: ``accuracy``,
      ``accuracy_difference``, ``mean_accuracy_difference``.
    """
    if name in _PROBABILITY_SCALE_VARS or name in _DISPERSION_SCALE_VARS:
        return False
    parts = name.split("_")
    if "sigma" in parts or parts[0] == "z" or parts[-1] == "z":
        return False
    return not any(part.startswith("cutpoint") for part in parts)


def _apply_link(
    inference_data: az.InferenceData,
    link: Callable,
    var_names: List[str] | None,
) -> Tuple[az.InferenceData, List[str]]:
    """Inference data for plotting with the inverse link applied to the posterior.

    Only variables on the linear-predictor scale are transformed (see
    ``_on_linear_predictor_scale``); the others are kept as they are and
    their names returned. The stored inference data is not modified.
    """
    posterior = inference_data.posterior
    names = [str(v) for v in (var_names or posterior.data_vars)]
    names = [v for v in names if v in posterior.data_vars]
    skipped = [v for v in names if not _on_linear_predictor_scale(v)]
    transformed = {
        v: posterior[v].copy(data=np.asarray(link(posterior[v].values)))
        for v in names
        if v not in skipped
    }
    groups = {"posterior": posterior.assign(transformed)}
    if "sample_stats" in inference_data.groups():
        groups["sample_stats"] = inference_data.sample_stats
    return az.InferenceData(**groups), skipped


def _plot_data(model_analysis, transform: bool, var_names, display, plot_name: str):
    """The inference data to plot: as stored, or with the link applied."""
    if not transform:
        return model_analysis.inference_data
    data, skipped = _apply_link(
        model_analysis.inference_data, model_analysis.link_function, var_names
    )
    if skipped and display:
        display.logger.warning(
            f"{plot_name}: transform=True was not applied to {skipped} in model "
            f"{model_analysis.model_name}: these are not on the linear-predictor "
            "scale (standard deviations, standardised latents, cutpoints, "
            "dispersion parameters or probabilities), so they are plotted untransformed."
        )
    return data


def _none_present(model_vars, dropped, model_analysis, display, plot_name: str) -> bool:
    """True (after warning) if variables were asked for and the model has none."""
    if model_vars is None or model_vars or not dropped:
        return False
    if display:
        display.logger.warning(
            f"{plot_name}: skipping model {model_analysis.model_name}, which has "
            "none of the requested variables."
        )
    return True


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
                if _none_present(
                    model_vars, dropped, model_analysis, display, "forest_plot"
                ):
                    continue
                if model_vars is None:
                    model_vars = model_analysis.model_config.get_plot_params()

                # gridlines only along the value axis: one row per parameter
                # already separates the rows
                with (
                    use_style(style) as plot_style,
                    plt.rc_context({"axes.grid.axis": "x"}),
                ):
                    ax = az.plot_forest(
                        _plot_data(
                            model_analysis,
                            transform,
                            model_vars,
                            display,
                            "forest_plot",
                        ),
                        var_names=model_vars,
                        figsize=figsize,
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
            # an unfitted model has no posterior to read variables from
            if not model_analysis.is_fitted:
                continue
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
            if _none_present(
                model_vars, dropped, model_analysis, display, "trace_plot"
            ):
                continue
            if model_vars is None:
                # best to get all the parameter from the model for the trace plot
                model_vars = list(model_analysis.inference_data.posterior.data_vars)
            if model_analysis.is_fitted:
                with use_style(style):
                    axes = az.plot_trace(
                        _plot_data(
                            model_analysis,
                            transform,
                            model_vars,
                            display,
                            "trace_plot",
                        ),
                        var_names=model_vars,
                        figsize=figsize,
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
                if _none_present(
                    model_vars, dropped, model_analysis, display, "pair_plot"
                ):
                    continue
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


def _own_keywords(func: Callable) -> set:
    """Names of the keyword arguments ``func`` accepts (beyond its first)."""
    return set(list(inspect.signature(func).parameters)[1:])


_COMPARE_KEYWORDS = _own_keywords(az.compare)
_PLOT_COMPARE_KEYWORDS = _own_keywords(az.plot_compare)


@communicate
def model_comparison_plot(
    *args,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    style: dict | str | None = None,
    **kwargs,
):
    """
    Compare the fitted models with ``az.compare`` and plot the result.

    Keyword arguments are routed by name: those ``az.compare`` accepts
    (``ic``, ``method``, ``scale``, ``var_name``, ...) go to it, those
    ``az.plot_compare`` accepts (``figsize``, ``insample_dev``, ``textsize``,
    ...) go to the plot. Positional arguments go to ``az.compare``.
    """
    compare_names, plot_names = _COMPARE_KEYWORDS, _PLOT_COMPARE_KEYWORDS
    unknown = sorted(set(kwargs) - compare_names - plot_names)
    if unknown:
        raise TypeError(
            f"model_comparison_plot got unexpected keyword argument(s) {unknown}. "
            f"az.compare accepts {sorted(compare_names)}; "
            f"az.plot_compare accepts {sorted(plot_names)}."
        )
    compare_kwargs = {k: v for k, v in kwargs.items() if k in compare_names}
    plot_kwargs = {k: v for k, v in kwargs.items() if k not in compare_names}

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
            if display:
                display.logger.warning(
                    "No fitted models available for comparison. Please fit models first."
                )
            return state, "error"

        if len(data_dict) == 1:
            if display:
                display.logger.warning(
                    "Only one model available for comparison. No comparison will be made."
                )
            return state, "error"

        comparisons = az.compare(
            data_dict,
            *args,
            **compare_kwargs,
        )

        with use_style(style):
            ax = az.plot_compare(
                comparisons, **with_text_size(az.plot_compare, plot_kwargs)
            )
            fig = ax.get_figure()
            annotate_figure(fig, title=title, xlabel=xlabel, ylabel=ylabel)
            state.add_plot(
                plot=fig,
                plot_name="model_comparison",
            )
        return state, "pass"

    return communicate
