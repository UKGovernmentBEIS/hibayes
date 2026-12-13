"""Shared styling for communicator plots.

A ``PlotStyle`` describes how figures should look (theme, palette, fonts,
extra matplotlib rcParams) and how they are saved (dpi, file formats). It can
be set once for the whole ``communicate`` section and overridden per
communicator::

    communicate:
      style: {theme: hibayes, font_size: 12, formats: [png, pdf]}
      communicators:
        - forest_plot: {style: {palette: ["#6a4ce2"]}}

Custom communicators get the section style for free, because they run inside
it. To accept a per-communicator ``style`` too, wrap the plotting code in
``with use_style(style):``.
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, replace
from difflib import get_close_matches
from typing import Any, Callable, Dict, Iterator, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

# Categorical palettes, in a fixed order that keeps neighbouring colours
# distinguishable under the common colour-vision deficiencies.
_PALETTE_LIGHT = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
_PALETTE_DARK = [
    "#338ced",
    "#e76624",
    "#00a888",
    "#d28e05",
    "#e24d8b",
    "#0aac23",
    "#9887ef",
    "#eb6263",
]


def _theme_rc(
    *, surface: str, ink: str, muted: str, axis: str, grid: str, palette: list[str]
) -> Dict[str, Any]:
    return {
        "figure.facecolor": surface,
        "axes.facecolor": surface,
        "savefig.facecolor": surface,
        "text.color": ink,
        "axes.titlecolor": ink,
        "axes.labelcolor": muted,
        "axes.edgecolor": axis,
        "xtick.color": axis,
        "ytick.color": axis,
        "xtick.labelcolor": muted,
        "ytick.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": grid,
        "grid.linewidth": 0.8,
        "axes.titlelocation": "left",
        "axes.titleweight": "semibold",
        "axes.titlepad": 10.0,
        "legend.frameon": False,
        "font.family": ["sans-serif"],
        "axes.prop_cycle": cycler(color=palette),
    }


# theme name -> rcParams plus the colour used for reference lines
THEMES: Dict[str, Dict[str, Any]] = {
    "hibayes": {
        "rc": _theme_rc(
            surface="#ffffff",
            ink="#191919",
            muted="#666666",
            axis="#c2c2c2",
            grid="#e7e7e7",
            palette=_PALETTE_LIGHT,
        ),
        "reference_color": "#666666",
    },
    "hibayes-dark": {
        "rc": _theme_rc(
            surface="#191919",
            ink="#efefef",
            muted="#9c9c9c",
            axis="#474747",
            grid="#303030",
            palette=_PALETTE_DARK,
        ),
        "reference_color": "#9c9c9c",
    },
    # matplotlib/ArviZ as they come: the look before themes existed
    "none": {"rc": {}, "reference_color": "red"},
}


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        return [value]
    return list(value)


@dataclass(frozen=True)
class PlotStyle:
    """How communicator figures look and how they are saved.

    Every field is optional; ``None`` means "inherit" when one style is
    layered on another with ``merge``.

    Args:
        theme: One of ``THEMES`` (``hibayes``, ``hibayes-dark``, ``none``).
        mpl_style: matplotlib/ArviZ style sheet name(s), e.g.
            ``arviz-whitegrid`` or ``ggplot``, applied on top of the theme.
        palette: Colours for the series colour cycle.
        font_size: Base font size in points for ticks, labels and titles.
        font_family: Font family name(s).
        rc: Extra matplotlib rcParams, applied last.
        dpi: Resolution of saved raster figures.
        formats: File formats each figure is saved in, e.g. ``[png, pdf]``.
    """

    theme: str | None = None
    mpl_style: str | Sequence[str] | None = None
    palette: Sequence[str] | None = None
    font_size: float | None = None
    font_family: str | Sequence[str] | None = None
    rc: Mapping[str, Any] | None = None
    dpi: int | None = None
    formats: Sequence[str] | None = None

    def __post_init__(self) -> None:
        if self.theme is not None and self.theme not in THEMES:
            raise ValueError(
                f"Unknown plot theme '{self.theme}'. Available themes: {sorted(THEMES)}"
            )
        if self.formats is not None:
            formats = [str(f).lower().lstrip(".") for f in _as_list(self.formats)]
            supported = mpl.figure.Figure().canvas.get_supported_filetypes()
            unknown = [f for f in formats if f not in supported]
            if unknown or not formats:
                raise ValueError(
                    f"Unsupported plot formats {unknown}. Supported: {sorted(supported)}"
                )
            object.__setattr__(self, "formats", formats)
        if self.dpi is not None and self.dpi <= 0:
            raise ValueError(f"dpi must be positive, got {self.dpi}.")
        if self.font_size is not None and self.font_size <= 0:
            raise ValueError(f"font_size must be positive, got {self.font_size}.")
        if self.rc is not None:
            unknown = [key for key in self.rc if key not in mpl.rcParams]
            if unknown:
                raise ValueError(f"Unknown matplotlib rcParams in style.rc: {unknown}")

    @classmethod
    def from_config(cls, config: "PlotStyle | Mapping[str, Any] | str | None"):
        """Build a style from a YAML value: a mapping, a theme name, or nothing."""
        if config is None:
            return cls()
        if isinstance(config, cls):
            return config
        if isinstance(config, str):
            return cls(theme=config)
        if not isinstance(config, Mapping):
            raise TypeError(
                f"style must be a mapping or a theme name, got {type(config).__name__}."
            )
        allowed = {f.name for f in fields(cls)}
        unknown = set(config) - allowed
        if unknown:
            described = []
            for key in sorted(unknown):
                match = get_close_matches(key, allowed, n=1, cutoff=0.6)
                described.append(
                    f"'{key}' (did you mean '{match[0]}'?)" if match else f"'{key}'"
                )
            raise ValueError(
                f"Unknown keys in style: {', '.join(described)}. "
                f"Allowed keys are: {sorted(allowed)}"
            )
        return cls(**config)

    def merge(self, override: "PlotStyle") -> "PlotStyle":
        """Layer ``override`` on top of this style. ``rc`` dicts are combined."""
        updates = {
            f.name: getattr(override, f.name)
            for f in fields(self)
            if getattr(override, f.name) is not None
        }
        if self.rc and override.rc:
            updates["rc"] = {**self.rc, **override.rc}
        return replace(self, **updates)

    @property
    def reference_color(self) -> str:
        """Colour for reference lines such as the forest plot's vertical line."""
        return THEMES[self.theme or "none"]["reference_color"]

    def rc_params(self) -> Dict[str, Any]:
        """The matplotlib rcParams this style sets, excluding ``mpl_style``."""
        rc: Dict[str, Any] = {}
        if self.palette:
            rc["axes.prop_cycle"] = cycler(color=_as_list(self.palette))
        if self.font_size is not None:
            size = float(self.font_size)
            rc.update(
                {
                    "font.size": size,
                    "axes.labelsize": size,
                    "xtick.labelsize": size,
                    "ytick.labelsize": size,
                    "legend.fontsize": size,
                    "axes.titlesize": size * 1.15,
                    "figure.titlesize": size * 1.3,
                }
            )
        if self.font_family:
            rc["font.family"] = _as_list(self.font_family)
        if self.rc:
            rc.update(self.rc)
        return rc

    def apply(self) -> None:
        """Write this style into the global rcParams (theme, sheets, then the rest)."""
        plt.rcParams.update(THEMES[self.theme or "none"]["rc"])
        if self.mpl_style:
            plt.style.use(_as_list(self.mpl_style))
        plt.rcParams.update(self.rc_params())


DEFAULT_STYLE = PlotStyle(theme="hibayes", dpi=300, formats=["png"])

_ACTIVE_STYLE: ContextVar[PlotStyle] = ContextVar(
    "hibayes_plot_style", default=DEFAULT_STYLE
)
# rcParams as they were before the outermost use_style, so a nested style
# (e.g. theme: none) starts clean instead of inheriting the outer theme's rc.
_BASE_RC: ContextVar[Dict[str, Any] | None] = ContextVar(
    "hibayes_plot_base_rc", default=None
)


def active_style() -> PlotStyle:
    """The style currently in effect (the hibayes default outside ``use_style``)."""
    return _ACTIVE_STYLE.get()


@contextmanager
def use_style(
    style: "PlotStyle | Mapping[str, Any] | str | None" = None,
) -> Iterator[PlotStyle]:
    """Plot with ``style`` layered on the style already in effect.

    rcParams are restored on exit. Figures added to the analysis state inside
    the block are saved with this style's ``dpi`` and ``formats``.
    """
    merged = active_style().merge(PlotStyle.from_config(style))
    base = _BASE_RC.get()
    with plt.rc_context():
        if base is None:
            base = dict(plt.rcParams)
        else:
            plt.rcParams.update(base)
        base_token = _BASE_RC.set(base)
        style_token = _ACTIVE_STYLE.set(merged)
        try:
            merged.apply()
            yield merged
        finally:
            _ACTIVE_STYLE.reset(style_token)
            _BASE_RC.reset(base_token)


def with_text_size(func: Callable, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Add ArviZ's ``textsize`` to ``kwargs`` when the style sets a font size.

    ArviZ sizes text from the figure size and ignores rcParams, so the font
    size has to be passed explicitly. A ``textsize`` already in ``kwargs`` wins.
    """
    font_size = active_style().font_size
    if (
        font_size is not None
        and "textsize" not in kwargs
        and "textsize" in inspect.signature(func).parameters
    ):
        return {**kwargs, "textsize": font_size}
    return kwargs


def make_labeller(
    labels: Mapping[str, str] | None = None,
    coord_labels: Mapping[str, Mapping[Any, str]] | None = None,
):
    """ArviZ labeller renaming variables and coordinate values for display.

    Args:
        labels: ``{variable_name: display name}``.
        coord_labels: ``{dimension: {coordinate value: display name}}``.
    """
    if not labels and not coord_labels:
        return None
    from arviz.labels import MapLabeller

    return MapLabeller(
        var_name_map=dict(labels or {}),
        coord_map={dim: dict(m) for dim, m in (coord_labels or {}).items()},
    )


def annotate_figure(
    fig: plt.Figure,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> None:
    """Set title and axis labels: on the axes if there is one, else figure-wide."""
    axes = [ax for ax in fig.axes if ax.get_visible()]
    single = axes[0] if len(axes) == 1 else None
    if title is not None:
        single.set_title(title) if single else fig.suptitle(title)
    if xlabel is not None:
        single.set_xlabel(xlabel) if single else fig.supxlabel(xlabel)
    if ylabel is not None:
        single.set_ylabel(ylabel) if single else fig.supylabel(ylabel)
