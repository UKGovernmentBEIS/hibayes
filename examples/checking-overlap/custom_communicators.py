"""Every pairwise gap between models, side by side for each fit."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hibayes.analysis_state import AnalysisState
from hibayes.communicate import CommunicateResult, Communicator, communicate
from hibayes.ui import ModellingDisplay

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED = "#6b6a63"
GRID = "#e4e3dd"
COLOURS = ("#2a78d6", "#eb6834")  # one per fit, in config order
STYLE = {
    "font.size": 11,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": GRID,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
}


@communicate
def model_gaps(interval: float = 0.9, truth: float | None = None) -> Communicator:
    """
    Table and plot of the gap in log-odds between every pair of models.

    Args:
        interval: Mass of the equal-tailed credible interval.
        truth: If given, a reference line at the simulated gap.
    """

    def communicate(
        state: AnalysisState, display: ModellingDisplay | None = None
    ) -> tuple[AnalysisState, CommunicateResult]:
        tail = (1 - interval) / 2
        rows = []
        for fit in state.models:
            if not fit.is_fitted:
                continue
            label = fit.model_name.removeprefix("linear_group_binomial_").replace(
                "_", " "
            )
            effects = fit.inference_data.posterior["model_effects"]
            for a, b in combinations(effects["model"].values, 2):
                gap = (effects.sel(model=b) - effects.sel(model=a)).values.ravel()
                low, median, high = np.quantile(gap, [tail, 0.5, 1 - tail])
                rows.append(
                    {
                        "fit": label,
                        "comparison": f"{b} minus {a}",
                        "median": median,
                        "low": low,
                        "high": high,
                        "p_above_zero": (gap > 0).mean(),
                    }
                )
        if not rows:
            return state, "NA"
        table = pd.DataFrame(rows)
        state.add_table(table, "model_gaps")

        fits = list(table["fit"].unique())
        pairs = list(table["comparison"].unique())
        with plt.rc_context(STYLE):
            fig, ax = plt.subplots(figsize=(7.5, 1.2 + 0.55 * len(pairs)))
            for i, name in enumerate(fits):
                part = table[table["fit"] == name]
                y = np.arange(len(pairs)) + 0.26 * (i - (len(fits) - 1) / 2)
                colour = COLOURS[i % len(COLOURS)]
                ax.hlines(y, part["low"], part["high"], color=colour, lw=2)
                ax.plot(part["median"], y, "o", color=colour, ms=8, label=name)
            if truth is not None:
                ax.axvline(truth, color=MUTED, lw=1, zorder=0)
                ax.annotate(
                    "true gap",
                    (truth, 1),
                    xycoords=("data", "axes fraction"),
                    xytext=(4, -2),
                    textcoords="offset points",
                    va="top",
                    fontsize=9,
                    color=MUTED,
                )
            ax.set_yticks(range(len(pairs)), pairs)
            ax.set_ylim(len(pairs) - 0.5, -0.8)
            ax.set_xlabel(f"Gap in log-odds, with {interval:.0%} credible interval")
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.legend(
                ncols=len(fits), loc="lower left", bbox_to_anchor=(0, 1), frameon=False
            )
            fig.tight_layout()
        state.add_plot(fig, "model_gaps")
        return state, "pass"

    return communicate
