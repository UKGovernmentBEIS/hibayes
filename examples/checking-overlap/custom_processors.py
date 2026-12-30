"""A processor that shows which settings each pair of models shares."""

import pandas as pd

from hibayes.analysis_state import AnalysisState
from hibayes.process import DataProcessor, process
from hibayes.ui import ModellingDisplay


@process
def model_overlap(across: list[str]) -> DataProcessor:
    """
    Count the settings of ``across`` that each pair of models shares.

    Adds two tables. ``model_overlap`` has a row and a column per model: the
    number of settings both ran, and on the diagonal the number each ran.
    ``model_overlap_counts`` has a row per setting and the number of scored
    runs each model has there. Run it before any ``groupby``, while there is
    still one row per run.

    Args:
        across: Columns that together define a setting, e.g. ``[task]`` or
            ``[task, scaffold]``.
    """

    def processor(
        state: AnalysisState, display: ModellingDisplay | None = None
    ) -> AnalysisState:
        scored = state.processed_data.dropna(subset=["score"])
        counts = pd.crosstab([scored[c] for c in across], scored["model"])
        ran = (counts > 0).astype(int)
        name = "_".join(["model_overlap", *across])
        state.add_table((ran.T @ ran).rename_axis(columns=None).reset_index(), name)
        state.add_table(
            counts.rename_axis(columns=None).reset_index(), f"{name}_counts"
        )
        return state

    return processor
