from __future__ import annotations

from typing import List, Optional, Tuple

import pandas as pd
from rich import box
from rich.table import Table
from rich.text import Text

from ...analysis_state import AnalysisState
from ...ui import Display
from .._communicate import CommunicateResult, communicate
from ..utils import resolve_models_to_run


@communicate
def summary_table(
    vars: Optional[List[str]] | None = None,
    *,
    best_model: bool = True,
    round_to: int = 2,
):
    """Create an ArviZ summary table for the selected model(s).

    Uses a cached summary computed by model checkers when available,
    avoiding redundant expensive az.summary() calls.
    """

    def communicate(
        state: AnalysisState,
        display: Display | None = None,
    ) -> Tuple[AnalysisState, CommunicateResult]:
        # Assemble the list of model analyses that will be processed.
        models_to_run = resolve_models_to_run(state, best_model, display)

        for model_analysis in models_to_run:
            if not model_analysis.is_fitted:
                # Skip unfitted models silently – you may prefer to raise instead.
                continue

            # Resolve the default per model so one model's variables never
            # filter another model's table.
            model_vars = vars
            if model_vars is None:
                model_vars = model_analysis.model_config.get_plot_params()
                if model_vars is None:
                    # Get all variables from the inference data (like trace_plot does)
                    model_vars = list(model_analysis.inference_data.posterior.data_vars)

            summary_df = model_analysis.get_summary(
                var_names=model_vars,
                round_to=round_to,
            )

            state.add_table(
                table=summary_df,
                table_name=f"model_{model_analysis.model_name}_summary",
            )

            if display is not None and getattr(display, "is_live", False):
                rich_tbl = _df_to_rich_table(summary_df, round_to=round_to)

                # Replace the entire body area with the table
                display.update_body_content(rich_tbl)

        return state, "pass"

    return communicate


def _df_to_rich_table(df: pd.DataFrame, *, round_to: int = 2) -> Table:
    """render the rich table."""
    table = Table(title="Posterior Summary", box=box.SIMPLE_HEAVY, expand=True)
    table.add_column("Variable", style="bold cyan")
    for col in df.columns:
        table.add_column(str(col), style="green", justify="right")

    for idx, row in df.iterrows():
        rendered = [
            f"{val:.{round_to}f}" if isinstance(val, (float, int)) else str(val)
            for val in row
        ]
        table.add_row(Text(str(idx), style="bold cyan"), *rendered)

    return table
