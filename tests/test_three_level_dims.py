"""
The three-level binomial models index their subgroup and subsubgroup effects by
every level above them, so those effects have one dimension per level.
``extract_features`` names a single dimension for each ``{feature}_effects``,
which made the fit fail after sampling whenever the levels differed in size
and mislabelled the axes when they happened to match.
"""

import pandas as pd
import pytest

from hibayes.analysis_state import AnalysisState, ModelAnalysisState
from hibayes.model import ModelConfig, fit, model_coords_and_dims
from hibayes.model.models import (
    three_level_group_binomial,
    three_level_group_binomial_exponential,
)
from hibayes.process import extract_features, extract_observed_feature

MODELS = [three_level_group_binomial, three_level_group_binomial_exponential]


def crossed_state(
    n_groups: int,
    n_subgroups: int,
    n_subsubgroups: int,
    categorical_features=("group", "subgroup", "subsubgroup"),
) -> AnalysisState:
    rows = [
        {
            "group": f"g{g}",
            "subgroup": f"s{s}",
            "subsubgroup": f"t{t}",
            "n_total": 20,
            "n_correct": 8 + g + s + t,
        }
        for g in range(n_groups)
        for s in range(n_subgroups)
        for t in range(n_subsubgroups)
    ]
    state = AnalysisState(data=pd.DataFrame(rows))
    state = extract_features(
        continuous_features=["n_total"],
        categorical_features=list(categorical_features),
    )(state)
    return extract_observed_feature(feature_name="n_correct")(state)


@pytest.mark.parametrize("builder", MODELS)
def test_nested_effects_are_named_by_every_level(builder):
    state = crossed_state(2, 2, 2)
    _, dims = model_coords_and_dims(builder(), state.coords, state.dims)

    assert dims["group_effects"] == ["group"]
    assert dims["subgroup_effects"] == ["group", "subgroup"]
    assert dims["subsubgroup_effects"] == ["group", "subgroup", "subsubgroup"]


def test_fit_with_unequal_level_counts():
    """Used to raise CoordinateValidationError once sampling had finished."""
    state = crossed_state(2, 3, 4)
    model = three_level_group_binomial()
    coords, dims = model_coords_and_dims(model, state.coords, state.dims)
    mas = ModelAnalysisState(
        model=model,
        model_config=ModelConfig.from_dict(
            {"fit": {"samples": 20, "warmup": 20, "chains": 1, "seed": 0}}
        ),
        features=state.features,
        coords=coords,
        dims=dims,
    )
    fit(mas)

    posterior = mas.inference_data.posterior
    assert dict(posterior["subgroup_effects"].sizes) == {
        "chain": 1,
        "draw": 20,
        "group": 2,
        "subgroup": 3,
    }
    assert dict(posterior["subsubgroup_effects"].sizes) == {
        "chain": 1,
        "draw": 20,
        "group": 2,
        "subgroup": 3,
        "subsubgroup": 4,
    }


def test_user_dims_of_the_right_rank_still_win():
    state = crossed_state(2, 3, 4)
    state.coords["family"] = state.coords["group"]
    state.dims["subgroup_effects"] = ["family", "subgroup"]

    _, dims = model_coords_and_dims(
        three_level_group_binomial(), state.coords, state.dims
    )

    assert dims["subgroup_effects"] == ["family", "subgroup"]
    # extract_features' one-dimensional guess cannot fit a 3-d variable
    assert dims["subsubgroup_effects"] == ["group", "subgroup", "subsubgroup"]


def test_no_dims_are_named_without_coords():
    """As in accuracy_comparison, e.g. when features were built by hand."""
    coords, dims = model_coords_and_dims(three_level_group_binomial(), {}, {})
    assert dims == {} and coords == {}


def test_stale_dims_are_dropped_when_a_coord_is_missing():
    """extract_features ran on the lower levels only (the group index coming
    from a custom processor), so there is no ``group`` coord to name."""
    state = crossed_state(2, 3, 4, categorical_features=["subgroup", "subsubgroup"])
    assert state.dims["subgroup_effects"] == ["subgroup"]
    state.coords["family"] = ["a", "b"]
    state.dims["subsubgroup_effects"] = ["family", "subgroup", "subsubgroup"]

    _, dims = model_coords_and_dims(
        three_level_group_binomial(), state.coords, state.dims
    )

    # the one-dimensional entry would label the group axis as ``subgroup``
    assert "subgroup_effects" not in dims
    # a user entry of the right rank is still usable
    assert dims["subsubgroup_effects"] == ["family", "subgroup", "subsubgroup"]
