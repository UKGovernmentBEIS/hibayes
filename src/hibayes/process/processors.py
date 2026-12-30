from __future__ import annotations

import logging
from itertools import combinations
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
import pandas as pd
from jax import numpy as jnp
import json
import warnings

from ._process import DataProcessor, process
from .design import audit_pair
from .utils import check_feature_values, get_category_order, infer_jax_dtype

if TYPE_CHECKING:
    from ..analysis import AnalysisState
    from ..ui import ModellingDisplay

Features = Dict[str, float | int | jnp.ndarray | np.ndarray]
Coords = Dict[
    str, List[Any]
]  # arviz information on how to map indexes to names. Here we store both the coords and the dims values
Dims = Dict[str, List[str]]

_EXTRACTION_RECORD = "_feature_extraction_record"


def _test_mask(data: pd.DataFrame, test: str, processor: str) -> pd.Series:
    """Boolean mask of the test rows, from the column named by ``test``."""
    if test not in data.columns:
        raise ValueError(
            f"{processor}: test column '{test}' not found in the processed data. "
            f"Available columns: {data.columns.tolist()}"
        )
    return data[test].astype(bool)


def _record_extraction(
    state: AnalysisState, features: Features, split: Optional[str], processor: str
) -> None:
    """
    Check the per-row features about to be stored line up with those the
    built-in extractors stored earlier in this run, then remember them.

    Features are arrays with one entry per row of the processed data. If rows
    are dropped or aggregated after a feature was extracted (e.g. ``groupby``
    after ``extract_observed_feature``), or if only some extractors apply the
    train/test split, the arrays no longer describe the same rows.

    Raises:
        ValueError: If features extracted earlier came from a different number
            of rows or a different train/test split.
    """
    current = (len(state.processed_data), split)
    keys = [k for k, v in features.items() if hasattr(v, "shape")]
    record: dict = getattr(state, _EXTRACTION_RECORD, None) or {}

    stale = {k: v for k, v in record.items() if k not in keys and v != current}
    if stale and keys:
        described = ", ".join(
            f"'{k}' ({rows} rows, test split: {split_col})"
            for k, (rows, split_col) in sorted(stale.items())
        )
        raise ValueError(
            f"{processor}: the processed data has {current[0]} rows (test split: "
            f"{current[1]}), but these features were extracted earlier from "
            f"different rows: {described}. Extract features after every processor "
            "that drops or aggregates rows (drop_rows_with_missing_features, "
            "groupby, ...), and give every extractor the same `test` column."
        )

    record.update({k: current for k in keys})
    setattr(state, _EXTRACTION_RECORD, record)


@process
def extract_observed_feature(
    feature_name: str = "score",
    test: Optional[str] = None,
) -> DataProcessor:
    """
    Extract a single feature from the data, e.g. the score column.

    Args:
        feature_name: The name of the feature to extract.
        test: Whether to also extract the feature for test data.
    """

    def process(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> AnalysisState:
        if (
            feature_name not in state.processed_data.columns
        ):  # in the processor interface I check to make sure the processed data is not None how to ignore all the type checkers?
            raise ValueError(
                f"Processed data must contain '{feature_name}' column. Either write a custom processor, or use map_columns processor to map the columns to this name."
            )

        dtype = infer_jax_dtype(state.processed_data[feature_name])
        check_feature_values(
            state.processed_data[feature_name],
            feature_name,
            dtype,
            allow_missing=False,
        )

        if test:
            # cast so 0/1 columns split the same way as in extract_features
            test_mask = _test_mask(
                state.processed_data, test, "extract_observed_feature"
            )
            features: Features = {
                "obs": jnp.array(
                    state.processed_data.loc[~test_mask, feature_name].values,
                    dtype=dtype,
                )
            }
            test_features: Features = {
                "obs": jnp.array(
                    state.processed_data.loc[test_mask, feature_name].values,
                    dtype=dtype,
                )
            }
            _record_extraction(state, features, test, "extract_observed_feature")
            if state.test_features:
                state.test_features.update(test_features)
            else:
                state.test_features = test_features

        else:
            features: Features = {
                "obs": jnp.array(state.processed_data[feature_name].values, dtype=dtype)
            }
            _record_extraction(state, features, None, "extract_observed_feature")

        if state.features:
            state.features.update(features)
        else:
            state.features = features

        if display:
            display.logger.info(
                f"Extracted '{feature_name}' -> 'obs' with dtype: {dtype}"
            )

        return state

    return process


@process
def extract_features(
    categorical_features: list[str] | None = None,
    continuous_features: list[str] | None = None,
    *,
    interactions: bool | list = False,
    effect_coding_for_main_effects: bool = False,
    standardise: bool = False,
    test: Optional[str] = None,
    reference_categories: dict[str, Any] | None = None,
    category_order: dict[str, list[Any]] | None = None,
):
    """
    Extract inputs for GLMs:
      - Categorical: factorised indices, counts, coords, dims (+ optional constrained coords)
      - Continuous: raw arrays (optionally standardised)
      - Interactions:
          * categorical × categorical: dims [c1, c2]
          * continuous × categorical: feature '{x}_{g}_effects'


    Args:
        categorical_features: List of categorical column names to extract.
        continuous_features: List of continuous column names to extract.
        interactions: Either a bool or a list of 2-element pairs. If True, extract all
            pairwise interactions (categorical × categorical dims for every pair of
            categorical features, plus continuous × categorical slopes). If a list of
            pairs (e.g. ``[["model", "task"]]``), build interaction dims only for the
            named categorical pairs; each pair must reference features listed in
            ``categorical_features``. This mirrors the list-of-pairs format used by
            model configs' ``interactions``.
        effect_coding_for_main_effects: Whether to create constrained coords for effect coding.
        standardise: Whether to standardise continuous features.
        test: Column name indicating test data for train/test split
        reference_categories: Dict mapping categorical feature names to the category value
            that should be treated as the reference (placed first in the ordering, so it
            becomes the zero/baseline in dummy coding). If a feature is not in this dict,
            the default alphabetical ordering is used.
        category_order: Dict mapping categorical feature names to the full list of category
            values in the desired order. The first category in the list becomes the reference.
            Takes precedence over reference_categories if both are specified for a feature.
    """
    categorical_features = categorical_features or []
    continuous_features = continuous_features or []
    reference_categories = reference_categories or {}
    category_order = category_order or {}

    # Normalise interactions: bool (all pairwise) or explicit list of categorical pairs.
    interaction_pairs: list[tuple[str, str]] | None = None
    if isinstance(interactions, (list, tuple)):
        interaction_pairs = []
        for pair in interactions:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(
                    "interactions must be a bool or a list of 2-element pairs of "
                    f"categorical feature names, got: {pair!r}"
                )
            unknown = [c for c in pair if c not in categorical_features]
            if unknown:
                raise ValueError(
                    f"Interaction pair {list(pair)} references feature(s) {unknown} "
                    f"which are not listed in categorical_features "
                    f"{categorical_features}."
                )
            interaction_pairs.append((pair[0], pair[1]))

    def process(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> AnalysisState:
        all_needed = categorical_features + continuous_features
        missing = [c for c in all_needed if c not in state.processed_data.columns]
        if missing:
            raise ValueError(
                f"Processed data missing required columns: {missing}. "
                f"Available: {state.processed_data.columns.tolist()}"
            )
        overlap = set(categorical_features).intersection(continuous_features)
        if overlap:
            raise ValueError(
                f"Columns cannot be both categorical and continuous: {sorted(overlap)}"
            )

        features: Features = {}
        test_features: Features = {} if test else None
        coords: Coords = {}
        dims: Dims = {}

        # Determine train/test split if test column provided
        train_mask = None
        test_mask = None
        if test and test in state.processed_data.columns:
            test_mask = state.processed_data[test].astype(bool)
            train_mask = ~test_mask
            if display:
                n_train = train_mask.sum()
                n_test = test_mask.sum()
                display.logger.info(
                    f"Processing with train/test split - Train: {n_train}, Test: {n_test}"
                )

        # continuous
        for feat in continuous_features:
            series = state.processed_data[feat]
            if standardise:
                # Standardise using train data statistics only
                if train_mask is not None:
                    train_series = series[train_mask]
                    mean = float(train_series.mean())
                    std = float(train_series.std())
                else:
                    mean = float(series.mean())
                    std = float(series.std())
                state.processed_data[feat] = (series - mean) / (std + 1e-8)
                if display:
                    display.logger.info(
                        f"Standardised continuous '{feat}' (mean: {mean}, std: {std})"
                    )
            # Infer after standardising: z-scores of an integer column are floats.
            dtype = infer_jax_dtype(state.processed_data[feat])
            check_feature_values(state.processed_data[feat], feat, dtype)

            if test_mask is not None:
                features[feat] = jnp.asarray(
                    state.processed_data.loc[train_mask, feat].values, dtype=dtype
                )
                test_features[feat] = jnp.asarray(
                    state.processed_data.loc[test_mask, feat].values, dtype=dtype
                )
            else:
                features[feat] = jnp.asarray(
                    state.processed_data[feat].values, dtype=dtype
                )

            if display:
                display.logger.info(
                    f"Extracted continuous '{feat}' with dtype: {dtype}"
                )

        # categorical
        for cat in categorical_features:
            series = state.processed_data[cat]

            # Determine category ordering
            index = get_category_order(
                series,
                feature_name=cat,
                reference_category=reference_categories.get(cat),
                custom_order=category_order.get(cat),
            )

            # Create mapping from category to index
            cat_to_idx = {cat_val: i for i, cat_val in enumerate(index)}
            code = series.map(cat_to_idx).values

            if test_mask is not None:
                train_code = code[train_mask]
                test_code = code[test_mask]
                features[f"{cat}_index"] = jnp.asarray(train_code, dtype=jnp.int32)
                test_features[f"{cat}_index"] = jnp.asarray(test_code, dtype=jnp.int32)
                features[f"num_{cat}"] = len(index)
                test_features[f"num_{cat}"] = len(index)
            else:
                features[f"{cat}_index"] = jnp.asarray(code, dtype=jnp.int32)
                features[f"num_{cat}"] = len(index)

            coords[cat] = index.tolist()
            dims[f"{cat}_effects"] = [cat]
            if effect_coding_for_main_effects and len(index) > 1:
                dims[f"{cat}_effects_constrained"] = [f"{cat}_constrained"]
                coords[f"{cat}_constrained"] = index[:-1].tolist()
            if display:
                display.logger.info(f"Extracted categorical '{cat}' -> '{cat}_index'")
                display.logger.info(
                    f"  - Category order: {index.tolist()} (reference: {index[0]})"
                )
                if effect_coding_for_main_effects and len(index) > 1:
                    display.logger.info(
                        f"  - Full effects: {len(index)}; Constrained: {len(index) - 1}"
                    )

        # interactions
        if interactions:
            # categorical × categorical dims
            if interaction_pairs is not None:
                cat_pairs = interaction_pairs
            elif len(categorical_features) >= 2:
                cat_pairs = list(combinations(categorical_features, 2))
            else:
                cat_pairs = []

            for c1, c2 in cat_pairs:
                inter_name = f"{c1}_{c2}"
                n1 = int(features[f"num_{c1}"])
                n2 = int(features[f"num_{c2}"])
                dims[f"{inter_name}_effects"] = [c1, c2]
                if display:
                    display.logger.info(
                        f"Added interaction dims for '{inter_name}' (full: {n1}×{n2})"
                    )
                    if effect_coding_for_main_effects and n1 > 1 and n2 > 1:
                        display.logger.info(
                            f"  - Constrained (if used in model): {(n1 - 1)}×{(n2 - 1)}"
                        )

            # continuous × categorical: add feature + dims for per-category slopes.
            # Only for the bool (all pairwise) form; explicit pairs are categorical only.
            for x in continuous_features if interaction_pairs is None else []:
                x_dtype = infer_jax_dtype(state.processed_data[x])
                if test_mask is not None:
                    x_train_values = jnp.asarray(
                        state.processed_data.loc[train_mask, x].values, dtype=x_dtype
                    )
                    x_test_values = jnp.asarray(
                        state.processed_data.loc[test_mask, x].values, dtype=x_dtype
                    )
                else:
                    x_values = jnp.asarray(
                        state.processed_data[x].values, dtype=x_dtype
                    )

                for g in categorical_features:
                    # per-observation regressor reused with category-index in the model
                    if test_mask is not None:
                        features[f"{g}_{x}"] = x_train_values
                        features[f"{x}_{g}"] = x_train_values  # allow either order
                        test_features[f"{g}_{x}"] = x_test_values
                        test_features[f"{x}_{g}"] = x_test_values  # allow either order
                    else:
                        features[f"{g}_{x}"] = x_values
                        features[f"{x}_{g}"] = x_values  # allow either order
                    # effects: one slope per category level (optionally constrained)
                    dims[f"{g}_{x}_effects"] = [g]
                    dims[f"{x}_{g}_effects"] = [g]  # allow either order
                    if display:
                        display.logger.info(
                            f"Added cont×cat interaction {g}_{x}; "
                            f"effects dims '{g}_{x}_effects'=[{g}]"
                        )

        _record_extraction(
            state,
            features,
            test if test_mask is not None else None,
            "extract_features",
        )

        if state.features:
            state.features.update(features)
        else:
            state.features = features

        # Update test_features if test split was used
        if test_features:
            if state.test_features:
                state.test_features.update(test_features)
            else:
                state.test_features = test_features

        if coords:
            if state.coords:
                state.coords.update(coords)
            else:
                state.coords = coords

        if dims:
            if state.dims:
                state.dims.update(dims)
            else:
                state.dims = dims

        return state

    return process


@process
def extract_features_deprecated(
    feature_names: List[str] = ["score"],
    standardise: bool = False,
):
    """
    Simply extract features from the dataset. Each feature should be a column in the dataset. No indexing or factorization is done here.
    """

    def process(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> AnalysisState:
        if not all(col in state.processed_data.columns for col in feature_names):
            raise ValueError(
                f"Processed data must contain {feature_names} columns but only contains {state.processed_data.columns.tolist()}. Either write a custom processor, or use map_columns processor to map the columns to these names."
            )

        features: Features = {}
        for feature_name in feature_names:
            if standardise:
                mean = state.processed_data[feature_name].mean()
                std = state.processed_data[feature_name].std()
                state.processed_data[feature_name] = (
                    state.processed_data[feature_name] - mean
                ) / (std + 1e-8)
                if display:
                    display.logger.info(
                        f"Standardised '{feature_name}' (mean: {mean}, std: {std})"
                    )
            # Infer after standardising: z-scores of an integer column are floats.
            dtype = infer_jax_dtype(state.processed_data[feature_name])
            features[feature_name] = jnp.array(
                state.processed_data[feature_name].values, dtype=dtype
            )
            if display:
                display.logger.info(f"Extracted '{feature_name}' with dtype: {dtype}")

        if state.features:
            state.features.update(features)
        else:
            state.features = features

        return state

    return process


@process
def extract_predictors_deprecated(
    predictor_names: List[str] = ["model", "task"],
    interactions: bool = False,
    effect_coding_for_main_effects: bool = False,
) -> DataProcessor:
    """
    Extract predictors from the data used in the GLM. For each predictor codes and
    indexes are extracted, along with coordinates for both constrained and full effects.

    Args:
        predictor_names: The names of the features to extract from the data.
        interactions: Whether to extract all possible pairwise interactions - currently just supports two-way interactions.
        effect_coding_for_main_effects: Whether to create coords for effect coding
    """

    def process(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> AnalysisState:
        if not all(col in state.processed_data.columns for col in predictor_names):
            raise ValueError(
                f"Processed data must contain {predictor_names} columns but only contains {state.processed_data.columns.tolist()}."
            )

        features: Features = {}
        coords: Coords = {}
        dims: Dims = {}

        for predictor_name in predictor_names:
            series = state.processed_data[predictor_name]
            feature_code, feature_index = pd.factorize(series, sort=True)

            # Basic features
            features[predictor_name + "_index"] = jnp.asarray(
                feature_code,
                dtype=jnp.int32,
            )
            features["num_" + predictor_name] = len(feature_index)

            # Coordinates for the predictor levels
            coords[predictor_name] = feature_index.tolist()

            if effect_coding_for_main_effects and len(feature_index) > 1:
                # Dimensions for full effects (all n parameters)
                dims[predictor_name + "_effects"] = [predictor_name]

                # Dimensions for constrained effects (n-1 parameters)
                dims[predictor_name + "_effects_constrained"] = [
                    f"{predictor_name}_constrained"
                ]
                coords[f"{predictor_name}_constrained"] = feature_index[
                    :-1
                ].tolist()  # All but last
            else:
                # Standard dummy coding - use all levels
                dims[predictor_name + "_effects"] = [predictor_name]

            if display:
                display.logger.info(
                    f"Extracted '{predictor_name}' -> '{predictor_name}_index'"
                )
                if effect_coding_for_main_effects and len(feature_index) > 1:
                    display.logger.info(
                        f"  - Full effects: {len(feature_index)} params"
                    )
                    display.logger.info(
                        f"  - Constrained effects: {len(feature_index) - 1} params"
                    )

        # Handle interactions - generate all pairwise combinations
        if (
            interactions and len(predictor_names) >= 2
        ):  # currently just two-way interactions
            all_interactions = list(combinations(predictor_names, 2))

            for pred1, pred2 in all_interactions:
                interaction_name = f"{pred1}_{pred2}"
                n1 = features[f"num_{pred1}"]
                n2 = features[f"num_{pred2}"]

                # Full interaction effects n1*n2 parameters
                dims[f"{interaction_name}_effects"] = [pred1, pred2]

                if display:
                    display.logger.info(
                        f"Added interaction dims for '{interaction_name}'"
                    )
                    if effect_coding_for_main_effects and n1 > 1 and n2 > 1:
                        display.logger.info(f"  - Full: ({n1}, {n2}) params")
                        display.logger.info(
                            f"  - Constrained: ({n1 - 1}, {n2 - 1}) params"
                        )

        # Update state
        if state.features:
            state.features.update(features)
        else:
            state.features = features

        if state.coords:
            state.coords.update(coords)
        else:
            state.coords = coords

        if state.dims:
            state.dims.update(dims)
        else:
            state.dims = dims

        return state

    return process


@process
def drop_rows_with_missing_features(
    feature_names: List[str] = ["model", "task"],
) -> DataProcessor:
    """
    Drop rows with missing features from the data.

    Args:
        feature_names: The names of the features to check for missing values.
    """

    def process(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> AnalysisState:
        if display:
            display.logger.info(f"Dropping rows with missing features: {feature_names}")

        state.processed_data.dropna(subset=feature_names, inplace=True)

        return state

    return process


@process
def map_columns(
    column_mapping: Optional[Dict[str, str]] = None,
) -> DataProcessor:
    """
    Map columns in the data to new names.

    Args:
        column_mapping: A dictionary mapping old column names to new column names.
    """

    def process(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> AnalysisState:
        if column_mapping is None:
            return state
        if display:
            display.logger.info(f"Mapping columns: {column_mapping}")

        renamed = [column_mapping.get(c, c) for c in state.processed_data.columns]
        clashes = sorted({c for c in renamed if renamed.count(c) > 1}, key=str)
        if clashes:
            raise ValueError(
                f"map_columns: mapping {column_mapping} would give more than one "
                f"column called {clashes}. Drop or rename the existing column first."
            )

        state.processed_data.rename(columns=column_mapping, inplace=True)

        return state

    return process


@process
def combine_columns(
    new_column: str,
    columns: List[str],
    separator: str = "::",
) -> DataProcessor:
    """
    Join several columns into one string column.

    Useful for building an id that is unique across groups, e.g. an item id
    across benchmarks: sample ids usually restart at 1 in every dataset, so
    ``task`` alone would merge unrelated items from different benchmarks.
    ``combine_columns: {new_column: item, columns: [dataset, task]}`` gives
    ids like ``"boolq::17"``.

    The separator must distinguish combinations of values after conversion to strings.

    Args:
        new_column: Name of the column to create (overwritten if it exists).
        columns: Columns to join, in order.
        separator: String placed between the values.
    """

    def process(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> AnalysisState:
        data = state.processed_data
        missing = [c for c in columns if c not in data.columns]
        if missing:
            raise ValueError(
                f"combine_columns: columns {missing} not found in the processed data. "
                f"Available columns: {list(data.columns)}"
            )
        if data[columns].isna().any().any():
            raise ValueError(
                f"combine_columns: columns {columns} contain missing values, which "
                "would be joined as the string 'nan'. Drop or fill them first "
                "(e.g. with drop_rows_with_missing_features)."
            )
        parts = data[columns].astype(str)
        combined = parts.agg(separator.join, axis=1)
        first_seen = ~parts.duplicated().to_numpy()
        unique_parts = parts[first_seen]
        unique_ids = combined[first_seen]
        clashing = unique_ids.duplicated(keep=False).to_numpy()
        if clashing.any():
            clash_id = unique_ids[clashing].iloc[0]
            first, second = (
                tuple(row)
                for row in unique_parts[(unique_ids == clash_id).to_numpy()]
                .head(2)
                .itertuples(index=False, name=None)
            )
            raise ValueError(
                "combine_columns: distinct combinations of strings produce the same ID. "
                f"For example {first} and {second} both give {clash_id!r}. "
                f"Choose a separator other than {separator!r} that distinguishes {columns}."
            )
        data[new_column] = combined
        state.processed_data = data
        if display:
            display.logger.info(
                f"Built '{new_column}' from {columns}: "
                f"{data[new_column].nunique()} unique values"
            )
        return state

    return process


@process
def set_dims(dims: Dict[str, List[str]]) -> DataProcessor:
    """
    Name the dimensions of model variables so plots and tables label them.

    ``extract_features`` sets dims for the ``{feature}_effects`` parameters it
    creates. Other variables, such as a custom model's
    ``numpyro.deterministic`` sites, get unnamed dims (``accuracy_dim_0``)
    unless they are set here: ``set_dims: {dims: {accuracy: [model]}}`` makes
    forest plots and summary tables show model names. Every dim must already
    be a coord, so run this after ``extract_features``.

    Args:
        dims: Mapping from variable name to the list of its dim names.
    """

    def process(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> AnalysisState:
        missing = {d for dim_list in dims.values() for d in dim_list} - set(
            state.coords or {}
        )
        if missing:
            raise ValueError(
                f"set_dims refers to unknown coords {sorted(missing)}. Known coords: "
                f"{sorted(state.coords or {})}. Run it after extract_features."
            )
        state.dims = {**(state.dims or {}), **{k: list(v) for k, v in dims.items()}}
        if display:
            display.logger.info(f"Set dims: {dims}")
        return state

    return process


@process
def groupby(
    groupby_columns: Optional[List[str]] = None,
    *args,
    **kwargs,
) -> DataProcessor:
    """
    Group the data by specified columns and aggregate scores for binomial models.
    Add n_correct and n_total, omitting groups with no scored attempts.

    Args:
        groupby_columns: A list of columns to group by.
        *args: Additional positional arguments to pass to the `groupby` method.
        **kwargs: Additional keyword arguments to pass to the `groupby` method.
    """

    def process(
        state: AnalysisState,
        display: ModellingDisplay | None = None,
    ) -> AnalysisState:
        if groupby_columns is None:
            return state

        if not all(
            col in state.processed_data.columns for col in groupby_columns + ["score"]
        ):
            raise ValueError(
                f"Processed data must both contain {groupby_columns} and score columns. Either write a custom processor, or use map_columns processor to map the columns to these names."
            )

        if display:
            display.logger.info(f"Grouping data by: {groupby_columns}")

        # pandas drops rows whose group key is missing unless told otherwise
        if "dropna" not in kwargs:
            missing = state.processed_data[groupby_columns].isna().sum()
            missing = missing[missing > 0]
            if len(missing):
                raise ValueError(
                    f"groupby: columns {missing.index.tolist()} have missing values "
                    f"({missing.to_dict()}); those rows would be left out of the "
                    "counts. Drop them first (e.g. with "
                    "drop_rows_with_missing_features), replace them with an "
                    "explicit category, or pass `dropna` to choose pandas' "
                    "behaviour."
                )

        grouped = (
            state.processed_data.groupby(groupby_columns, *args, **kwargs)
            .agg(
                n_correct=("score", "sum"),
                n_total=("score", "count"),
            )
            .reset_index()
        )

        empty = grouped["n_total"] == 0
        if empty.any():
            logging.getLogger(__name__).warning(
                f"groupby: omitting {empty.sum()} groups with no scored attempts."
            )
            grouped = grouped.loc[~empty].reset_index(drop=True)

        n_correct = grouped["n_correct"]
        if n_correct.dtype.kind == "f" and (n_correct.dropna() % 1 != 0).any():
            raise ValueError(
                "groupby: summing 'score' gives non-integer counts, so the scores "
                "are not all whole numbers (e.g. 0/1). n_correct/n_total are "
                "counts for binomial models; convert the scores to 0/1 first or "
                "model the raw scores without groupby."
            )

        state.processed_data = grouped

        return state

    return process


_SCOUT_COMBINE_METHODS = ("any", "all", "mean", "max", "count")


def _combine_scout_results(
    scout_df: pd.DataFrame,
    key: str,
    columns: list[str],
    combine: str,
    scanner_name: str,
) -> pd.DataFrame:
    """Reduce Scout results to one row per value of ``key``.

    ``value`` is combined with the ``combine`` method, ignoring missing values.
    Any other column is kept where all of a key's results agree, and is missing
    where they differ. Results with a missing key belong to no sample and are
    dropped.
    """
    rows = scout_df.dropna(subset=[key]).reset_index(drop=True)
    keys = rows[key]

    if combine == "count":
        value = rows["value"].groupby(keys, sort=False).count()
    else:
        needs_boolean = combine in ("any", "all")

        def to_number(value: Any, value_type: Any) -> float:
            # Scout stores a scan whose results have different types (e.g. some
            # are missing) as text, so "false" has to be read by its type.
            if isinstance(value, str):
                if value_type == "boolean":
                    value = value.lower() == "true"
                elif value_type == "number":
                    value = float(value)
            elif pd.api.types.is_scalar(value) and pd.isna(value):
                return np.nan
            allowed = (bool, np.bool_)
            if not needs_boolean:
                allowed += (int, float, np.integer, np.floating)
            if not isinstance(value, allowed):
                expected = "true/false" if needs_boolean else "numeric or true/false"
                raise ValueError(
                    f"merge_scout_results: combine='{combine}' needs {expected} "
                    f"values, but scanner '{scanner_name}' returned {value!r}."
                )
            return float(value)

        value_types = rows.get("value_type", pd.Series(None, index=rows.index))
        numbers = pd.Series(
            [to_number(v, t) for v, t in zip(rows["value"], value_types)],
            index=rows.index,
            dtype=float,
        ).groupby(keys, sort=False)
        if needs_boolean:
            value = numbers.max() if combine == "any" else numbers.min()
            value = value.map({1.0: True, 0.0: False})
        else:
            value = numbers.mean() if combine == "mean" else numbers.max()

    combined = {"value": value}
    for column in columns:
        if column in rows.columns and column not in ("value", key):
            groups = rows[column].groupby(keys, sort=False)
            combined[column] = groups.first().where(groups.nunique(dropna=False) == 1)

    return pd.DataFrame(combined).rename_axis(key).reset_index()


@process
def merge_scout_results(
    scout_scan_path: str,
    scanner_name: str,
    join_on_left: str = "transcript_id",
    join_on_right: str = "transcript_id",
    columns_to_keep: list[str] | None = None,
    prefix: str | None = None,
    combine: str | None = None,
) -> DataProcessor:
    """
    Merge Scout scan results into the processed data.

    Requires: inspect-scout (install with: pip install inspect-scout)

    Each sample may match at most one Scout result. If the scan has several
    results for a sample (e.g. a scanner that runs on every message), the
    processor raises an error, because merging would repeat the sample.

    Parameters:
    - scout_scan_path: Path to Scout scan directory
    - scanner_name: Name of the scanner
    - join_on_left: Column in processed data to join on (default: "transcript_id")
    - join_on_right: Column in Scout results to join on (default: "transcript_id")
                     If not found as a column, will auto-extract from transcript_metadata
    - columns_to_keep: Scout columns to merge (default: ['value', 'explanation', 'scan_model_usage'])
    - prefix: Prefix for ALL merged columns from Scout (default: scanner_name)
    - combine: How to combine several Scout results for the same sample into one
               (default: None, which does not combine them). Sets 'value' to:
               - 'any' / 'all': whether any / every result is true
               - 'mean' / 'max': the mean / largest value (true counts as 1)
               - 'count': the number of results
               Results without a value are ignored. Other columns, such as
               'explanation', are kept only where a sample's results all agree.

    Example:
    - merge_scout_results:
        scout_scan_path: "scans/scan_id=abc123"
        scanner_name: "is_looping"
        join_on_left: "id"
        join_on_right: "transcript_id"
        prefix: "from_scout_loop"
    """
    try:
        from inspect_scout import scan_results_df
    except ImportError:
        raise ImportError(
            "inspect-scout is required for merge_scout_results. "
            "Install it with: pip install inspect-scout"
        ) from None

    if combine is not None:
        if combine not in _SCOUT_COMBINE_METHODS:
            raise ValueError(
                f"merge_scout_results: unknown combine method {combine!r}. "
                f"Choose from: {list(_SCOUT_COMBINE_METHODS)}"
            )
        if columns_to_keep and "value" not in columns_to_keep:
            raise ValueError(
                "merge_scout_results: combine works on the 'value' column, so "
                "'value' must be in columns_to_keep."
            )

    def process(
        state: AnalysisState, display: ModellingDisplay | None = None
    ) -> AnalysisState:
        if state.processed_data is None or state.processed_data.empty:
            return state

        # Validate join column exists in processed data
        if join_on_left not in state.processed_data.columns:
            raise ValueError(
                f"Column '{join_on_left}' not found in processed data. "
                f"Available columns: {state.processed_data.columns.tolist()}"
            )

        # Set defaults - include scan_model_usage for the grader model
        cols_to_keep = columns_to_keep or ["value", "explanation", "scan_model_usage"]
        final_prefix = prefix or scanner_name

        # Load Scout results
        scout_results = scan_results_df(scout_scan_path)

        # Validate scanner exists
        if scanner_name not in scout_results.scanners:
            available = list(scout_results.scanners.keys())
            raise ValueError(
                f"Scanner '{scanner_name}' not found in Scout results. "
                f"Available scanners: {available}"
            )

        scout_df = scout_results.scanners[scanner_name].copy()

        # Extract join column from metadata if it doesn't exist
        if join_on_right not in scout_df.columns:

            def extract(meta):
                try:
                    data = json.loads(meta) if isinstance(meta, str) else meta
                    return data.get(join_on_right) if isinstance(data, dict) else None
                except (json.JSONDecodeError, TypeError, AttributeError):
                    return None

            scout_df[join_on_right] = scout_df["transcript_metadata"].apply(extract)

            if display:
                display.logger.info(
                    f"Extracted '{join_on_right}' from metadata: {scout_df[join_on_right].head(3).tolist()}"
                )

        if combine is not None:
            n_results = len(scout_df)
            scout_df = _combine_scout_results(
                scout_df, join_on_right, cols_to_keep, combine, scanner_name
            )
            if display:
                display.logger.info(
                    f"Combined {n_results} '{scanner_name}' results into "
                    f"{len(scout_df)} with '{combine}'"
                )

        # Filter to requested columns
        cols_to_keep = [c for c in cols_to_keep if c in scout_df.columns]
        if not cols_to_keep:
            if display:
                display.logger.warning("No valid columns to merge")
            return state

        # The merge repeats a sample for every Scout result that has its key. It
        # also matches None with NaN, which isin does not, hence the isna check.
        scout_keys = scout_df[join_on_right]
        data_keys = state.processed_data[join_on_left]
        in_data = scout_keys.isin(data_keys) | (
            scout_keys.isna() & data_keys.isna().any()
        )
        repeated = scout_keys[in_data & scout_keys.duplicated()].unique().tolist()
        if repeated:
            raise ValueError(
                f"merge_scout_results: scanner '{scanner_name}' has more than one "
                f"result for {len(repeated)} value(s) of '{join_on_right}' that "
                f"match the processed data (e.g. {repeated[0]!r}). Merging would "
                "repeat those samples and count them more than once. Use a scanner "
                "that gives one result per sample, join on a column that is unique "
                "in the scan, or combine the results in a custom processor."
            )

        # Select columns (including join column)
        scout_df = scout_df[[join_on_right] + cols_to_keep].copy()

        # Rename ALL scout columns with prefix (including join column to avoid conflicts)
        rename_map = {c: f"{final_prefix}_{c}" for c in cols_to_keep}
        if join_on_left != join_on_right:
            rename_map[join_on_right] = f"{final_prefix}_{join_on_right}"

        scout_df = scout_df.rename(columns=rename_map)

        # Merge
        before = len(state.processed_data)
        merged = pd.merge(
            state.processed_data,
            scout_df,
            left_on=join_on_left,
            right_on=f"{final_prefix}_{join_on_right}"
            if join_on_left != join_on_right
            else join_on_right,
            how="left",
        )

        # Drop the renamed join column after merge (we don't need it)
        join_col_to_drop = f"{final_prefix}_{join_on_right}"
        if join_col_to_drop in merged.columns:
            merged = merged.drop(columns=[join_col_to_drop])

        # Report
        if display:
            matched = merged[f"{final_prefix}_{cols_to_keep[0]}"].notna().sum()
            display.logger.info(
                f"Merged '{scanner_name}': {matched}/{before} rows matched on {join_on_left}←{join_on_right}"
            )
            display.logger.info(
                f"  Added columns: {[f'{final_prefix}_{c}' for c in cols_to_keep]}"
            )

        state.processed_data = merged
        return state

    return process


@process
def audit_design_connectedness(
    pairs: Optional[List[List[str]]] = None,
    on_disconnected: str = "warn",
    test: Optional[str] = None,
) -> DataProcessor:
    """
    Check, before fitting, that each pair of crossed factors forms one connected design.

    For every ``[row_factor, col_factor]`` pair (default ``[["model", "task"]]``)
    the observed combinations form a bipartite graph. If that graph splits into
    several connected components, then with separate additive effects for both
    factors the design cannot separate differences between components from
    differences in the other factor. Estimates across components then depend on
    modelling assumptions, including the pooling structure and priors.

    The check is pairwise. For an additive model, identifying all main-effect
    contrasts requires every pair to be connected; with three or more factors
    that alone does not suffice (see the docs).

    Run it after any processor that drops or aggregates rows, with the same
    ``test`` column as the extractors, so it sees the rows the model will be
    fitted to. Each pair uses the rows where both columns are present; levels
    that appear only in left-out rows are omitted.

    The processor does not change the data or features. It adds a table
    ``design_connectedness`` with one row per pair and, for each disconnected
    pair, a table ``design_components_<row>_x_<col>`` listing which component
    each level is in. With ``on_disconnected: raise`` the tables are added to
    the in-memory state before the error; a CLI run that stops there does not
    save them.

    Args:
        pairs: Column pairs to check. Defaults to ``[["model", "task"]]``.
        on_disconnected: ``"warn"`` to warn and continue, or ``"raise"`` to stop
            the analysis.
        test: Optional boolean column marking held-out rows, as in
            ``extract_features``. Only the training rows are checked.
    """
    if pairs is None:
        pairs = [["model", "task"]]
    if on_disconnected not in ("warn", "raise"):
        raise ValueError("on_disconnected must be 'warn' or 'raise'")
    if not isinstance(pairs, (list, tuple)) or len(pairs) == 0:
        raise ValueError("pairs must be a non-empty list of [row, column] pairs")
    for pair in pairs:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(c, str) for c in pair)
        ):
            raise ValueError(f"Each pair must name two columns, got {pair!r}")
        if pair[0] == pair[1]:
            raise ValueError(f"Each pair must name two different columns, got {pair!r}")
    pairs = [list(p) for p in pairs]

    def process(
        state: AnalysisState, display: ModellingDisplay | None = None
    ) -> AnalysisState:
        data = state.processed_data
        if data is None or len(data) == 0:
            raise ValueError("audit_design_connectedness: no rows to check")
        if test is not None:
            data = data.loc[
                ~_test_mask(data, test, "audit_design_connectedness").to_numpy()
            ]
            if len(data) == 0:
                raise ValueError(
                    "audit_design_connectedness: no training rows to check"
                )

        # Check every pair before attaching anything, so a bad pair leaves no partial tables.
        reports = [
            audit_pair(data, row_factor, col_factor) for row_factor, col_factor in pairs
        ]

        verdicts = []
        for report in reports:
            verdicts.append(
                {
                    "pair": f"{report.row_factor} x {report.col_factor}",
                    "levels": f"{report.n_rows} x {report.n_cols}",
                    "observed_cells": report.n_cells_observed,
                    "grid_coverage": round(report.coverage, 4),
                    "components": report.n_components,
                    "connected": report.is_connected,
                    "rows_left_out": report.n_excluded_rows,
                }
            )
            if display:
                display.logger.info(report.message())
            if not report.is_connected:
                state.add_table(
                    report.to_frame(),
                    f"design_components_{report.row_factor}_x_{report.col_factor}",
                )
        state.add_table(pd.DataFrame(verdicts), "design_connectedness")

        problems = [r.message() for r in reports if not r.is_connected]
        if problems and on_disconnected == "raise":
            raise ValueError("Design is disconnected:\n  " + "\n  ".join(problems))
        if problems:
            text = "Design is disconnected:\n  " + "\n  ".join(problems)
            if display:
                display.logger.warning(text)
            else:
                warnings.warn(text, UserWarning, stacklevel=2)
        return state

    return process
