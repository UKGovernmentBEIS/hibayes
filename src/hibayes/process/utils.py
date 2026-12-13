from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd


def get_category_order(
    series: pd.Series,
    feature_name: str,
    reference_category: Any | None = None,
    custom_order: list[Any] | None = None,
) -> pd.Index:
    """
    Determine the ordering of categories for a categorical feature.

    Args:
        series: The pandas Series containing the categorical data.
        feature_name: Name of the feature (used in error messages).
        reference_category: If provided, this category will be placed first (index 0),
            making it the reference/baseline in dummy coding.
        custom_order: If provided, specifies the full ordering of categories.
            The first category becomes the reference. Takes precedence over
            reference_category if both are specified.

    Returns:
        pd.Index with the ordered category values.

    Raises:
        ValueError: If custom_order is missing categories found in the data,
            or if reference_category is not found in the data, or if the series
            contains missing values.
    """
    n_missing = int(series.isna().sum())
    if n_missing:
        raise ValueError(
            f"Categorical feature '{feature_name}' has {n_missing} missing value(s). "
            "Drop these rows first (e.g. with the drop_rows_with_missing_features "
            "processor) or replace them with an explicit category."
        )

    if custom_order is not None:
        # User specified full ordering
        duplicated = sorted(
            {c for c in custom_order if list(custom_order).count(c) > 1}, key=str
        )
        if duplicated:
            raise ValueError(
                f"category_order for '{feature_name}' lists {duplicated} more than "
                "once. Each category must appear exactly once."
            )
        unique_in_data = set(series.unique())
        unique_in_order = set(custom_order)

        # Check for categories in data but not in order
        missing_from_order = unique_in_data - unique_in_order
        if missing_from_order:
            raise ValueError(
                f"category_order for '{feature_name}' is missing categories found in data: "
                f"{sorted(missing_from_order)}"
            )

        # Filter to only categories present in data (in specified order)
        return pd.Index([c for c in custom_order if c in unique_in_data])

    if reference_category is not None:
        # User specified just the reference category
        _, default_index = pd.factorize(series, sort=True)

        if reference_category not in default_index:
            raise ValueError(
                f"reference_categories['{feature_name}'] = {reference_category!r} not found in data. "
                f"Available categories: {default_index.tolist()}"
            )

        # Put reference category first, keep others in sorted order
        others = [c for c in default_index if c != reference_category]
        return pd.Index([reference_category] + others)

    # Default: alphabetical sorting
    _, index = pd.factorize(series, sort=True)
    return index


def infer_jax_dtype(pandas_series: pd.Series) -> jnp.dtype:
    """Infer appropriate JAX dtype from pandas series."""
    pandas_dtype = pandas_series.dtype

    # int types
    if pandas_dtype.kind == "i":  # signed integer
        return jnp.int32
    elif pandas_dtype.kind == "u":  # unsigned integer
        if pandas_dtype.itemsize <= 4:
            return jnp.uint32
        else:
            return jnp.uint64
    # flt types
    elif pandas_dtype.kind == "f":  # floating point
        return jnp.float32  # no float64 for GPU performance

    # bool type
    elif pandas_dtype.kind == "b":  # boolean
        return jnp.bool_
    raise ValueError(
        f"Unsupported pandas dtype '{pandas_dtype}' for conversion to JAX dtype."
    )


def check_feature_values(
    series: pd.Series,
    feature_name: str,
    dtype: Any,
    *,
    allow_missing: bool = True,
) -> None:
    """
    Check that a column survives the conversion to a JAX array of ``dtype``.

    Raises:
        ValueError: If integer values fall outside the range of the JAX dtype
            (they would silently wrap around), or if ``allow_missing`` is False
            and the column has missing values.
    """
    if not allow_missing:
        n_missing = int(series.isna().sum())
        if n_missing:
            raise ValueError(
                f"Feature '{feature_name}' has {n_missing} missing value(s). "
                "Drop these rows first (e.g. with the "
                "drop_rows_with_missing_features processor)."
            )

    if series.dtype.kind in "iu" and len(series):
        # the dtype JAX really stores, e.g. 32 bit unless x64 is enabled
        info = np.iinfo(jax.dtypes.canonicalize_dtype(dtype))
        low, high = int(series.min()), int(series.max())
        if low < info.min or high > info.max:
            raise ValueError(
                f"Feature '{feature_name}' has integer values in [{low}, {high}], "
                f"outside the range of {info.dtype} ([{info.min}, {info.max}]) used "
                "for model features; they would wrap around. Rescale the column "
                "or convert it to float first."
            )
