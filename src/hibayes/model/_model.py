from __future__ import annotations

import inspect
import warnings
from functools import wraps
from typing import Any, Callable, Dict, List, Protocol, Tuple

from ..process import Features
from ..registry import RegistryInfo, registry_add, registry_tag


class Model(Protocol):
    """
    Numpyro model
    """

    def __call__(
        self,
        features: Features,
    ) -> None:
        """
        A NumPyro model is a callable that defines a probabilistic program using
        NumPyro primitives (numpyro.sample, numpyro.param, etc.) to specify
        the joint probability distribution over random variables and observed data.

            Args:
                features: Features to be passed to the model.
        """
        ...


class MissingModelStoryWarning(UserWarning):
    """A model was registered without a story (see ``model``)."""


def model(
    model_builder: Callable[..., Model] | None = None,
    *,
    story: str | None = None,
) -> Callable[..., Any]:
    """
    Decorator to register a model and enforce an agreed upon interface for the model.

    Use as ``@model(story="...")``. The story is a plain-language account of how
    the model assumes the data came about: a few short statements, in
    generative order (population, then groups, then observations), complete
    enough that a reader could simulate data from them, with each assumption
    (exchangeability, independence, ...) stated outright. It is available as
    ``.story`` on the builder and on the model it returns, is logged when the
    model is run and is saved with the analysis state.

    Bare ``@model`` still works but emits a ``MissingModelStoryWarning``.

    Args:
        model_builder: builder which creates a model. Through decorating the builder, the model is registered.
        story: the theorised data generating process and its assumptions.
    Returns:
        Model with registration.
    """
    if model_builder is None:
        # called with arguments: @model(story="...")
        return lambda builder: _register_model(builder, story)
    if not callable(model_builder):
        raise TypeError(
            'Pass the story by keyword: @model(story="..."), not @model("...").'
        )
    return _register_model(model_builder, story)


def _register_model(
    model_builder: Callable[..., Model], story: str | None
) -> Callable[..., Model]:
    if story is not None and not isinstance(story, str):
        raise TypeError(f"Model story must be a str, got {type(story).__name__}.")
    story = (inspect.cleandoc(story).strip() or None) if story else None
    if story is None:
        warnings.warn(
            f"Model '{model_builder.__name__}' has no story. Describe the data "
            "generating process it assumes with "
            '@model(story="..."); see the hibayes models documentation.',
            MissingModelStoryWarning,
            stacklevel=3,
        )

    @wraps(model_builder)
    def model_wrapper(*args, **kwargs) -> Model:
        modeller = model_builder(*args, **kwargs)

        @wraps(model_builder)
        def model_interface(
            features: Features,
        ) -> None:
            """
            Wrapper to enforce the interface of the model.
            """
            if "obs" not in features:
                raise ValueError("Model must have 'obs' in features.")

            return modeller(features)

        model_interface.story = story

        # Keep attributes the builder set on the model it returned, e.g.
        # ``coords_and_dims`` (see ``model_coords_and_dims``).
        for name, value in getattr(modeller, "__dict__", {}).items():
            if not name.startswith("__"):
                setattr(model_interface, name, value)

        kwargs_pass = {k: v for k, v in kwargs.items() if k != "info"}

        registry_tag(
            model_builder,
            model_interface,
            *args,
            info=registry_info,
            **kwargs_pass,
        )

        return model_interface

    model_wrapper.story = story

    registry_info = RegistryInfo(
        type="model", name=model_builder.__name__, metadata={"story": story}
    )
    registry_add(model_wrapper, registry_info)

    return model_wrapper


def model_coords_and_dims(
    model: Model,
    coords: Dict[str, List[Any]] | None,
    dims: Dict[str, List[str]] | None,
) -> Tuple[Dict[str, List[Any]] | None, Dict[str, List[str]] | None]:
    """
    Coords and dims for one model: the processed ones plus any the model declares.

    A model builder can name the dimensions of its own variables (typically
    ``numpyro.deterministic`` sites, which ``extract_features`` knows nothing
    about) by attaching a ``coords_and_dims(coords, dims)`` function to the
    model it returns. It receives copies of the processed coords and dims and
    returns the ones to use for this model. A model's dims are used only where
    every coord they name exists (e.g. not when features were built by hand
    without ``extract_features``).

    Dims a user set explicitly (e.g. with the ``set_dims`` processor) win over
    the model's, unless they name a different number of dimensions than the
    model declares for that variable: such an entry cannot fit the variable
    (``extract_features`` assumes every ``{feature}_effects`` has one
    dimension), so it is dropped, whether or not the model's can be used.
    """
    hook = getattr(model, "coords_and_dims", None)
    if hook is None:
        return coords, dims
    new_coords, declared = hook(dict(coords or {}), dict(dims or {}))
    processed = {
        name: value
        for name, value in (dims or {}).items()
        if len(value) == len(declared.get(name, value))
    }
    usable = {
        name: value
        for name, value in declared.items()
        if all(dim in new_coords for dim in value)
    }
    return new_coords, {**usable, **processed}
