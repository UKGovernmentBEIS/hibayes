import json
import numbers
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Literal, Optional, Tuple

import numpy as np
import yaml
from numpyro.infer.initialization import init_to_mean, init_to_median, init_to_uniform

from ..registry import RegistryInfo, _import_path, registry_get
from ..utils import init_logger
from ..utils.config import ensure_config_mapping, validate_config_keys
from ._model import Model
from .utils import cloglog_to_prob, link_to_key, logit_to_prob, probit_to_prob

logger = init_logger()


Method = Literal["NUTS", "HMC"]  # MCMC sampler type
METHODS: Tuple[str, ...] = ("NUTS", "HMC")

LINK_FUNCTION_MAP: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "identity": lambda x: x,
    "logit": logit_to_prob,
    "sigmoid": logit_to_prob,
    "probit": probit_to_prob,
    "cloglog": cloglog_to_prob,
}

INIT_FUNCTION_MAP: Dict[str, Callable[..., Any]] = {
    "median": init_to_median,
    "mean": init_to_mean,
    "uniform": init_to_uniform,
}


@dataclass(frozen=True, slots=True)
class FitConfig:
    method: Method = "NUTS"
    samples: int = 2000
    warmup: int = 1000
    chains: int = 4
    seed: int = 0
    progress_bar: bool = True
    target_accept: float = 0.95
    max_tree_depth: int = 10
    init_strategy: str = (
        "median"  # initialization strategy for NUTS, one of: median, mean, uniform
    )

    def validate(self) -> None:
        """Raise if a setting cannot be used. Called when a config is read, so
        that a mistake is reported then and not after the prior checks."""
        if self.method not in METHODS:
            raise ValueError(
                f"Unsupported inference method: {self.method!r}. "
                f"Must be one of {list(METHODS)}."
            )
        for name, lowest in (("samples", 1), ("warmup", 0), ("chains", 1)):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Integral)
                or value < lowest
            ):
                raise ValueError(
                    f"'{name}' in fit config must be an integer >= {lowest}, "
                    f"got {value!r}."
                )
        if self.init_strategy not in INIT_FUNCTION_MAP:
            raise ValueError(
                f"Init strategy '{self.init_strategy}' not recognised. "
                f"Must be one of {list(INIT_FUNCTION_MAP.keys())}."
            )

    def merged(self, **updates: Any) -> "FitConfig":
        """Return a *new* FitConfig with updates applied."""
        return replace(self, **updates)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    fit: FitConfig = field(default_factory=FitConfig)

    main_effect_params: Optional[
        List[str]
    ] = None  # a list of the main effect parameters in the model which you would like to plot. If None then all parameters are treated as main.
    tag: Optional[str] = None  # a tag for the model config - e.g. version 1
    link_function: Callable[[np.ndarray], np.ndarray] = field(
        default=logit_to_prob  # link function for the model
    )
    extra_kwargs: Dict[str, Any] = field(
        default_factory=dict
    )  # to allow for high degrees of customisation in the creation of new @model functions the user can provide additional kwargs that will be passed to the model builder.

    def __post_init__(self) -> None:
        if self.tag is not None and any(sep in str(self.tag) for sep in ("/", "\\")):
            raise ValueError(
                f"Model tag {self.tag!r} must not contain '/' or '\\'; it is used "
                "as part of the model's directory name when the analysis state "
                "is saved."
            )

    def get_plot_params(self) -> List[str] | None:
        """Get a list of parameters to plot based on the configuration."""
        return self.main_effect_params

    @classmethod
    def from_yaml(cls, path: str) -> "ModelConfig":
        """Load configuration from a yaml file."""
        with open(path, "r") as f:
            config: dict = yaml.safe_load(f)

        return cls.from_dict(config)

    @classmethod
    def from_dict(cls, config: dict) -> "ModelConfig":
        """Load configuration from a dictionary."""
        config = ensure_config_mapping(config, "model config").copy()

        known_fields = set(cls.__dataclass_fields__.keys())

        # Extract known fields
        structured_args = {}
        for field_name in known_fields:
            if field_name in config:
                structured_args[field_name] = config.pop(field_name)

        # Everything left goes to extra_kwargs
        extra_kwargs = dict(structured_args.get("extra_kwargs") or {})
        extra_kwargs.update(config)

        # Process fit config (an empty `fit:` section means the defaults)
        fit_dict = ensure_config_mapping(structured_args.get("fit"), "fit").copy()
        validate_config_keys(
            fit_dict, set(FitConfig.__dataclass_fields__.keys()), "fit config"
        )
        fit_config = FitConfig(**fit_dict)
        fit_config.validate()

        # Process link function
        link_arg = structured_args.get("link_function", "logit")

        if isinstance(link_arg, str):
            if link_arg not in LINK_FUNCTION_MAP:
                raise ValueError(
                    f"Link function {link_arg} not recognised. Must be one of {list(LINK_FUNCTION_MAP.keys())}."
                )
            link_function = LINK_FUNCTION_MAP[link_arg]
        elif callable(link_arg):
            if link_arg not in LINK_FUNCTION_MAP.values():
                raise ValueError(
                    "Link function must be one of the predefined functions or a custom callable."
                )
            link_function = link_arg
        else:
            raise ValueError(
                "Link function must be a string or a callable. "
                f"Got {type(link_arg)} instead."
            )

        model_config = cls(
            fit=fit_config,
            main_effect_params=structured_args.get("main_effect_params", None),
            tag=structured_args.get("tag", None),
            link_function=link_function,
            extra_kwargs=extra_kwargs,
        )

        return model_config

    def save(self, path: Path) -> None:
        """Save the model configuration as a json file."""
        state = asdict(self)
        state["link_function"] = link_to_key(state["link_function"], LINK_FUNCTION_MAP)
        with path.open("w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)


def model_name(model: Callable, model_config: ModelConfig) -> str:
    """The name a model is known by and saved under: the model function's name,
    followed by the config's tag if it has one (``0`` is a tag; ``None`` and
    ``""`` are not)."""
    tag = model_config.tag
    if tag is not None and str(tag) != "":
        return f"{model.__name__}_{tag}"
    return model.__name__


@dataclass
class ModelsToRunConfig:
    """Configuration which determines the models to run and loads in args"""

    DEFAULT_MODELS: ClassVar[List[str]] = ["two_level_group_binomial"]

    enabled_models: List[Tuple[Model, ModelConfig]] = field(
        default_factory=list,
    )

    def __post_init__(self) -> None:
        """Set up default models with default args if none specified."""
        if not self.enabled_models:
            self.enabled_models = [
                (registry_get(RegistryInfo(type="model", name=model))(), ModelConfig())
                for model in self.DEFAULT_MODELS
            ]

        # Each model is saved to models/<model name>/, and looked up by name:
        # two under one name would overwrite each other's results.
        names = [
            model_name(model, config)
            for model, config in self.enabled_models
            if getattr(model, "__name__", None) is not None
        ]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"More than one model to run is named {', '.join(map(repr, duplicates))}. "
                "A model's name is its function name followed by its tag, so "
                "give each entry of the same model a distinct 'tag' in its config."
            )

    @classmethod
    def from_yaml(cls, path: str) -> "ModelsToRunConfig":
        """Load configuration from a yaml file."""
        with open(path, "r") as f:
            config: dict = yaml.safe_load(f)

        return cls.from_dict(config)

    @classmethod
    def from_dict(cls, config: dict) -> "ModelsToRunConfig":
        """Load configuration from a dictionary."""
        if config is None:
            config = {}

        # Validate config keys
        allowed_keys = {"path", "models"}
        validate_config_keys(config, allowed_keys, "ModelsToRunConfig")

        enabled_models = []

        # so custom models are registered and can be treated as default
        if custom_path := config.get("path", None):
            if not isinstance(custom_path, list):
                custom_path = [custom_path]
            for path in custom_path:
                _import_path(path)

        model_section = config.get("models", None)
        if isinstance(model_section, list):
            for model in model_section:
                if isinstance(model, dict):
                    # settings belong under `config`; a key beside it (e.g. a
                    # misplaced `fit` or `tag`) would otherwise be ignored
                    validate_config_keys(
                        model, {"name", "config"}, "an entry of 'models'"
                    )
                    if "name" not in model:
                        raise ValueError(
                            f"An entry of 'models' has no 'name': {model!r}"
                        )
                    name = model["name"]

                    model_config = ModelConfig.from_dict(model.get("config"))
                    enabled_models.append(
                        (
                            registry_get(RegistryInfo(type="model", name=name))(
                                **model_config.extra_kwargs
                            ),
                            model_config,
                        )
                    )
                elif isinstance(model, str):
                    model_config = ModelConfig()
                    enabled_models.append(
                        (
                            registry_get(RegistryInfo(type="model", name=model))(),
                            model_config,
                        )
                    )
                else:
                    raise ValueError(
                        "An entry of 'models' must be a model name or a mapping "
                        f"with 'name' and 'config', got {type(model).__name__}: "
                        f"{model!r}"
                    )
        elif isinstance(model_section, dict):
            for name, model_config in model_section.items():
                model_config = ModelConfig.from_dict(model_config)
                enabled_models.append(
                    (
                        registry_get(RegistryInfo(type="model", name=name))(
                            **model_config.extra_kwargs
                        ),
                        model_config,
                    )
                )
        elif model_section is not None:
            # e.g. `models: my_model`: running the default model instead would
            # be a silent surprise
            raise ValueError(
                "'models' must be a list of models or a mapping of model names "
                f"to configs, got {type(model_section).__name__}: {model_section!r}"
            )

        return cls(enabled_models=enabled_models)
