import datetime
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List

import yaml

from hibayes.utils import init_logger
from hibayes.utils.config import ensure_config_mapping, validate_config_keys

from ...registry import RegistryInfo, _import_path, registry_get
from .._extractor import Extractor

logger = init_logger()


@dataclass
class DataLoaderConfig:
    """Configuration for the log processor."""

    # Define a list of default extractors that are used if nothing specified
    DEFAULT_EXTRACTORS: ClassVar[List[str]] = ["base_extractor"]

    # Configuration properties
    enabled_extractors: List[Extractor] = field(default_factory=list)
    files_to_process: List[str] = field(default_factory=list)
    extracted_data: List[str] = field(default_factory=list)
    cache_path: str | None = None
    output_dir: str | None = None
    max_workers: int = 10
    batch_size: int = 1000
    cutoff: datetime.datetime | None = None

    def __post_init__(self) -> None:
        """Set up default extractors if none specified and validate config."""
        if not self.enabled_extractors:
            self.enabled_extractors = [
                registry_get(RegistryInfo(type="extractor", name=extractor))()
                for extractor in self.DEFAULT_EXTRACTORS
            ]

        # Validate mutual exclusivity
        if self.files_to_process and self.extracted_data:
            raise ValueError(
                "Cannot specify both 'files_to_process' and 'extracted_data'. "
                "Use 'files_to_process' for inspect eval logs, or 'extracted_data' "
                "for pre-extracted CSV/parquet files."
            )

        # Validate at least one data source is provided
        if (
            not self.files_to_process
            and not self.extracted_data
            and not self.cache_path
        ):
            logger.warning(
                "No data source specified. Provide 'files_to_process' for eval logs, "
                "'extracted_data' for pre-extracted files, or 'cache_path' for cached data."
            )

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "DataLoaderConfig":
        """
        Create a DataLoaderConfig from a YAML file

        The YAML should have this structure:
        ```yaml
        extractors:
          path: my_custom_extractors.py
          enabled:
            - base_extractor
            - tools_extractor
            - my_custom_extractor
        ```
        """
        with open(yaml_path) as f:
            config_dict = yaml.safe_load(f)

        return cls.from_dict(config_dict)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any] | None) -> "DataLoaderConfig":
        config_dict = ensure_config_mapping(config_dict, "DataLoaderConfig")
        validate_config_keys(config_dict, {"paths", "extractors"}, "DataLoaderConfig")

        # get paths for logs and processed data
        config_paths = ensure_config_mapping(
            config_dict.get("paths"), "data_loader.paths"
        )
        validate_config_keys(
            config_paths,
            {"files_to_process", "extracted_data", "cache_path", "output_dir"},
            "data_loader.paths",
        )
        files_to_process = config_paths.get("files_to_process", [])
        extracted_data = config_paths.get("extracted_data", [])
        cache_path = config_paths.get("cache_path")
        output_dir = config_paths.get("output_dir")

        extractors_config = ensure_config_mapping(
            config_dict.get("extractors"), "data_loader.extractors"
        )
        if "custom" in extractors_config:
            raise ValueError(
                "The 'custom' block in data_loader.extractors is no longer "
                "supported. Point 'path' at the file that defines your extractors "
                "and list them under 'enabled', for example:\n"
                "  extractors:\n"
                "    path: my_custom_extractors.py\n"
                "    enabled:\n"
                "      - base_extractor\n"
                "      - my_custom_extractor"
            )
        validate_config_keys(
            extractors_config, {"path", "enabled"}, "data_loader.extractors"
        )

        enabled_extractors = []

        # Import custom extractors if specified
        if custom_path := extractors_config.get("path", None):
            if not isinstance(custom_path, list):
                custom_path = [custom_path]
            for path in custom_path:
                _import_path(path)

        extractors_section = extractors_config.get("enabled", None)
        if extractors_section is not None and not isinstance(
            extractors_section, (list, dict)
        ):
            hint = (
                f" For a single extractor use 'enabled: [{extractors_section}]'."
                if isinstance(extractors_section, str)
                else ""
            )
            raise ValueError(
                "Expected data_loader.extractors.enabled to be a list of extractor "
                "names or a mapping of extractor names to kwargs, got "
                f"{type(extractors_section).__name__}: {extractors_section!r}.{hint}"
            )
        if isinstance(extractors_section, list):
            for extractor in extractors_section:
                if isinstance(extractor, dict):
                    if len(extractor) != 1:
                        raise ValueError(
                            "Each extractor must be either a string or a dict with kwargs"
                        )
                    extractor_name, extractor_config = next(iter(extractor.items()))
                    enabled_extractors.append(
                        registry_get(
                            RegistryInfo(type="extractor", name=extractor_name)
                        )(**(extractor_config or {}))
                    )
                else:
                    extractor_name = extractor
                    enabled_extractors.append(
                        registry_get(
                            RegistryInfo(type="extractor", name=extractor_name)
                        )()
                    )
        elif isinstance(extractors_section, dict):
            for extractor_name, extractor_config in extractors_section.items():
                extractor_fn = registry_get(
                    RegistryInfo(type="extractor", name=extractor_name)
                )
                enabled_extractors.append(extractor_fn(**(extractor_config or {})))

        return cls(
            enabled_extractors=enabled_extractors,
            files_to_process=files_to_process,
            extracted_data=extracted_data,
            cache_path=cache_path,
            output_dir=output_dir,
        )
