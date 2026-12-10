"""Tests for configuration key validation across all config classes."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from hibayes.analysis import AnalysisConfig
from hibayes.check.checker_config import CheckerConfig
from hibayes.communicate.communicate_config import CommunicateConfig
from hibayes.load import DataLoaderConfig
from hibayes.model.model_config import ModelsToRunConfig
from hibayes.platform.config import PlatformConfig
from hibayes.process.process_config import ProcessConfig
from hibayes.utils.config import ensure_config_mapping, validate_config_keys

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CONFIGS = sorted((REPO_ROOT / "examples").glob("**/files/config.yaml"))


class TestModelsToRunConfigValidation:
    """Test key validation for ModelsToRunConfig."""

    def test_valid_keys_accepted(self):
        """Test that valid keys are accepted without error."""
        config = ModelsToRunConfig.from_dict({"models": []})
        assert config is not None

    def test_unknown_key_raises_error(self):
        """Test that unknown keys raise ValueError."""
        with pytest.raises(ValueError) as exc_info:
            ModelsToRunConfig.from_dict({"unknown_key": "value"})

        assert "Unknown keys in ModelsToRunConfig" in str(exc_info.value)
        assert "unknown_key" in str(exc_info.value)

    def test_typo_suggests_correction(self):
        """Test that typos in keys suggest corrections."""
        with pytest.raises(ValueError) as exc_info:
            ModelsToRunConfig.from_dict({"paths": "some/path"})

        error_msg = str(exc_info.value)
        assert "paths" in error_msg
        assert "did you mean 'path'" in error_msg

    def test_multiple_unknown_keys(self):
        """Test that multiple unknown keys are all reported."""
        with pytest.raises(ValueError) as exc_info:
            ModelsToRunConfig.from_dict({"paths": "x", "model": []})

        error_msg = str(exc_info.value)
        assert "paths" in error_msg
        assert "model" in error_msg

    def test_none_config_accepted(self):
        """Test that None config is accepted (uses defaults)."""
        config = ModelsToRunConfig.from_dict(None)
        assert config is not None

    def test_empty_config_accepted(self):
        """Test that empty config is accepted (uses defaults)."""
        config = ModelsToRunConfig.from_dict({})
        assert config is not None


class TestProcessConfigValidation:
    """Test key validation for ProcessConfig."""

    def test_valid_keys_accepted(self):
        """Test that valid keys are accepted without error."""
        config = ProcessConfig.from_dict({"processors": []})
        assert config is not None

    def test_unknown_key_raises_error(self):
        """Test that unknown keys raise ValueError."""
        with pytest.raises(ValueError) as exc_info:
            ProcessConfig.from_dict({"unknown_key": "value"})

        assert "Unknown keys in ProcessConfig" in str(exc_info.value)
        assert "unknown_key" in str(exc_info.value)

    def test_typo_suggests_correction(self):
        """Test that typos in keys suggest corrections."""
        with pytest.raises(ValueError) as exc_info:
            ProcessConfig.from_dict({"processor": []})

        error_msg = str(exc_info.value)
        assert "processor" in error_msg
        assert "did you mean 'processors'" in error_msg

    def test_none_config_accepted(self):
        """Test that None config is accepted (uses defaults)."""
        config = ProcessConfig.from_dict(None)
        assert config is not None

    def test_empty_config_accepted(self):
        """Test that empty config is accepted (uses defaults)."""
        config = ProcessConfig.from_dict({})
        assert config is not None


class TestPlatformConfigValidation:
    """Test key validation for PlatformConfig."""

    def test_valid_keys_accepted(self):
        """Test that valid keys are accepted without error."""
        config = PlatformConfig.from_dict(
            {
                "device_type": "cpu",
                "num_devices": 4,
                "gpu_memory_fraction": 0.8,
                "chain_method": "sequential",
            }
        )
        assert config is not None
        assert config.device_type == "cpu"
        assert config.num_devices == 4

    def test_unknown_key_raises_error(self):
        """Test that unknown keys raise ValueError."""
        with pytest.raises(ValueError) as exc_info:
            PlatformConfig.from_dict({"unknown_key": "value"})

        assert "Unknown keys in PlatformConfig" in str(exc_info.value)
        assert "unknown_key" in str(exc_info.value)

    def test_typo_suggests_correction(self):
        """Test that typos in keys suggest corrections."""
        with pytest.raises(ValueError) as exc_info:
            PlatformConfig.from_dict({"device_types": "cpu"})

        error_msg = str(exc_info.value)
        assert "device_types" in error_msg
        assert "did you mean 'device_type'" in error_msg

    def test_none_config_accepted(self):
        """Test that None config is accepted (uses defaults)."""
        config = PlatformConfig.from_dict(None)
        assert config is not None

    def test_empty_config_accepted(self):
        """Test that empty config is accepted (uses defaults)."""
        config = PlatformConfig.from_dict({})
        assert config is not None


class TestCommunicateConfigValidation:
    """Test key validation for CommunicateConfig."""

    def test_valid_keys_accepted(self):
        """Test that valid keys are accepted without error."""
        config = CommunicateConfig.from_dict({"communicators": []})
        assert config is not None

    def test_unknown_key_raises_error(self):
        """Test that unknown keys raise ValueError."""
        with pytest.raises(ValueError) as exc_info:
            CommunicateConfig.from_dict({"unknown_key": "value"})

        assert "Unknown keys in CommunicateConfig" in str(exc_info.value)
        assert "unknown_key" in str(exc_info.value)

    def test_typo_suggests_correction(self):
        """Test that typos in keys suggest corrections."""
        with pytest.raises(ValueError) as exc_info:
            CommunicateConfig.from_dict({"communicator": []})

        error_msg = str(exc_info.value)
        assert "communicator" in error_msg
        assert "did you mean 'communicators'" in error_msg

    def test_none_config_accepted(self):
        """Test that None config is accepted (uses defaults)."""
        config = CommunicateConfig.from_dict(None)
        assert config is not None

    def test_empty_config_accepted(self):
        """Test that empty config is accepted (uses defaults)."""
        config = CommunicateConfig.from_dict({})
        assert config is not None


class TestCheckerConfigValidation:
    """Test key validation for CheckerConfig."""

    def test_valid_keys_accepted(self):
        """Test that valid keys are accepted without error."""
        config = CheckerConfig.from_dict({"checkers": []})
        assert config is not None

    def test_unknown_key_raises_error(self):
        """Test that unknown keys raise ValueError."""
        with pytest.raises(ValueError) as exc_info:
            CheckerConfig.from_dict({"unknown_key": "value"})

        assert "Unknown keys in CheckerConfig" in str(exc_info.value)
        assert "unknown_key" in str(exc_info.value)

    def test_typo_suggests_correction(self):
        """Test that typos in keys suggest corrections."""
        with pytest.raises(ValueError) as exc_info:
            CheckerConfig.from_dict({"checker": []})

        error_msg = str(exc_info.value)
        assert "checker" in error_msg
        assert "did you mean 'checkers'" in error_msg

    def test_paths_typo_suggests_path(self):
        """Test that 'paths' typo suggests 'path'."""
        with pytest.raises(ValueError) as exc_info:
            CheckerConfig.from_dict({"paths": "some/path"})

        error_msg = str(exc_info.value)
        assert "paths" in error_msg
        assert "did you mean 'path'" in error_msg

    def test_none_config_accepted(self):
        """Test that None config is accepted (uses defaults)."""
        config = CheckerConfig.from_dict(None)
        assert config is not None

    def test_empty_config_accepted(self):
        """Test that empty config is accepted (uses defaults)."""
        config = CheckerConfig.from_dict({})
        assert config is not None


class TestValidationHelperFunction:
    """Test the shared validate_config_keys helper behavior."""

    @pytest.mark.parametrize(
        "module_name",
        [
            "hibayes.process.process_config",
            "hibayes.communicate.communicate_config",
            "hibayes.platform.config",
            "hibayes.model.model_config",
            "hibayes.check.checker_config",
        ],
    )
    def test_config_modules_use_shared_helper(self, module_name):
        """Each config module uses the one shared helper, not its own copy."""
        module = importlib.import_module(module_name)
        assert not hasattr(module, "_validate_config_keys")
        assert module.validate_config_keys is validate_config_keys

    def test_valid_keys_pass(self):
        validate_config_keys({"a": 1}, {"a", "b"}, "Thing")

    def test_unknown_keys_reported_in_sorted_order(self):
        with pytest.raises(ValueError) as exc_info:
            validate_config_keys({"zzz": 1, "aaa": 2}, {"a"}, "Thing")

        error_msg = str(exc_info.value)
        assert error_msg.startswith("Unknown keys in Thing: 'aaa', 'zzz'.")

    def test_ensure_config_mapping_treats_none_as_empty(self):
        assert ensure_config_mapping(None, "thing") == {}

    @pytest.mark.parametrize("value", [[], ["a"], "a", 1])
    def test_ensure_config_mapping_rejects_non_mappings(self, value):
        with pytest.raises(ValueError, match="Expected thing to be a mapping"):
            ensure_config_mapping(value, "thing")

    def test_error_message_includes_allowed_keys(self):
        """Test that error messages include the list of allowed keys."""
        with pytest.raises(ValueError) as exc_info:
            ModelsToRunConfig.from_dict({"bad_key": "value"})

        error_msg = str(exc_info.value)
        assert "Allowed keys are:" in error_msg
        assert "path" in error_msg
        assert "models" in error_msg

    def test_no_suggestion_for_unrelated_key(self):
        """Test that completely unrelated keys don't get suggestions."""
        with pytest.raises(ValueError) as exc_info:
            ModelsToRunConfig.from_dict({"xyzabc123": "value"})

        error_msg = str(exc_info.value)
        assert "xyzabc123" in error_msg
        # Should not have "did you mean" for unrelated keys
        assert "did you mean" not in error_msg


class TestDataLoaderConfigValidation:
    """Test key and type validation for DataLoaderConfig."""

    def test_valid_config_accepted(self):
        config = DataLoaderConfig.from_dict(
            {
                "paths": {
                    "files_to_process": ["logs/"],
                    "cache_path": "cache.parquet",
                    "output_dir": "out/",
                },
                "extractors": {"enabled": ["base_extractor", "tools_extractor"]},
            }
        )
        assert config.files_to_process == ["logs/"]
        assert config.cache_path == "cache.parquet"
        assert config.output_dir == "out/"
        assert len(config.enabled_extractors) == 2

    def test_extracted_data_accepted(self):
        config = DataLoaderConfig.from_dict({"paths": {"extracted_data": ["a.csv"]}})
        assert config.extracted_data == ["a.csv"]

    def test_extractor_kwargs_accepted(self):
        """Arbitrary kwargs for a registered extractor are passed through."""
        config = DataLoaderConfig.from_dict(
            {"extractors": {"enabled": [{"base_extractor": {}}]}}
        )
        assert len(config.enabled_extractors) == 1

    @pytest.mark.parametrize("config", [None, {}, {"paths": None, "extractors": None}])
    def test_empty_config_uses_defaults(self, config):
        loaded = DataLoaderConfig.from_dict(config)
        assert loaded.files_to_process == []
        assert len(loaded.enabled_extractors) == len(
            DataLoaderConfig.DEFAULT_EXTRACTORS
        )

    def test_empty_extractors_section_uses_defaults(self):
        loaded = DataLoaderConfig.from_dict({"extractors": {"enabled": None}})
        assert len(loaded.enabled_extractors) == len(
            DataLoaderConfig.DEFAULT_EXTRACTORS
        )

    def test_unknown_data_loader_key_raises_error(self):
        with pytest.raises(ValueError) as exc_info:
            DataLoaderConfig.from_dict({"pathz": {"files_to_process": ["logs/"]}})

        error_msg = str(exc_info.value)
        assert "Unknown keys in DataLoaderConfig" in error_msg
        assert "did you mean 'paths'" in error_msg

    def test_unknown_paths_key_raises_error(self):
        with pytest.raises(ValueError) as exc_info:
            DataLoaderConfig.from_dict({"paths": {"file_to_process": ["logs/"]}})

        error_msg = str(exc_info.value)
        assert "Unknown keys in data_loader.paths" in error_msg
        assert "did you mean 'files_to_process'" in error_msg

    def test_misspelled_extractors_key_raises_error(self):
        with pytest.raises(ValueError) as exc_info:
            DataLoaderConfig.from_dict(
                {
                    "extractors": {
                        "enabeld": ["base_extractor", "tools_extractor"],
                    }
                }
            )

        error_msg = str(exc_info.value)
        assert "Unknown keys in data_loader.extractors" in error_msg
        assert "did you mean 'enabled'" in error_msg
        assert "Allowed keys are: ['enabled', 'path']" in error_msg

    def test_unknown_extractors_key_raises_before_import(self, tmp_path):
        """Key errors surface before any custom extractor file is imported."""
        missing = tmp_path / "does_not_exist.py"
        with pytest.raises(ValueError, match="Unknown keys in data_loader.extractors"):
            DataLoaderConfig.from_dict(
                {"extractors": {"path": str(missing), "enabeld": ["base_extractor"]}}
            )

    def test_custom_block_has_migration_message(self):
        with pytest.raises(ValueError) as exc_info:
            DataLoaderConfig.from_dict(
                {
                    "extractors": {
                        "enabled": ["base_extractor"],
                        "custom": {
                            "path": "custom_extractor.py",
                            "classes": ["Domains"],
                        },
                    }
                }
            )

        error_msg = str(exc_info.value)
        assert "'custom' block in data_loader.extractors is no longer supported" in (
            error_msg
        )
        assert "path: my_custom_extractors.py" in error_msg
        assert "enabled:" in error_msg
        assert "Unknown keys" not in error_msg

    def test_bare_string_enabled_raises_error(self):
        with pytest.raises(ValueError) as exc_info:
            DataLoaderConfig.from_dict({"extractors": {"enabled": "base_extractor"}})

        error_msg = str(exc_info.value)
        assert "data_loader.extractors.enabled" in error_msg
        assert "'enabled: [base_extractor]'" in error_msg

    @pytest.mark.parametrize("value", [True, 3])
    def test_non_list_enabled_raises_error(self, value):
        with pytest.raises(ValueError, match="data_loader.extractors.enabled"):
            DataLoaderConfig.from_dict({"extractors": {"enabled": value}})

    @pytest.mark.parametrize(
        "config, section",
        [
            ("logs/", "DataLoaderConfig"),
            ({"paths": ["logs/"]}, "data_loader.paths"),
            ({"extractors": ["base_extractor"]}, "data_loader.extractors"),
        ],
    )
    def test_non_mapping_sections_raise_error(self, config, section):
        with pytest.raises(ValueError, match=f"Expected {section} to be a mapping"):
            DataLoaderConfig.from_dict(config)


class TestAnalysisConfigValidation:
    """Test top-level key validation for AnalysisConfig."""

    def test_empty_config_accepted(self):
        config = AnalysisConfig.from_dict({})
        assert isinstance(config.data_loader, DataLoaderConfig)

    def test_none_config_accepted(self):
        """An empty YAML file loads as None and should use defaults."""
        config = AnalysisConfig.from_dict(None)
        assert isinstance(config.data_process, ProcessConfig)

    def test_empty_sections_accepted(self):
        """Sections left blank in YAML (e.g. 'platform:') use defaults."""
        config = AnalysisConfig.from_dict(
            {
                "data_loader": None,
                "data_process": None,
                "model": None,
                "check": None,
                "communicate": None,
                "platform": None,
            }
        )
        assert isinstance(config.platform, PlatformConfig)

    def test_process_instead_of_data_process_raises_error(self):
        with pytest.raises(ValueError) as exc_info:
            AnalysisConfig.from_dict({"process": {"processors": ["groupby"]}})

        error_msg = str(exc_info.value)
        assert "Unknown keys in AnalysisConfig" in error_msg
        assert "'process' (did you mean 'data_process'?)" in error_msg

    def test_misspelled_model_raises_error(self):
        with pytest.raises(ValueError) as exc_info:
            AnalysisConfig.from_dict({"modle": {"models": []}})

        assert "'modle' (did you mean 'model'?)" in str(exc_info.value)

    def test_error_lists_allowed_keys(self):
        with pytest.raises(ValueError) as exc_info:
            AnalysisConfig.from_dict({"xyzabc123": {}})

        error_msg = str(exc_info.value)
        assert "did you mean" not in error_msg
        for key in [
            "check",
            "communicate",
            "data_loader",
            "data_process",
            "model",
            "platform",
        ]:
            assert key in error_msg

    def test_nested_errors_propagate(self):
        with pytest.raises(ValueError, match="did you mean 'paths'"):
            AnalysisConfig.from_dict({"data_loader": {"pathz": {}}})

    def test_non_mapping_section_raises_error(self):
        with pytest.raises(ValueError, match="Expected data_process to be a mapping"):
            AnalysisConfig.from_dict({"data_process": ["groupby"]})

    def test_non_mapping_config_raises_error(self):
        with pytest.raises(ValueError, match="Expected AnalysisConfig to be a mapping"):
            AnalysisConfig.from_dict(["data_loader"])


@pytest.mark.parametrize(
    "config_path",
    EXAMPLE_CONFIGS,
    ids=[str(p.relative_to(REPO_ROOT)) for p in EXAMPLE_CONFIGS],
)
def test_example_configs_still_load(config_path, monkeypatch):
    """Every example config in the repo passes the stricter validation."""
    # Example configs use paths relative to the directory dvc runs them from.
    monkeypatch.chdir(config_path.parent.parent)
    config = AnalysisConfig.from_yaml(str(config_path))
    assert isinstance(config, AnalysisConfig)


def test_example_configs_found():
    assert len(EXAMPLE_CONFIGS) >= 10
