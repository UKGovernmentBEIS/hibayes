"""Regression tests for review findings in config parsing (model and platform
config) and in the exit status of the TUI commands."""

from __future__ import annotations

import pytest

from hibayes.model import ModelConfig, ModelsToRunConfig
from hibayes.model.model_config import FitConfig
from hibayes.platform import PlatformConfig

MODEL = "two_level_group_binomial"


def _names(config: ModelsToRunConfig) -> list[tuple[str, object]]:
    return [(model.__name__, cfg.tag) for model, cfg in config.enabled_models]


# --- the `models` section --------------------------------------------------


def test_models_as_a_string_is_rejected_not_replaced_by_the_default():
    with pytest.raises(ValueError, match="'models' must be a list"):
        ModelsToRunConfig.from_dict({"models": MODEL})


def test_models_entry_of_wrong_type_is_rejected():
    with pytest.raises(ValueError, match="An entry of 'models'"):
        ModelsToRunConfig.from_dict({"models": [42]})


def test_missing_models_section_still_runs_the_default_model():
    assert _names(ModelsToRunConfig.from_dict({})) == [(MODEL, None)]
    assert _names(ModelsToRunConfig.from_dict({"models": None})) == [(MODEL, None)]


def test_list_entry_without_config_uses_defaults():
    config = ModelsToRunConfig.from_dict({"models": [{"name": MODEL}]})
    assert _names(config) == [(MODEL, None)]
    assert config.enabled_models[0][1].fit == FitConfig()


def test_list_entry_with_null_config_uses_defaults():
    config = ModelsToRunConfig.from_dict({"models": [{"name": MODEL, "config": None}]})
    assert _names(config) == [(MODEL, None)]


@pytest.mark.parametrize("misplaced", [{"fit": {"samples": 10}}, {"tag": "v2"}])
def test_keys_beside_config_in_a_list_entry_are_rejected(misplaced):
    with pytest.raises(ValueError, match="Unknown keys in an entry of 'models'"):
        ModelsToRunConfig.from_dict(
            {"models": [{"name": MODEL, "config": {}, **misplaced}]}
        )


def test_list_entry_without_name_is_rejected():
    with pytest.raises(ValueError, match="no 'name'"):
        ModelsToRunConfig.from_dict({"models": [{"config": {}}]})


# --- duplicate model names -------------------------------------------------


def test_two_entries_of_one_model_without_tags_are_rejected():
    with pytest.raises(ValueError, match="distinct 'tag'"):
        ModelsToRunConfig.from_dict({"models": [MODEL, MODEL]})
    with pytest.raises(ValueError, match="distinct 'tag'"):
        ModelsToRunConfig.from_dict(
            {
                "models": [
                    {"name": MODEL, "config": {"tag": "a"}},
                    {"name": MODEL, "config": {"tag": "a"}},
                ]
            }
        )


def test_tag_zero_distinguishes_two_entries():
    config = ModelsToRunConfig.from_dict(
        {
            "models": [
                {"name": MODEL, "config": {"tag": 0}},
                {"name": MODEL, "config": {"tag": 1}},
                MODEL,
            ]
        }
    )
    assert _names(config) == [(MODEL, 0), (MODEL, 1), (MODEL, None)]


# --- the `fit` section -----------------------------------------------------


def test_empty_fit_section_means_defaults():
    assert ModelConfig.from_dict({"fit": None}).fit == FitConfig()


def test_fit_section_must_be_a_mapping():
    with pytest.raises(ValueError, match="mapping"):
        ModelConfig.from_dict({"fit": ["samples", 10]})


def test_unknown_fit_key_is_reported_with_a_suggestion():
    with pytest.raises(ValueError, match="did you mean 'samples'"):
        ModelConfig.from_dict({"fit": {"sampels": 10}})


@pytest.mark.parametrize(
    "fit",
    [
        {"method": "nuts"},
        {"method": "SVI"},
        {"chains": "four"},
        {"chains": 0},
        {"chains": 2.5},
        {"chains": True},
        {"samples": 0},
        {"samples": "100"},
        {"warmup": -1},
        {"init_strategy": "random"},
    ],
)
def test_invalid_fit_values_are_rejected_when_the_config_is_read(fit):
    with pytest.raises(ValueError):
        ModelConfig.from_dict({"fit": fit})


def test_valid_fit_values_are_accepted():
    fit = ModelConfig.from_dict(
        {"fit": {"method": "HMC", "chains": 1, "samples": 5, "warmup": 0}}
    ).fit
    assert (fit.method, fit.chains, fit.samples, fit.warmup) == ("HMC", 1, 5, 0)


def test_from_dict_does_not_modify_the_extra_kwargs_it_is_given():
    extra = {"a": 1}
    ModelConfig.from_dict({"extra_kwargs": extra, "b": 2})
    assert extra == {"a": 1}


def test_model_config_survives_save_and_load(tmp_path):
    import json

    config = ModelConfig.from_dict(
        {"fit": {"samples": 7, "chains": 1}, "tag": 0, "link_function": "identity"}
    )
    config.save(tmp_path / "model_config.json")
    loaded = ModelConfig.from_dict(
        json.loads((tmp_path / "model_config.json").read_text())
    )
    assert loaded == config


# --- platform --------------------------------------------------------------


@pytest.mark.parametrize("num_devices", [None, 1])
def test_unsupported_device_type_is_rejected(num_devices):
    with pytest.raises(ValueError, match="Unsupported device type"):
        PlatformConfig.from_dict({"device_type": "tpu", "num_devices": num_devices})


def test_unsupported_chain_method_is_rejected():
    with pytest.raises(ValueError, match="Unsupported chain method"):
        PlatformConfig.from_dict({"chain_method": "paralel"})


@pytest.mark.parametrize("chain_method", ["parallel", "sequential", "vectorized"])
def test_supported_chain_methods_are_accepted(chain_method):
    assert PlatformConfig(chain_method=chain_method).chain_method == chain_method


# --- exit status of a command run in the TUI -------------------------------


@pytest.fixture
def headless_tui(monkeypatch):
    from hibayes.ui.textual import app as tui

    run = tui.HiBayesApp.run
    monkeypatch.setattr(
        tui.HiBayesApp, "run", lambda self, **kwargs: run(self, headless=True)
    )
    return tui


def test_tui_command_exits_non_zero_when_the_pipeline_fails(headless_tui):
    def failing(args, display=None):
        raise RuntimeError("pipeline failed")

    with pytest.raises(SystemExit) as exit_info:
        headless_tui.run_with_tui(failing, None)
    assert exit_info.value.code not in (None, 0)


def test_tui_command_returns_normally_when_the_pipeline_succeeds(headless_tui):
    ran = []
    headless_tui.run_with_tui(lambda args, display=None: ran.append(args), "args")
    assert ran == ["args"]
