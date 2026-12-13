"""Regression tests for review findings in hibayes.registry."""

import logging
import sys

import pytest

from hibayes.process import groupby
from hibayes.process.process_config import ProcessConfig
from hibayes.registry import (
    RegistryInfo,
    _import_path,
    registry_add,
    registry_info,
    registry_tag,
)
from hibayes.registry import registry as registry_module
from hibayes.registry.registry import REGISTRY_PARAMS


@pytest.fixture
def restore_registry():
    """Undo registrations and imports made by a test."""
    registry = dict(registry_module._registry)
    modules = set(sys.modules)
    yield
    registry_module._registry.clear()
    registry_module._registry.update(registry)
    for name in set(sys.modules) - modules:
        del sys.modules[name]


def test_failed_custom_import_is_retried(tmp_path, restore_registry):
    path = tmp_path / "custom_broken.py"
    path.write_text(
        "from hibayes.process import process\n"
        "@process\n"
        "def review_fix_first():\n"
        "    return lambda state, display=None: state\n"
        "raise RuntimeError('boom')\n"
    )
    with pytest.raises(RuntimeError, match="boom"):
        _import_path(str(path))
    assert str(path.resolve()) not in sys.modules
    # used to return the half-imported module without complaint
    with pytest.raises(RuntimeError, match="boom"):
        _import_path(str(path))

    path.write_text(
        "from hibayes.process import process\n"
        "@process\n"
        "def review_fix_second():\n"
        "    return lambda state, display=None: state\n"
    )
    _import_path(str(path))
    assert "processor:review_fix_second" in registry_module._registry


def test_custom_import_runs_once(tmp_path, restore_registry):
    path = tmp_path / "custom_once.py"
    path.write_text("COUNT = 1\n")
    first = _import_path(str(path))
    assert first.COUNT == 1
    path.write_text("COUNT = 2\n")
    assert _import_path(str(path)) is first


def test_replacing_a_built_in_logs_a_warning(tmp_path, caplog, restore_registry):
    path = tmp_path / "custom_override.py"
    path.write_text(
        "from hibayes.process import process\n"
        "@process\n"
        "def groupby(groupby_columns=None):\n"
        "    return lambda state, display=None: state\n"
    )
    with caplog.at_level(logging.WARNING, logger="hibayes.registry.registry"):
        _import_path(str(path))

    assert "processor 'groupby' from custom_override replaces the built-in" in (
        caplog.text
    )
    # the custom one still wins: users may replace a built-in on purpose
    assert registry_module._registry["processor:groupby"] is not groupby
    assert registry_module._registry["processor:groupby"].__module__ == (
        "custom_override"
    )


def test_registering_from_the_same_module_does_not_warn(caplog, restore_registry):
    def builder():
        return None

    info = RegistryInfo(type="processor", name="review_fix_same_module")
    with caplog.at_level(logging.WARNING, logger="hibayes.registry.registry"):
        registry_add(builder, info)

        def builder():  # noqa: F811 - the same module registering again
            return None

        registry_add(builder, info)
    assert caplog.text == ""


@pytest.mark.parametrize("kwarg", ["type", "o", "info"])
def test_custom_processor_argument_names(tmp_path, kwarg, restore_registry):
    path = tmp_path / f"custom_kwarg_{kwarg}.py"
    path.write_text(
        "from hibayes.process import process\n"
        "@process\n"
        f"def review_fix_kwarg_{kwarg}({kwarg}='x'):\n"
        "    return lambda state, display=None: state\n"
    )
    config = ProcessConfig.from_dict(
        {"path": str(path), "processors": [{f"review_fix_kwarg_{kwarg}": {kwarg: "y"}}]}
    )
    (processor,) = config.enabled_processors
    assert getattr(processor, REGISTRY_PARAMS) == {kwarg: "y"}


def test_registry_tag_accepts_info_by_position_or_keyword():
    def builder(a, b=2, type=None, o=None):
        return None

    info = RegistryInfo(type="processor", name="review_fix_tag")

    def by_keyword():
        return None

    registry_tag(builder, by_keyword, 1, info=info, b=3, type="t", o="o")
    assert registry_info(by_keyword) is info
    assert getattr(by_keyword, REGISTRY_PARAMS) == {
        "a": 1,
        "b": 3,
        "type": "t",
        "o": "o",
    }

    def by_position():
        return None

    registry_tag(builder, by_position, info, 1, b=3)
    assert registry_info(by_position) is info
    assert getattr(by_position, REGISTRY_PARAMS) == {"a": 1, "b": 3}

    with pytest.raises(TypeError, match="info"):
        registry_tag(builder, by_position, 1)
