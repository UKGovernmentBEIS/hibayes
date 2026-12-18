from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pandas as pd
import pytest

from hibayes.analysis_state import AnalysisState
from hibayes.ui import ModellingDisplay
from hibayes.utils.logger import close_session_log


# Markers for tests too long to run on every push, and the option that runs
# each of them.
OPT_IN_MARKERS = {
    "slow": ("--runslow", "fits models: parameter recovery and check verdicts"),
    "calibration": (
        "--runcalibration",
        "hundreds of fits per model: simulation-based calibration",
    ),
}


def pytest_addoption(parser):
    for marker, (option, what) in OPT_IN_MARKERS.items():
        parser.addoption(
            option,
            action="store_true",
            default=False,
            help=f"also run tests marked {marker} ({what})",
        )


def pytest_collection_modifyitems(config, items):
    for marker, (option, _) in OPT_IN_MARKERS.items():
        if config.getoption(option):
            continue
        skip = pytest.mark.skip(reason=f"{marker} test: run with {option}")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolated_logging(tmp_path_factory, monkeypatch):
    """Keep persistent logs out of the user's log directory and restore the
    logging configuration after each test."""
    for name in (
        "HIBAYES_PY_LOGGER_FILE",
        "HIBAYES_PY_LOGGER_LEVEL",
        "HIBAYES_LOG_FORMAT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HIBAYES_LOG_DIR", str(tmp_path_factory.mktemp("logs")))
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    close_session_log()
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.fixture
def sample_analysis_state() -> AnalysisState:
    """Basic AnalysisState with sample data."""
    data = pd.DataFrame(
        {
            "model": ["gpt-4", "gpt-4", "claude", "claude"],
            "task": ["math", "reading", "math", "reading"],
            "score": [0.8, 0.9, 0.7, 0.85],
            "difficulty": [0.2, 0.4, 0.3, 0.5],
        }
    )
    return AnalysisState(data=data)


@pytest.fixture
def sample_data_with_missing() -> pd.DataFrame:
    """Sample data with missing values."""
    return pd.DataFrame(
        {
            "model": ["gpt-4", "gpt-4", None, "claude"],
            "task": ["math", None, "math", "reading"],
            "score": [0.8, 0.9, 0.7, 0.85],
        }
    )


@pytest.fixture
def sample_binomial_data() -> pd.DataFrame:
    """Sample data for binomial groupby tests."""
    return pd.DataFrame(
        {
            "model": ["gpt-4", "gpt-4", "gpt-4", "claude", "claude"],
            "task": ["math", "math", "math", "reading", "reading"],
            "score": [1, 0, 1, 1, 0],
        }
    )


@pytest.fixture
def mock_display() -> ModellingDisplay:
    """Mock display object."""
    display = MagicMock(spec=ModellingDisplay)
    display.logger = MagicMock()
    return display
