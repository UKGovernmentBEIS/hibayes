"""Tests for persistent (invocation-level) file logging."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import re
import subprocess
import sys
import threading
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import jax.numpy as jnp
import pandas as pd
import pytest

from hibayes.analysis import communicate, model_checks, process_data
from hibayes.analysis_state import AnalysisState, ModelAnalysisState
from hibayes.model import ModelConfig, fit
from hibayes.model.models import two_level_group_binomial
from hibayes.platform import PlatformConfig, configure_computation_platform
from hibayes.ui import ModellingDisplay
from hibayes.ui.textual.app import HiBayesApp
from hibayes.ui.logger import display_message
from hibayes.ui.textual.display import TextualDisplay
from hibayes.utils import file_logging, init_logger
from hibayes.utils.logger import (
    SESSION_LOG_KEEP,
    active_log_file,
    close_session_log,
    ensure_file_logging,
    file_log_handlers,
)

LOG_NAME = re.compile(r"\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d_(\w+)_[0-9a-f]{8}\.log")
LINE = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d - (\w+) - ([\w.]+) - (.*)")

logger = logging.getLogger("hibayes.test")


def rich_display():
    return ModellingDisplay()


def textual_display():
    return TextualDisplay(app=MagicMock())


DISPLAYS = pytest.mark.parametrize("make_display", [rich_display, textual_display])


class OldDisplay(ModellingDisplay):
    """A display written before `update_logs` took a logging level."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def update_logs(self, log_entry):
        self.seen.append(log_entry)


def make_state() -> AnalysisState:
    state = AnalysisState(data=pd.DataFrame({"score": [0.1, 0.9]}))
    state.add_log("stage entry", stage="load")
    return state


def run_process(display) -> AnalysisState:
    """A programmatic pipeline call (with nothing to compute)."""
    config = MagicMock(enabled_processors=[])
    return process_data(config, display, data=pd.DataFrame({"score": [0.1, 0.9]}))


def exploding_processor(state, display):
    raise RuntimeError("sampler exploded")


@pytest.fixture
def session_log_dir(tmp_path, monkeypatch) -> Path:
    """The directory programmatic runs log to (it is not created yet)."""
    log_dir = tmp_path / "user-logs"
    monkeypatch.setenv("HIBAYES_LOG_DIR", str(log_dir))
    return log_dir


@pytest.fixture
def mocked_registry(monkeypatch):
    """Let mocked processors, checkers and communicators have a name."""
    monkeypatch.setattr(
        "hibayes.analysis.registry_info", lambda fn: SimpleNamespace(name="mocked")
    )


class TestCli:
    """The five CLI commands."""

    @pytest.mark.parametrize(
        "module, command, needs_state",
        [
            ("full", "full", False),
            ("load", "load", False),
            ("process", "process", True),
            ("model", "model", True),
            ("communicate", "comm", True),
        ],
    )
    def test_cli_invocations_create_unique_logs(
        self, tmp_path, monkeypatch, module, command, needs_state
    ):
        cli = importlib.import_module(f"hibayes.cli.{module}")
        config = tmp_path / "config.yaml"
        config.write_text("platform:\n  device_type: cpu\n")
        out = tmp_path / "out"
        argv = ["hibayes", "--config", str(config), "--out", str(out), "--no-tui"]
        if needs_state:
            argv += ["--analysis-state", str(tmp_path)]
        monkeypatch.setattr(sys, "argv", argv)
        monkeypatch.setattr(
            cli, f"run_{module}", lambda args: logger.info("running pipeline")
        )

        cli.main()
        cli.main()

        logs = sorted((out / "logs").iterdir())
        assert len(logs) == 2
        for log in logs:
            assert LOG_NAME.fullmatch(log.name).group(1) == command
            text = log.read_text()
            # logged before any display exists, during platform setup
            assert "hibayes.cli - Platform setup: device_type=cpu" in text
            assert text.count("running pipeline") == 1
        assert file_log_handlers() == []

    @pytest.mark.parametrize(
        "module", ["full", "load", "process", "model", "communicate"]
    )
    def test_cli_missing_config_creates_nothing(
        self, tmp_path, monkeypatch, capsys, module
    ):
        cli = importlib.import_module(f"hibayes.cli.{module}")
        out = tmp_path / "out"
        argv = ["hibayes", "--config", str(tmp_path / "typo.yaml"), "--out", str(out)]
        if module not in ("full", "load"):
            argv += ["--analysis-state", str(tmp_path)]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exit_info:
            cli.main()
        assert exit_info.value.code == 2
        assert "config file not found" in capsys.readouterr().err
        assert not out.exists()


class TestFileLogging:
    """The `file_logging` context manager itself."""

    @DISPLAYS
    def test_records_and_display_messages_persist_immediately(
        self, tmp_path, make_display
    ):
        with file_logging(tmp_path, "test") as log_file:
            logger.info("before display")
            assert "before display" in log_file.read_text()

            display = make_display()
            display.update_logs("direct message")
            logger.info("python record")

            lines = [
                LINE.fullmatch(line).groups()
                for line in log_file.read_text().splitlines()
            ]
            assert lines == [
                ("INFO", "hibayes.test", "before display"),
                ("INFO", "hibayes", "direct message"),
                ("INFO", "hibayes.test", "python record"),
            ]
            assert any("direct message" in entry for entry in display.get_all_logs())

    def test_handler_cleanup_and_restore(self, tmp_path):
        root = logging.getLogger()
        root.setLevel(logging.WARNING)
        handlers = root.handlers[:]
        with file_logging(tmp_path, "test"):
            (handler,) = file_log_handlers()
            assert handler in root.handlers
            assert root.level == logging.INFO
        assert root.handlers == handlers
        assert root.level == logging.WARNING
        assert file_log_handlers() == []
        assert handler.stream is None  # closed

    def test_command_is_sanitised_in_file_name(self, tmp_path):
        with file_logging(tmp_path, "exp/run 1") as log_file:
            pass
        assert log_file.parent == tmp_path / "logs"
        assert "_exp-run-1_" in log_file.name

    def test_nested_file_logging_keeps_outer_file(self, tmp_path):
        with file_logging(tmp_path / "outer", "outer") as outer:
            with file_logging(tmp_path / "inner", "inner") as inner:
                display = rich_display()
                with display.capture_logs():
                    logger.info("captured record")
                display.update_logs("direct message")
            logger.info("after inner")
        for text in (outer.read_text(), inner.read_text()):
            assert text.count("captured record") == 1
            assert text.count("direct message") == 1
        assert "after inner" in outer.read_text()
        assert "after inner" not in inner.read_text()
        assert file_log_handlers() == []

    def test_nested_context_does_not_pin_the_outer_file_handler(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("HIBAYES_PY_LOGGER_LEVEL", "notset")
        logging.getLogger().setLevel(logging.WARNING)
        with file_logging(tmp_path / "outer", "outer") as outer:
            with file_logging(tmp_path / "inner", "inner"):
                logger.debug("low-level record")
        assert "low-level record" in outer.read_text()

    def test_log_survives_abrupt_termination(self, tmp_path):
        code = (
            "import logging, os, sys\n"
            "from hibayes.utils import file_logging\n"
            "with file_logging(sys.argv[1], 'crash'):\n"
            "    logging.getLogger('hibayes.fit').info('before crash')\n"
            "    os._exit(137)\n"
        )
        src = Path(__file__).parents[1] / "src"
        result = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path)],
            env={
                **{k: v for k, v in os.environ.items() if "HIBAYES_PY_LOGGER" not in k},
                "PYTHONPATH": str(src),
            },
        )
        assert result.returncode == 137
        (log_file,) = (tmp_path / "logs").iterdir()
        assert "INFO - hibayes.fit - before crash" in log_file.read_text()


class TestSettings:
    """The HIBAYES_* environment variables."""

    def test_env_file_override_appends(self, tmp_path, monkeypatch):
        log_file = tmp_path / "custom" / "my.log"
        log_file.parent.mkdir()
        log_file.write_text("existing\n")
        monkeypatch.setenv("HIBAYES_PY_LOGGER_FILE", str(log_file))
        with file_logging(tmp_path / "out", "test") as path:
            logger.info("appended")
        assert path == log_file
        assert not (tmp_path / "out").exists()
        assert log_file.read_text().startswith("existing\n")
        assert "appended" in log_file.read_text()

    def test_env_file_expands_user(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("HIBAYES_PY_LOGGER_FILE", "~/hb.log")
        with file_logging(tmp_path / "out", "test") as log_file:
            pass
        assert log_file == tmp_path / "hb.log"
        assert log_file.exists()

    @pytest.mark.parametrize(
        "level, expected",
        [("debug", ["DEBUG", "INFO", "WARNING"]), ("WARNING", ["WARNING"])],
    )
    def test_env_level_is_independent_of_display(
        self, tmp_path, monkeypatch, level, expected
    ):
        monkeypatch.setenv("HIBAYES_PY_LOGGER_LEVEL", level)
        with file_logging(tmp_path, "test") as log_file:
            display = rich_display()  # display level stays at INFO
            with display.capture_logs():
                logger.debug("d")
                logger.info("i")
                logger.warning("w")
            assert [
                LINE.fullmatch(line).group(1)
                for line in log_file.read_text().splitlines()
            ] == expected
            shown = display.get_all_logs()
            assert not any("DEBUG" in entry for entry in shown)
            assert any("INFO" in entry for entry in shown)

    def test_invalid_env_level(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HIBAYES_PY_LOGGER_LEVEL", "nonsense")
        with pytest.raises(ValueError, match="HIBAYES_PY_LOGGER_LEVEL"), file_logging(
            tmp_path / "out", "test"
        ):
            pass
        assert not (tmp_path / "out").exists()

    @DISPLAYS
    def test_file_level_filters_everything(self, tmp_path, monkeypatch, make_display):
        monkeypatch.setenv("HIBAYES_PY_LOGGER_LEVEL", "warning")
        with file_logging(tmp_path, "test") as log_file:
            display = make_display()
            with display.capture_logs():
                logger.info("info record")
                logging.getLogger("numpyro.infer").warning("numpyro warning")
            display.update_logs("info message")
            display.update_logs("Checker x returned: fail", logging.WARNING)
            state = make_state()  # an INFO entry
            state.logs["process"] = display.get_all_logs()
            state.save(tmp_path)
            text = log_file.read_text()
        assert "info record" not in text
        assert "info message" not in text
        assert "stage entry" not in text
        assert "WARNING - hibayes - Checker x returned: fail" in text
        assert text.count("numpyro warning") == 1
        # the display still shows them all
        assert any("info message" in entry for entry in display.get_all_logs())

    def test_non_propagating_captured_logger_respects_file_level(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("HIBAYES_PY_LOGGER_LEVEL", "warning")
        quiet = logging.getLogger("numpyro")
        quiet.propagate = False
        try:
            with file_logging(tmp_path, "test") as log_file:
                with rich_display().capture_logs():
                    quiet.info("below the level")
                    quiet.warning("at the level")
                text = log_file.read_text()
        finally:
            quiet.propagate = True
        assert "below the level" not in text
        assert text.count("at the level") == 1

    def test_txt_format_writes_stage_logs_instead_of_log_file(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("HIBAYES_LOG_FORMAT", "txt")
        with file_logging(tmp_path, "test") as log_file:
            logger.info("not written anywhere")
            make_state().save(tmp_path)
        assert log_file is None
        assert file_log_handlers() == []
        assert [p.name for p in (tmp_path / "logs").iterdir()] == ["logs_load.txt"]
        assert (tmp_path / "logs" / "logs_load.txt").read_text() == "stage entry\n"

    def test_txt_format_ignores_explicit_log_file(self, tmp_path, monkeypatch, caplog):
        log_file = tmp_path / "hb.log"
        monkeypatch.setenv("HIBAYES_LOG_FORMAT", "txt")
        monkeypatch.setenv("HIBAYES_PY_LOGGER_FILE", str(log_file))
        with file_logging(tmp_path, "test") as path:
            make_state().save(tmp_path)
        assert path is None
        assert not log_file.exists()
        assert [p.name for p in (tmp_path / "logs").iterdir()] == ["logs_load.txt"]
        assert any(
            "Ignoring HIBAYES_PY_LOGGER_FILE" in r.message for r in caplog.records
        )

    def test_ignored_log_file_warning_is_given_once(
        self, tmp_path, monkeypatch, caplog
    ):
        monkeypatch.setenv("HIBAYES_LOG_FORMAT", "txt")
        monkeypatch.setenv("HIBAYES_PY_LOGGER_FILE", str(tmp_path / "hb.log"))
        with file_logging(tmp_path, "test"):  # as a CLI does ...
            run_process(rich_display())  # ... before running the pipeline
        warnings = [
            r for r in caplog.records if "Ignoring HIBAYES_PY_LOGGER_FILE" in r.message
        ]
        assert len(warnings) == 1

    def test_invalid_log_format(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HIBAYES_LOG_FORMAT", "json")
        with pytest.raises(ValueError, match="HIBAYES_LOG_FORMAT"), file_logging(
            tmp_path, "test"
        ):
            pass

    def test_invalid_setting_is_checked_again_on_the_next_call(
        self, monkeypatch, session_log_dir
    ):
        monkeypatch.setenv("HIBAYES_PY_LOGGER_LEVEL", "nonsense")
        with pytest.raises(ValueError, match="HIBAYES_PY_LOGGER_LEVEL"):
            ensure_file_logging()
        with pytest.raises(ValueError, match="HIBAYES_PY_LOGGER_LEVEL"):
            ensure_file_logging()  # not silently skipped
        monkeypatch.setenv("HIBAYES_PY_LOGGER_LEVEL", "info")
        ensure_file_logging()
        assert len(list(session_log_dir.iterdir())) == 1


class TestDisplays:
    """Integration with the Rich and Textual displays."""

    @DISPLAYS
    def test_capture_logs_keeps_file_handler_without_duplicates(
        self, tmp_path, make_display
    ):
        root = logging.getLogger()
        other = logging.NullHandler()
        root.addHandler(other)
        with file_logging(tmp_path, "test") as log_file:
            display = make_display()
            before = root.handlers[:]
            with display.capture_logs():
                assert file_log_handlers()[0] in root.handlers
                assert other not in root.handlers
                # propagates through the captured `numpyro` logger and the root logger
                logging.getLogger("numpyro.infer").info("propagated record")
                display.update_logs("direct message")
            assert set(root.handlers) == set(before)

            text = log_file.read_text()
            assert text.count("propagated record") == 1
            assert text.count("direct message") == 1
            # in-memory history / display behaviour is retained
            logs = display.get_all_logs()
            assert any("propagated record" in entry for entry in logs)
            assert any("direct message" in entry for entry in logs)

    def test_textual_persists_before_and_independently_of_ui(self, tmp_path):
        with file_logging(tmp_path, "test") as log_file:
            app = MagicMock()

            def dispatch(*args):
                assert "direct message" in log_file.read_text()
                raise RuntimeError("app is not running")

            app.call_from_thread.side_effect = dispatch
            TextualDisplay(app=app).update_logs("direct message")
            app.call_from_thread.assert_called()

    @DISPLAYS
    def test_direct_message_with_a_level_shows_it(self, tmp_path, make_display):
        with file_logging(tmp_path, "test") as log_file:
            display = make_display()
            display.update_logs("Failed to configure GPU: no devices", logging.WARNING)
            display.update_logs("all fine")
            with display.capture_logs():
                logger.warning("captured warning")
            shown = display.get_all_logs()
            text = log_file.read_text()
        assert any("WARNING: Failed to configure GPU" in entry for entry in shown)
        assert not any("INFO: all fine" in entry for entry in shown)
        assert not any("WARNING: " in entry and "captured" in entry for entry in shown)
        # the file has the level once
        assert "WARNING - hibayes - Failed to configure GPU: no devices" in text
        assert "WARNING: " not in text

    def test_textual_bookkeeping_lines_stay_out_of_file(self, tmp_path):
        with file_logging(tmp_path, "test") as log_file:
            display = textual_display()
            display._display_log("[body content updated]")
            assert any("body content" in entry for entry in display.get_all_logs())
            assert log_file.read_text() == ""

    def test_display_callback_that_logs_does_not_duplicate(self, tmp_path):
        class ChattyDisplay(ModellingDisplay):
            def update_logs(self, log_entry, level=logging.INFO):
                if "nested" not in log_entry:
                    logger.info("nested record")  # re-enters the capture handler
                super().update_logs(log_entry, level)

        with file_logging(tmp_path, "test") as log_file:
            display = ChattyDisplay()
            with display.capture_logs():
                logger.info("outer record")
            text = log_file.read_text()
        assert text.count("outer record") == 1
        assert text.count("nested record") == 1

    def test_update_logs_override_sees_captured_records(self, tmp_path):
        seen = []

        class CustomDisplay(ModellingDisplay):
            def update_logs(self, log_entry, level=logging.INFO):
                seen.append(log_entry)
                super().update_logs(log_entry, level)

        with file_logging(tmp_path, "test") as log_file:
            display = CustomDisplay()
            with display.capture_logs():
                logger.info("captured record")
            assert any("captured record" in entry for entry in seen)
            assert log_file.read_text().count("captured record") == 1

    def test_captured_record_from_non_propagating_logger_is_persisted(self, tmp_path):
        quiet = logging.getLogger("numpyro")
        quiet.propagate = False
        try:
            with file_logging(tmp_path, "test") as log_file:
                display = rich_display()
                with display.capture_logs():
                    logging.getLogger("numpyro.infer").info("does not reach the root")
                    logger.info("reaches the root")
                assert any(
                    "does not reach" in entry for entry in display.get_all_logs()
                )
                text = log_file.read_text()
        finally:
            quiet.propagate = True
        assert text.count("numpyro.infer - does not reach the root") == 1
        assert text.count("reaches the root") == 1

    @DISPLAYS
    def test_display_messages_before_a_pipeline_call_are_logged(
        self, make_display, session_log_dir
    ):
        make_display().update_logs("Failed to configure GPU", logging.WARNING)
        (log_file,) = session_log_dir.iterdir()
        assert "WARNING - hibayes - Failed to configure GPU" in log_file.read_text()

    def test_display_with_one_argument_update_logs_still_captures(self, tmp_path):
        class OlderDisplay(OldDisplay):  # a new class, so not yet warned about
            def update_logs(self, log_entry):
                self.seen.append(log_entry)

        display = OlderDisplay()
        with file_logging(tmp_path, "test") as log_file:
            with display.capture_logs():
                logger.info("captured record")
            text = log_file.read_text()
        assert text.count("captured record") == 1
        assert any("captured record" in entry for entry in display.seen)
        # the deprecation warning is itself a captured record by then
        assert text.count("DeprecationWarning") == 1
        assert any("DeprecationWarning" in entry for entry in display.seen)

    def test_one_argument_update_logs_is_deprecated(self):
        class OlderDisplay(OldDisplay):  # a new class: the check is per class
            def update_logs(self, log_entry):
                self.seen.append(log_entry)

        display = OlderDisplay()
        with pytest.warns(DeprecationWarning, match="logging level") as warned:
            display_message(display, "first", logging.WARNING)
            display_message(display, "second", logging.WARNING)
        assert len(warned) == 1
        assert display.seen == ["first", "second"]

    @pytest.mark.usefixtures("mocked_registry")
    def test_one_argument_display_survives_messages_with_a_level(self, monkeypatch):
        display = OldDisplay()
        monkeypatch.setattr("hibayes.analysis._extract_check_details", lambda *a: {})
        state = MagicMock(is_fitted=True, model_name="m")
        checkers = MagicMock()
        checkers.get_checkers.return_value = [lambda s, display: (s, "fail")]
        model_checks(state, checkers, display)
        assert "Checker mocked for model m returned: fail" in display.seen

        platform = MagicMock(device_type="gpu", num_devices=0)  # fails, falls back
        configure_computation_platform(platform, display)
        assert any("Failed to configure GPU" in entry for entry in display.seen)


class TestRootLogger:
    """Effects on the root logger, the console and Python warnings."""

    def test_level_set_by_init_logger_outlives_file_logging(self, tmp_path):
        root = logging.getLogger()
        root.setLevel(logging.WARNING)
        with file_logging(tmp_path, "test"):
            rich_display()  # calls init_logger(), as importing hibayes modules does
        assert root.level == logging.INFO

    def test_init_logger_handler_keeps_requested_level(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HIBAYES_PY_LOGGER_LEVEL", "debug")
        records = []
        handler = logging.Handler()
        handler.emit = records.append
        with file_logging(tmp_path, "test") as log_file:
            init_logger(logging.WARNING, handler=handler)
            logger.debug("d")
            logger.warning("w")
            assert "hibayes.test - d" in log_file.read_text()
        assert [r.getMessage() for r in records] == ["w"]

    def test_init_logger_quietens_existing_handlers_while_logging(self, tmp_path):
        root = logging.getLogger()
        root.handlers.clear()
        root.setLevel(logging.INFO)
        records = []
        console = logging.Handler()  # e.g. from basicConfig(level=logging.INFO)
        console.emit = records.append
        root.addHandler(console)
        with file_logging(tmp_path, "test") as log_file:
            init_logger(logging.WARNING)
            logger.info("i")
            logger.warning("w")
            assert "hibayes.test - i" in log_file.read_text()  # the file still wants it
        assert [r.getMessage() for r in records] == ["w"]
        assert console.level == logging.NOTSET
        assert root.level == logging.WARNING

    def test_existing_handlers_do_not_get_noisier(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HIBAYES_PY_LOGGER_LEVEL", "debug")
        root = logging.getLogger()
        root.handlers.clear()
        root.setLevel(logging.WARNING)
        records = []
        console = logging.Handler()  # no level of its own, like basicConfig's handler
        console.emit = records.append
        root.addHandler(console)
        with file_logging(tmp_path, "test") as log_file:
            logger.info("i")
            logger.warning("w")
            assert "hibayes.test - i" in log_file.read_text()
            assert [r.getMessage() for r in records] == ["w"]
            rich_display()  # init_logger(): INFO is now what was asked for
            logger.debug("d")
            logger.info("i2")
            assert [r.getMessage() for r in records] == ["w", "i2"]
        assert console.level == logging.NOTSET
        assert root.level == logging.INFO

    def test_warnings_still_reach_stderr_without_other_handlers(self, tmp_path, capsys):
        root = logging.getLogger()
        root.handlers.clear()
        with file_logging(tmp_path, "test") as log_file:
            logger.warning("falling back to CPU")
            logger.info("quiet")
        err = capsys.readouterr().err
        assert "falling back to CPU" in err
        assert "quiet" not in err
        assert log_file.read_text().count("falling back to CPU") == 1
        assert root.handlers == []

    def test_console_fallback_defers_to_other_handlers(self, tmp_path, capsys):
        root = logging.getLogger()
        root.handlers.clear()
        own = logging.getLogger("thirdparty")
        stream = logging.StreamHandler()  # stderr; logger still propagates
        own.addHandler(stream)
        try:
            with file_logging(tmp_path, "test") as log_file:
                own.warning("printed once")
        finally:
            own.removeHandler(stream)
        assert capsys.readouterr().err.count("printed once") == 1
        assert log_file.read_text().count("printed once") == 1

    def test_console_fallback_prints_what_other_handlers_reject(self, tmp_path, capsys):
        root = logging.getLogger()
        root.handlers.clear()
        errors_only = logging.Handler(logging.ERROR)
        errors_only.emit = lambda record: None
        root.addHandler(errors_only)
        with file_logging(tmp_path, "test"):
            warnings.warn("still visible", UserWarning)
            logger.error("taken by the other handler")
        err = capsys.readouterr().err
        assert "still visible" in err
        assert "taken by the other handler" not in err

    def test_failure_is_not_echoed_to_stderr(self, tmp_path, capsys):
        logging.getLogger().handlers.clear()
        with pytest.raises(ZeroDivisionError), file_logging(tmp_path, "test"):
            raise ZeroDivisionError
        assert capsys.readouterr().err == ""

    def test_python_warnings_are_captured(self, tmp_path, capsys):
        logging.getLogger().handlers.clear()
        with file_logging(tmp_path, "test") as log_file:
            warnings.warn("careful now", UserWarning)
            assert "careful now" in capsys.readouterr().err  # and still on stderr
            display = rich_display()
            with display.capture_logs():
                warnings.warn("shown in the display", UserWarning)
            text = log_file.read_text()
        assert "WARNING - py.warnings - " in text
        assert "UserWarning: careful now" in text
        assert any("shown in the display" in entry for entry in display.get_all_logs())
        with pytest.warns(UserWarning):  # back with the warnings module
            warnings.warn("after", UserWarning)
        assert "after" not in log_file.read_text()

    def test_warnings_capture_enabled_by_the_application_is_kept(self, tmp_path):
        logging.captureWarnings(True)
        try:
            with file_logging(tmp_path, "test"):
                pass
            assert warnings.showwarning is not warnings._showwarning_orig
        finally:
            logging.captureWarnings(False)
        assert warnings.showwarning is warnings._showwarning_orig


class TestFailures:
    """Exceptions and interruptions leaving a logged context."""

    def test_exception_traceback_is_persisted_and_reraised(self, tmp_path):
        with pytest.raises(ZeroDivisionError), file_logging(
            tmp_path, "test"
        ) as log_file:
            raise ZeroDivisionError
        text = log_file.read_text()
        assert "ERROR - hibayes - hibayes-test failed" in text
        assert "Traceback (most recent call last)" in text
        assert "ZeroDivisionError" in text

    def test_exception_across_nested_contexts_is_logged_once(self, tmp_path):
        with pytest.raises(ZeroDivisionError), file_logging(
            tmp_path / "outer", "outer"
        ) as outer:
            with file_logging(tmp_path / "inner", "inner") as inner:
                raise ZeroDivisionError
        assert outer.read_text().count("Traceback (most recent call last)") == 1
        assert inner.read_text().count("Traceback (most recent call last)") == 1

    @pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(2)])
    def test_interruption_is_recorded(self, tmp_path, exc):
        with pytest.raises(type(exc)), file_logging(tmp_path, "test") as log_file:
            raise exc
        name = type(exc).__name__
        assert f"hibayes-test interrupted ({name})" in log_file.read_text()

    @pytest.mark.parametrize("code", [0, None])
    def test_clean_exit_is_not_reported_as_interrupted(self, tmp_path, code):
        with pytest.raises(SystemExit), file_logging(tmp_path, "test") as log_file:
            sys.exit(code)
        assert log_file.read_text() == ""

    def test_textual_worker_exception_is_persisted(self, tmp_path):
        def pipeline(args, display):
            raise RuntimeError("fit exploded")

        app = HiBayesApp()
        app._pipeline_fn = pipeline
        with file_logging(tmp_path, "test") as log_file:
            with pytest.raises(RuntimeError):
                asyncio.run(app._run_pipeline())
            text = log_file.read_text()
        assert "Traceback (most recent call last)" in text
        assert "RuntimeError: fit exploded" in text

    @pytest.mark.usefixtures("mocked_registry")
    def test_programmatic_failure_is_in_the_session_log(self, session_log_dir):
        config = MagicMock(enabled_processors=[exploding_processor])
        with pytest.raises(RuntimeError):
            process_data(config, textual_display(), data=pd.DataFrame({"score": [0.1]}))
        (log_file,) = session_log_dir.iterdir()
        text = log_file.read_text()
        assert "ERROR - hibayes - process_data() failed" in text
        assert text.count("RuntimeError: sampler exploded") == 1

    @pytest.mark.usefixtures("mocked_registry")
    def test_stage_failure_is_logged_once_inside_file_logging(self, tmp_path):
        config = MagicMock(enabled_processors=[exploding_processor])
        with pytest.raises(RuntimeError), file_logging(tmp_path, "test") as log_file:
            process_data(config, textual_display(), data=pd.DataFrame({"score": [0.1]}))
        assert log_file.read_text().count("Traceback (most recent call last)") == 1


class TestSessionLog:
    """The per-process log of programmatic runs."""

    @DISPLAYS
    def test_programmatic_run_logs_to_session_file(
        self, tmp_path, make_display, session_log_dir
    ):
        root_level = logging.getLogger().level

        state = run_process(make_display())
        logger.info("after the stage")  # the log stays open for the process
        run_process(make_display())  # ... and is reused, not reopened

        (log_file,) = session_log_dir.iterdir()
        assert LOG_NAME.fullmatch(log_file.name).group(1) == "session"
        text = log_file.read_text()
        assert text.count("hibayes - Enabled processors: []") == 2
        assert "hibayes.test - after the stage" in text

        # save() puts a copy next to the results, and no stage files
        out = tmp_path / "results"
        state.save(out)
        (copy,) = (out / "logs").iterdir()
        assert copy.name == log_file.name
        assert copy.read_text() == log_file.read_text()
        assert logging.getLogger().level <= root_level

        # later saves bring the copy up to date with what was logged since
        logger.info("logged after the first save")
        state.save(out, incremental=True)
        assert copy.read_text() == log_file.read_text()
        assert copy.read_text().count("logged after the first save") == 1

    def test_programmatic_run_inside_file_logging_uses_that_log(
        self, tmp_path, session_log_dir
    ):
        with file_logging(tmp_path, "test") as log_file:
            run_process(rich_display()).save(tmp_path)
        assert not session_log_dir.exists()
        assert "Enabled processors: []" in log_file.read_text()
        assert [p.name for p in (tmp_path / "logs").iterdir()] == [log_file.name]

    def test_programmatic_run_continues_without_writable_log_dir(
        self, tmp_path, monkeypatch, caplog
    ):
        blocker = tmp_path / "not-a-directory"
        blocker.touch()
        monkeypatch.setenv("HIBAYES_LOG_DIR", str(blocker / "logs"))

        state = run_process(rich_display())
        run_process(rich_display())

        assert state.processed_data is not None or state.data is not None
        warnings = [
            r for r in caplog.records if "Could not open a log file" in r.message
        ]
        assert len(warnings) == 1  # warned once, not on every call
        assert file_log_handlers() == []

    def test_session_and_nested_context_share_an_explicit_log_file(
        self, tmp_path, monkeypatch
    ):
        log_file = tmp_path / "hb.log"
        monkeypatch.setenv("HIBAYES_PY_LOGGER_FILE", str(log_file))
        run_process(rich_display())  # opens the session log, at the explicit path
        with pytest.raises(ZeroDivisionError), file_logging(
            tmp_path / "out", "nested"
        ) as path:
            assert path == log_file
            assert len(file_log_handlers()) == 1
            logger.info("only once")
            raise ZeroDivisionError
        logger.info("still logging")
        text = log_file.read_text()
        assert text.count("only once") == 1
        assert text.count("hibayes-nested failed") == 1
        assert text.count("still logging") == 1

    def test_add_log_starts_the_session_log(self, session_log_dir):
        state = make_state()
        state.add_log("something odd", stage="process", level=logging.WARNING)
        (log_file,) = session_log_dir.iterdir()
        text = log_file.read_text()
        assert "INFO - hibayes - [load] stage entry" in text
        assert "WARNING - hibayes - [process] something odd" in text

    def test_session_log_is_opened_once_across_threads(self, session_log_dir):
        barrier = threading.Barrier(8)

        def start():
            barrier.wait()
            ensure_file_logging()

        threads = [threading.Thread(target=start) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(file_log_handlers()) == 1
        assert len(list(session_log_dir.iterdir())) == 1

    def test_session_logs_are_rotated(self, tmp_path, monkeypatch):
        log_dir = tmp_path / "user-logs"
        log_dir.mkdir()
        monkeypatch.setenv("HIBAYES_LOG_DIR", str(log_dir))
        other = log_dir / "notes.txt"
        other.write_text("not ours")
        for day in range(10, 10 + SESSION_LOG_KEEP + 2):
            old = log_dir / f"2020-01-{day}T00-00-00_session_0000000{day % 10}.log"
            old.touch()
            os.utime(old, (day, day))  # by time last written, not by name
        still_written = log_dir / "2020-01-10T00-00-00_session_00000000.log"
        os.utime(still_written)

        ensure_file_logging()
        (handler,) = file_log_handlers()
        close_session_log()

        logs = sorted(p.name for p in log_dir.glob("*.log"))
        assert len(logs) == SESSION_LOG_KEEP
        # the three least recently written were removed
        assert logs[:2] == [
            still_written.name,
            "2020-01-14T00-00-00_session_00000004.log",
        ]
        assert Path(handler.baseFilename).name == logs[-1]
        assert other.exists()
        assert file_log_handlers() == []


class TestAnalysisStateSave:
    """`AnalysisState.save()` and the log files."""

    def test_save_keeps_invocation_log_and_writes_no_stage_logs(self, tmp_path):
        with file_logging(tmp_path, "test") as log_file:
            logger.info("before save")
            state = make_state()
            state.save(tmp_path)
            state.save(tmp_path, incremental=True)
            assert state.logs["load"] == ["stage entry"]  # in-memory API retained
        assert [p.name for p in (tmp_path / "logs").iterdir()] == [log_file.name]
        assert "before save" in log_file.read_text()
        # add_log() entries are not lost: they go to the invocation log instead
        assert log_file.read_text().count("hibayes - [load] stage entry") == 1

    def test_save_leaves_the_open_log_untouched(self, tmp_path):
        with file_logging(tmp_path, "test") as log_file:
            state = make_state()
            state.logs["process"] = ["set directly"]
            before = log_file.read_bytes()
            state.save(tmp_path)
            assert log_file.read_bytes() == before
        assert [p.name for p in (tmp_path / "logs").iterdir()] == [log_file.name]

    def test_save_writes_nothing_next_to_a_log_file_elsewhere(
        self, tmp_path, monkeypatch
    ):
        elsewhere = tmp_path / "elsewhere.log"
        monkeypatch.setenv("HIBAYES_PY_LOGGER_FILE", str(elsewhere))
        out = tmp_path / "out"
        with file_logging(out, "test"):
            make_state().save(out)
        assert not (out / "logs").exists()
        assert "[load] stage entry" in elsewhere.read_text()

    def test_save_keeps_results_when_logs_cannot_be_saved(
        self, tmp_path, monkeypatch, caplog
    ):
        def fail(directory):
            raise PermissionError("quota exceeded")

        monkeypatch.setattr("hibayes.analysis_state.copy_session_log", fail)
        make_state().save(tmp_path)
        assert (tmp_path / "data.parquet").exists()
        assert (tmp_path / "models").is_dir()  # written before the logs
        assert any("Could not save the logs" in r.message for r in caplog.records)

    def test_save_keeps_results_with_an_invalid_log_format(self, tmp_path, monkeypatch):
        state = make_state()
        monkeypatch.setenv("HIBAYES_LOG_FORMAT", "json")
        state.save(tmp_path)  # rejected when a log file is opened, not here
        assert (tmp_path / "models").is_dir()
        assert not (tmp_path / "logs" / "logs_load.txt").exists()

    @pytest.mark.parametrize("frequent_save", [True, False])
    @pytest.mark.usefixtures("mocked_registry")
    def test_persistence_is_independent_of_frequent_save(self, tmp_path, frequent_save):
        seen = {}

        def communicator(state, display):
            logger.info("communicating")
            # already on disk while the stage is still running, before any save
            seen["text"] = seen["log_file"].read_text()
            return state, "pass"

        config = MagicMock(enabled_communicators=[communicator], style=None)
        with file_logging(tmp_path, "test") as log_file:
            seen["log_file"] = log_file
            communicate(
                make_state(),
                config,
                display=textual_display(),
                out=tmp_path,
                frequent_save=frequent_save,
            )
        assert "Enabled communicators: ['mocked']" in seen["text"]
        assert "hibayes.test - communicating" in seen["text"]
        assert "Communicators mocked returned: pass" in log_file.read_text()
        assert [p.name for p in (tmp_path / "logs").iterdir()] == [log_file.name]
        assert (tmp_path / "data.parquet").exists() == frequent_save


class TestModelLogFile:
    """Each saved model records the log file of the run which fitted it."""

    @staticmethod
    def model_state() -> ModelAnalysisState:
        config = ModelConfig.from_dict(
            {"fit": {"samples": 8, "warmup": 8, "chains": 1, "progress_bar": False}}
        )
        features = {
            "num_group": 3,
            "group_index": jnp.arange(12) % 3,
            "n_total": jnp.full(12, 10),
            "obs": jnp.arange(12) % 10,
        }
        return ModelAnalysisState(
            model=two_level_group_binomial(),
            model_config=config,
            platform_config=PlatformConfig(chain_method="sequential"),
            features=features,
        )

    def test_active_log_file(self, tmp_path, monkeypatch):
        assert active_log_file() is None
        with file_logging(tmp_path, "model") as log_file:
            assert active_log_file() == log_file.name
        # a log the user put elsewhere is given with its path
        monkeypatch.setenv("HIBAYES_PY_LOGGER_FILE", str(tmp_path / "hb.log"))
        with file_logging(tmp_path, "model"):
            assert active_log_file() == str(tmp_path / "hb.log")
        assert active_log_file() is None

    def test_fit_log_is_recorded_and_kept_by_later_runs(self, tmp_path):
        model_dir = tmp_path / "models" / "m"
        state = self.model_state()
        assert state.log_file is None
        with file_logging(tmp_path, "model") as fit_log:
            fit(state)
            state.save(model_dir)
            assert (
                f"Saved model {state.model_name} to {model_dir}" in fit_log.read_text()
            )
        assert state.log_file == fit_log.name
        metadata = json.loads((model_dir / "metadata.json").read_text())
        assert metadata == {
            "is_fitted": True,
            "log_file": fit_log.name,
            "story": state.story,
        }

        # e.g. hibayes-comm: loads and saves the model, but did not fit it
        with file_logging(tmp_path, "comm") as later_log:
            loaded = ModelAnalysisState.load(model_dir)
            loaded.save(model_dir)
            loaded.save(model_dir, incremental=True)  # nothing new: not logged
            assert later_log.read_text().count("Saved model") == 1
        assert loaded.log_file == fit_log.name
        metadata = json.loads((model_dir / "metadata.json").read_text())
        assert metadata["log_file"] == fit_log.name

        # a refit in a later run replaces it
        with file_logging(tmp_path, "model") as refit_log:
            fit(loaded)
            loaded.save(model_dir)
        metadata = json.loads((model_dir / "metadata.json").read_text())
        assert metadata["log_file"] == refit_log.name != fit_log.name

    def test_model_saved_before_this_feature_loads(self, tmp_path):
        state = self.model_state()
        state.save(tmp_path)
        (tmp_path / "metadata.json").write_text('{"is_fitted": false}')
        assert ModelAnalysisState.load(tmp_path).log_file is None
