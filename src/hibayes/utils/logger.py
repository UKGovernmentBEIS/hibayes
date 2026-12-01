"""Logging for HiBayES, including the persistent log file of each run.

Every run writes one log file, flushed record by record so that it survives a
crash: a CLI command to `<out>/logs/` (`file_logging`), a programmatic run to a
per-user directory (`ensure_file_logging`).

What goes into the file, each subject to the file log level:

- Python logging records. The file handler sits on the root logger, so this
  covers HiBayES, its libraries and custom components.
- Python warnings. `logging.captureWarnings` is switched on while a log file is
  open, so warnings become records of the `py.warnings` logger: they go to the
  file and to the display's log panel while it captures logs, and to stderr
  otherwise. The application's own setting is restored when the last file closes.
- Messages sent straight to a display or to `AnalysisState.add_log`
  (`log_to_file`).

What does not:

- Records below the level a library sets on its own logger; that level is left
  alone.
- Records of a logger with `propagate=False`, unless it is one of the loggers a
  display captures (see `hibayes.ui.logger.capture_logs`).
- `print()` output and native stderr output (e.g. XLA messages from JAX), which
  are not logging records.
"""

import atexit
import contextlib
import functools
import logging
import os
import re
import shutil
import sys
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import ParamSpec, TypeVar

import platformdirs

FILE_LOG_FORMAT = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
FILE_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
SESSION_LOG_KEEP = 10  # session logs kept in the per-user log directory

P = ParamSpec("P")
R = TypeVar("R")

logger = logging.getLogger("hibayes")


class _FileLoggingState:
    """The state of persistent file logging. Changes are made holding `lock`."""

    def __init__(self) -> None:
        # re-entrant: opening a log may log a warning, which a display sends
        # straight back to `ensure_file_logging`
        self.lock = threading.RLock()
        # per thread: `forwarded` (see `forwarded_records`) and
        # `logged_exception` (see `log_failure`)
        self.local = threading.local()
        # file handlers of the active `file_logging` contexts (innermost last)
        self.file_handlers: list[logging.FileHandler] = []
        # the root level asked for independently of file logging, restored
        # when it ends
        self.base_level: int = logging.WARNING
        # root handlers without a level of their own, held to `base_level`
        self.pinned_handlers: list[logging.Handler] = []
        # whether the application had `logging.captureWarnings` on before us
        self.warnings_captured = False
        # the process-wide log started by `ensure_file_logging`; its path if
        # it is in the default location rather than one the user chose; and
        # how much of it `copy_session_log` has copied where
        self.session: contextlib.AbstractContextManager | None = None
        self.session_path: Path | None = None
        self.session_copied: dict[Path, int] = {}
        self.warned: set[str] = set()

    def reset(self) -> None:
        """Close the session log and forget what it warned about. Logs opened
        with `file_logging` are closed by their own context."""
        with self.lock:
            session, self.session, self.session_path = self.session, None, None
            self.session_copied.clear()
            self.warned.clear()
            if session is not None:
                session.__exit__(None, None, None)


_state = _FileLoggingState()


def init_logger(
    log_level: int = logging.INFO, handler: logging.Handler | None = None
) -> logging.Logger:
    """
    Initialise the logger for the application. Can be run as many times as needed.

    Args:
        log_level (int): The logging level. Default is logging.INFO.
        handler (logging.Handler | None): A custom logging handler e.g the rich handles, see ui

    """
    root = logging.getLogger()
    with _state.lock:
        # don't filter out records the persistent log file wants
        if _state.file_handlers:
            _state.base_level = log_level
            # the root level may stay below the one asked for, so hold the
            # handlers which rely on it to that level instead
            _pin_handlers([*root.handlers, *([handler] if handler else [])])
            for pinned in _state.pinned_handlers:
                pinned.setLevel(log_level)
            log_level = _root_level()

        # set the global logger
        root.setLevel(log_level)
        if handler:
            root.addHandler(handler)

    return root


def _warn_once(message: str) -> None:
    if message not in _state.warned:
        _state.warned.add(message)
        logger.warning(message)


def _pin_handlers(handlers: Iterable[logging.Handler]) -> None:
    """Hold handlers without a level of their own to `base_level`, the root
    level they would otherwise get, until file logging ends."""
    for handler in handlers:
        if handler.level == logging.NOTSET and handler not in _state.file_handlers:
            handler.setLevel(_state.base_level)
            _state.pinned_handlers.append(handler)


def _root_level() -> int:
    """The root logger level needed for `base_level` and every open log file."""
    return min([_state.base_level, *(h.level for h in _state.file_handlers)])


def file_log_handlers() -> list[logging.FileHandler]:
    """The active persistent file handlers (empty if file logging is not enabled)."""
    return list(_state.file_handlers)


def active_log_file() -> str | None:
    """How to find the log file currently being written, to record with results:
    its name (it is, or `AnalysisState.save()` copies it, in the `logs/` folder
    of the output directory), or its full path if `HIBAYES_PY_LOGGER_FILE` put
    it elsewhere. None if no log file is open."""
    file_handlers = tuple(_state.file_handlers)
    if not file_handlers:
        return None
    path = Path(file_handlers[-1].baseFilename)
    env_path = os.environ.get("HIBAYES_PY_LOGGER_FILE")
    if env_path and Path(os.path.abspath(Path(env_path).expanduser())) == path:
        return str(path)
    return path.name


def stage_logs_requested() -> bool:
    """Whether the user asked for the per-stage `logs_<stage>.txt` files
    (`HIBAYES_LOG_FORMAT=txt`) instead of the persistent `.log` files."""
    return (os.environ.get("HIBAYES_LOG_FORMAT") or "").lower() == "txt"


def _handlers_reached(record: logging.LogRecord) -> Iterator[logging.Handler]:
    """The handlers `record` is passed to: those of its logger and of the
    loggers it propagates up through, as logging does."""
    current: logging.Logger | None = logging.getLogger(record.name)
    while current:
        yield from current.handlers
        current = current.parent if current.propagate else None


class _ConsoleFallback(logging.Handler):
    """Stand-in for Python's last-resort handler, which prints warnings to
    stderr when no handler is configured. The file handler would otherwise
    switch that off, so this prints exactly when no handler other than the
    persistent file handlers would take the record."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        others = (
            handler
            for handler in _handlers_reached(record)
            if handler is not self
            and handler not in _state.file_handlers
            # e.g. the one logging.captureWarnings() adds to "py.warnings"
            and not isinstance(handler, logging.NullHandler)
            and record.levelno >= handler.level
        )
        if next(others, None) is None and logging.lastResort:
            logging.lastResort.handle(record)


@contextlib.contextmanager
def forwarded_records(record: logging.LogRecord) -> Iterator[None]:
    """Mark display messages sent inside the context as the forwarded logging
    `record`. The file handlers normally receive that record themselves, so
    `log_to_file` only gives it to those that do not, to keep each event in the
    file exactly once."""
    previous = getattr(_state.local, "forwarded", None)
    _state.local.forwarded = record
    try:
        yield
    finally:
        _state.local.forwarded = previous


def is_forwarding() -> bool:
    """Whether the current display message is a forwarded logging record."""
    return getattr(_state.local, "forwarded", None) is not None


def log_to_file(message: str, level: int = logging.INFO) -> None:
    """Write a message which did not come through Python logging (e.g. a direct
    display message) to the persistent log file(s), subject to their level like
    any logging record. Starts the session log if no log file is open (see
    `ensure_file_logging`)."""
    ensure_file_logging()
    _write(message, level)


def _write(message: str, level: int, exc_info: bool = False) -> None:
    """`log_to_file`, for the log files which are open already."""
    file_handlers = tuple(_state.file_handlers)
    if not file_handlers:
        return
    forwarded = getattr(_state.local, "forwarded", None)
    if forwarded is not None:
        # logging delivers it: only help out a logger which does not propagate
        record, delivered = forwarded, set(_handlers_reached(forwarded))
    else:
        record = logging.makeLogRecord(
            {
                "name": "hibayes",
                "levelno": level,
                "levelname": logging.getLevelName(level),
                "msg": message,
                "exc_info": sys.exc_info() if exc_info else None,
            }
        )
        delivered = set()
    for handler in file_handlers:
        if handler not in delivered and record.levelno >= handler.level:
            handler.handle(record)


def ensure_file_logging() -> None:
    """Start a persistent log for this process unless one is already active.

    Called by the pipeline functions and by `log_to_file` so that programmatic
    runs get a live log too. As no output directory is known, the log goes to
    a per-user directory (`HIBAYES_LOG_DIR` to override), where the most
    recently written ones are kept, and stays open until the process exits.
    `AnalysisState.save()` copies it next to the results.

    This is best effort: if the directory cannot be written to (e.g. a
    read-only home directory), a warning is logged once and the run carries on
    without a log file. An invalid `HIBAYES_*` setting does raise.
    """
    if _state.file_handlers or _state.session is not None:
        return
    with _state.lock:
        if _state.file_handlers or _state.session is not None:  # lost the race
            return
        directory = Path(
            os.environ.get("HIBAYES_LOG_DIR")
            or Path(platformdirs.user_data_dir("hibayes")) / "logs"
        ).expanduser()
        session = _file_logging(directory, "session")
        try:
            # an invalid setting raises, and is checked again on the next call
            path = session.__enter__()
        except OSError as e:
            # e.g. a read-only home directory: logging must not stop the
            # analysis, and there is no point retrying (and warning) every call
            _state.session = contextlib.nullcontext()
            logger.warning(f"Could not open a log file, continuing without one: {e}")
            return
        _state.session = session
        # not when HIBAYES_PY_LOGGER_FILE put the log somewhere else
        if path is not None and path.parent == directory:
            _state.session_path = path
            _prune_session_logs(directory)


def _prune_session_logs(directory: Path) -> None:
    """Keep the most recently written session logs, as Inspect does for its
    trace logs."""
    try:
        logs = sorted(
            directory.glob("*_session_*.log"),
            key=lambda file: file.lstat().st_mtime,
            reverse=True,
        )
        for old in logs[SESSION_LOG_KEEP:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass  # several processes may be pruning at once


def logged_stage(stage: Callable[P, R]) -> Callable[P, R]:
    """Decorator for a pipeline function: make sure a log file is open while it
    runs (see `ensure_file_logging`) and log an exception leaving it."""

    @functools.wraps(stage)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        ensure_file_logging()
        with log_failure(f"{stage.__name__}()"):
            return stage(*args, **kwargs)

    return wrapper


@atexit.register
def close_session_log() -> None:
    """Close the log started by `ensure_file_logging`, if any."""
    _state.reset()


def copy_session_log(directory: Path) -> None:
    """Bring the copy of the session log (which lives in a per-user directory)
    in `directory` up to date, so that saved results come with their log."""
    with _state.lock:
        source = _state.session_path
        if (
            source is None
            or len(_state.file_handlers) != 1  # an explicit `file_logging` log
            or source.parent.resolve() == directory.resolve()
        ):
            return
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / source.name
        # only what was logged since the last save to this directory
        copied = _state.session_copied.get(target, 0) if target.exists() else 0
        with source.open("rb") as src, target.open("ab" if copied else "wb") as dst:
            src.seek(copied)
            shutil.copyfileobj(src, dst)
            _state.session_copied[target] = src.tell()


def file_logging(
    out: str | Path, command: str = "run"
) -> contextlib.AbstractContextManager[Path | None]:
    """
    Persist all logging to a file for the duration of the context.

    Records are flushed as they are emitted, so the file survives crashes
    independently of `AnalysisState.save()`. The file is written to
    `<out>/logs/{timestamp}_{command}_{id}.log` unless overridden. It gets the
    logging records of all libraries, Python warnings and display messages
    which are at or above the file log level.

    Environment variables (mirroring Inspect's conventions):
        HIBAYES_PY_LOGGER_FILE: explicit log file path (opened in append mode).
        HIBAYES_PY_LOGGER_LEVEL: file log level (default INFO).
        HIBAYES_LOG_FORMAT: `txt` to get the per-stage `logs_<stage>.txt`
            files from `AnalysisState.save()` instead of this log file. No
            log file is written then: HIBAYES_PY_LOGGER_FILE is ignored, with
            a warning.

    Args:
        out: The output directory of the run.
        command: Name of the command being run, used in the file name.

    Yields:
        The path of the log file (None if no log file is written).
    """
    return _file_logging(Path(out) / "logs", command)


@contextlib.contextmanager
def log_failure(what: str) -> Iterator[None]:
    """Log an exception leaving `what` (a command, a pipeline stage) to the log
    file, with its traceback, and re-raise."""
    try:
        yield
    except BaseException as e:
        # these contexts nest (stage, command, TUI worker): log it once
        if getattr(_state.local, "logged_exception", None) is not e:
            _state.local.logged_exception = e
            if isinstance(e, Exception):
                # straight to the file: the caller / Python reports it on the console
                _write(f"{what} failed", logging.ERROR, exc_info=True)
            elif not (isinstance(e, SystemExit) and e.code in (None, 0)):
                # KeyboardInterrupt or a failing sys.exit()
                _write(f"{what} interrupted ({type(e).__name__})", logging.WARNING)
        raise


def _file_log_settings() -> tuple[int, str]:
    """The validated file log level and log format (`log` or `txt`)."""
    level_name = os.environ.get("HIBAYES_PY_LOGGER_LEVEL") or "INFO"
    level = logging.getLevelName(level_name.upper())
    if not isinstance(level, int):
        raise ValueError(f"Invalid HIBAYES_PY_LOGGER_LEVEL '{level_name}'")
    log_format = (os.environ.get("HIBAYES_LOG_FORMAT") or "log").lower()
    if log_format not in ("log", "txt"):
        raise ValueError(
            f"Invalid HIBAYES_LOG_FORMAT '{log_format}'. Must be one of log, txt"
        )
    return level, log_format


def _log_file_path(directory: Path, command: str, log_format: str) -> Path | None:
    """Where to log to, or None if no log file is to be written (the `txt`
    format, which takes precedence over an explicit HIBAYES_PY_LOGGER_FILE)."""
    env_path = os.environ.get("HIBAYES_PY_LOGGER_FILE")
    if log_format == "txt":
        if env_path:
            _warn_once(
                "Ignoring HIBAYES_PY_LOGGER_FILE as HIBAYES_LOG_FORMAT=txt: only "
                "the logs_<stage>.txt files are written"
            )
        return None
    if env_path:
        return Path(env_path).expanduser()
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    name = re.sub(r"[^\w.-]+", "-", command)  # no path separators etc.
    return directory / f"{timestamp}_{name}_{uuid.uuid4().hex[:8]}.log"


@contextlib.contextmanager
def _file_logging(directory: Path, command: str) -> Iterator[Path | None]:
    """`file_logging`, for a log file in `directory` itself."""
    # validate the settings before creating anything
    level, log_format = _file_log_settings()
    path = _log_file_path(directory, command, log_format)
    if path is None:
        yield None
        return
    if any(h.baseFilename == os.path.abspath(path) for h in _state.file_handlers):
        # already being written to (HIBAYES_PY_LOGGER_FILE): don't log twice
        with log_failure(f"hibayes-{command}"):
            yield path
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(FILE_LOG_FORMAT, datefmt=FILE_LOG_DATEFMT))

    root = logging.getLogger()
    console = None
    with _state.lock:
        if not _state.file_handlers:  # the first log file to open
            _state.base_level = root.level
            console = _ConsoleFallback()
            # library diagnostics often come through `warnings`, not logging
            # (logging has no public way to ask whether it captures them already)
            _state.warnings_captured = (
                getattr(logging, "_warnings_showwarning", None) is not None
            )
            logging.captureWarnings(True)
        # lowering the root level must not make existing handlers noisier
        if _state.base_level > level:
            _pin_handlers(root.handlers)
        root.addHandler(handler)
        if console:
            root.addHandler(console)
        _state.file_handlers.append(handler)
        root.setLevel(_root_level())
    try:
        with log_failure(f"hibayes-{command}"):
            yield path
    finally:
        with _state.lock:
            _state.file_handlers.remove(handler)
            root.setLevel(_root_level())
            root.removeHandler(handler)
            if console:
                root.removeHandler(console)
            if not _state.file_handlers:  # the last log file to close
                for pinned in _state.pinned_handlers:
                    pinned.setLevel(logging.NOTSET)
                _state.pinned_handlers.clear()
                logging.captureWarnings(_state.warnings_captured)
            handler.close()
