from __future__ import annotations

import contextlib
import inspect
import logging
import warnings
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..utils.logger import file_log_handlers, forwarded_records

if TYPE_CHECKING:
    from ._protocol import Display

# whether an `update_logs` implementation takes a level, per function (so it is
# worked out once for all displays of a class)
_accepts_level_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _accepts_level(callback: Callable[..., object]) -> bool:
    """Whether a display's `update_logs` can be called as (log_entry, level).

    `Display.update_logs` used to take the entry only. Displays written to that
    signature still work, with a DeprecationWarning."""
    function = getattr(callback, "__func__", callback)
    with contextlib.suppress(KeyError, TypeError):
        return _accepts_level_cache[function]
    try:
        inspect.signature(callback).bind("log entry", logging.INFO)
        accepts = True
    except TypeError:
        accepts = False
    except ValueError:
        accepts = True  # no signature available: assume the current one
    # remember it before warning: while a log file is open the warning is a
    # logging record, which the display's capture handler sends back here
    with contextlib.suppress(TypeError):  # not weakly referenceable: no caching
        _accepts_level_cache[function] = accepts
    if not accepts:
        warnings.warn(
            f"{getattr(callback, '__qualname__', callback)}(log_entry) should "
            "also accept a logging level: update_logs(log_entry, "
            "level=logging.INFO). Support for the one-argument form will be removed.",
            DeprecationWarning,
            stacklevel=3,
        )
    return accepts


def _send(callback: Callable[..., object], log_entry: str, level: int) -> None:
    if _accepts_level(callback):
        callback(log_entry, level)
    else:
        callback(log_entry)


def display_message(display: Display, log_entry: str, level: int) -> None:
    """Send a message with a non-default logging level to a display's logs.

    Use this instead of `display.update_logs(log_entry, level)` whenever a level
    is passed, so that displays written before `update_logs` took one keep
    working. A plain `display.update_logs(log_entry)` is fine for INFO messages.
    """
    _send(display.update_logs, log_entry, level)


class LogCaptureHandler(logging.Handler):
    """Captures logs and sends them to a Rich display component."""

    def __init__(self, display_callback, log_level=logging.INFO):
        super().__init__(level=log_level)
        self.display_callback = display_callback
        self.setFormatter(
            logging.Formatter(
                "%(asctime)s - %(levelname)s - %(message)s", datefmt="%H:%M:%S"
            )
        )

    def emit(self, record):
        log_entry = self.format(record)
        # the record reaches the persistent log file through its own handler
        with forwarded_records(record):
            _send(self.display_callback, log_entry, record.levelno)


@contextlib.contextmanager
def capture_logs(display_callback, logger_names=None):
    """Temporarily route logs from the specified loggers to a display callback.

    The persistent file handlers (see `hibayes.utils.logger.file_logging`) are
    left in place so records keep being written to the invocation log.
    """
    if logger_names is None:
        logger_names = ["jax", "numpyro", "absl", "arviz", None]
    loggers = [logging.getLogger(name) for name in logger_names]

    # remove existing handlers, will add them back in at the end
    file_handlers = file_log_handlers()
    existing_handlers = [
        (logger, handler)
        for logger in loggers
        for handler in logger.handlers
        if handler not in file_handlers
    ]
    for logger, handler in existing_handlers:
        logger.removeHandler(handler)

    handlers = [(logger, LogCaptureHandler(display_callback)) for logger in loggers]
    for logger, handler in handlers:
        logger.addHandler(handler)

    try:
        yield
    finally:
        for logger, handler in handlers:
            logger.removeHandler(handler)

        # restore original handlers
        for logger, handler in existing_handlers:
            logger.addHandler(handler)
