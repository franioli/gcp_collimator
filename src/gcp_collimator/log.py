"""Logging: standard `logging` for the package, shown in the terminal and in the app.

Every module logs to a child of the `gcp_collimator` logger. `setup_logging` (called by
the command line) adds a console handler on stderr, at a configurable level (default
INFO; `--log-level`, or the environment variable `GCP_COLLIMATOR_LOG_LEVEL`), and the
in-memory buffer the app's log panel reads. Used as a library, nothing is configured:
the host program decides (the package only installs a `NullHandler`).

Streams: the log goes to **stderr**; **stdout** carries only the result of a command
(an import report, a match summary, a written file name).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import traceback
from collections import deque
from typing import Any

PACKAGE = "gcp_collimator"
ENV_LEVEL = "GCP_COLLIMATOR_LOG_LEVEL"
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
DEFAULT_LEVEL = "INFO"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
DATE_FORMAT = "%H:%M:%S"
# Other loggers whose records are shown too: warnings of any library, server errors.
_EXTRA = ("py.warnings", "werkzeug")


class MemoryHandler(logging.Handler):
    """Keeps the last records, each with an increasing id, for the app's log panel."""

    def __init__(self, capacity: int = 5000) -> None:
        """Keep at most `capacity` records."""
        super().__init__(logging.DEBUG)
        self._records: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._next = 0
        self._guard = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        """Store a record (the traceback, if any, is appended to the message)."""
        message = record.getMessage()
        if record.exc_info:
            message += (
                "\n" + "".join(traceback.format_exception(*record.exc_info)).rstrip()
            )
        with self._guard:
            self._next += 1
            self._records.append(
                {
                    "id": self._next,
                    "time": record.created,
                    "level": record.levelname,
                    "name": record.name,
                    "message": message,
                }
            )

    def since(
        self, after: int = 0, limit: int = 1000
    ) -> tuple[list[dict[str, Any]], int]:
        """Records with an id above `after` (at most `limit`), and the last id used."""
        with self._guard:
            new = [r for r in self._records if r["id"] > after][:limit]
            return new, self._next

    def clear(self) -> None:
        """Forget the stored records (ids keep increasing)."""
        with self._guard:
            self._records.clear()


MEMORY = MemoryHandler()
_state: dict[str, Any] = {"level": DEFAULT_LEVEL, "handlers": []}


def resolve_level(level: str | int | None = None) -> int:
    """Numeric level from an argument, else the environment, else INFO.

    Raises:
        ValueError: The name is not DEBUG, INFO, WARNING or ERROR.
    """
    if level is None:
        level = os.environ.get(ENV_LEVEL) or DEFAULT_LEVEL
    if isinstance(level, int):
        return level
    name = str(level).strip().upper()
    if name not in LEVELS:
        raise ValueError(
            f"log level must be one of {', '.join(LEVELS)} (got {level!r})"
        )
    return int(getattr(logging, name))


def current_level() -> str:
    """Name of the console level set by `setup_logging` (INFO before any setup)."""
    return str(_state["level"])


def reset_logging() -> None:
    """Remove the handlers installed by `setup_logging` (and empty the buffer)."""
    for name in (PACKAGE, *_EXTRA):
        logger = logging.getLogger(name)
        for handler in _state["handlers"]:
            logger.removeHandler(handler)
    _state["handlers"] = []
    logging.getLogger(PACKAGE).propagate = True
    logging.captureWarnings(False)
    MEMORY.clear()


def ensure_buffer() -> None:
    """Make the package log into the buffer (for the app without `setup_logging`).

    The package logger is opened to DEBUG only if nobody set its level, so a host
    program's choice is kept.
    """
    logger = logging.getLogger(PACKAGE)
    if MEMORY not in logger.handlers:
        logger.addHandler(MEMORY)
    if logger.level == logging.NOTSET:
        logger.setLevel(logging.DEBUG)


def setup_logging(level: str | int | None = None, log_file: str | None = None) -> int:
    """Configure the package logging: console (stderr), app buffer, optional file.

    The records are produced at DEBUG; the console and the file show those at `level`
    and above, the app buffer keeps everything so its panel can filter. Safe to call
    again: the previous handlers are replaced.

    Args:
        level: DEBUG, INFO, WARNING or ERROR (default: `GCP_COLLIMATOR_LOG_LEVEL`,
            else INFO).
        log_file: Also write the records, with date, to this file.

    Returns:
        The numeric console level.
    """
    numeric = resolve_level(level)
    reset_logging()
    handlers: list[logging.Handler] = []
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(numeric)
    console.setFormatter(logging.Formatter(FORMAT, DATE_FORMAT))
    handlers.append(console)
    if log_file:
        file = logging.FileHandler(log_file, encoding="utf-8")
        file.setLevel(numeric)
        file.setFormatter(logging.Formatter("%(asctime)s " + FORMAT.split(" ", 1)[1]))
        handlers.append(file)
    handlers.append(MEMORY)
    package = logging.getLogger(PACKAGE)
    package.setLevel(logging.DEBUG)
    package.propagate = False
    logging.captureWarnings(True)
    for name in (PACKAGE, *_EXTRA):
        logger = logging.getLogger(name)
        for handler in handlers:
            logger.addHandler(handler)
    # the server logs every request at INFO: only its problems are of interest
    logging.getLogger("werkzeug").setLevel(
        logging.DEBUG if numeric <= logging.DEBUG else logging.WARNING
    )
    _state["handlers"] = handlers
    _state["level"] = logging.getLevelName(numeric)
    logging.getLogger(PACKAGE).debug("logging at %s", _state["level"])
    return numeric


def format_record(record: dict[str, Any]) -> str:
    """One line of a buffered record, as the console shows it."""
    stamp = time.strftime(DATE_FORMAT, time.localtime(record["time"]))
    return f"{stamp} {record['level']:<7} {record['name']}: {record['message']}"
