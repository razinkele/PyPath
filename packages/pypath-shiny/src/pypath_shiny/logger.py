"""Logging configuration for the PyPath Shiny app.

Importing this module has no side effects: :func:`configure_logging` is
called where the app is made (``pypath_shiny.app``, on import: a server
imports that module and never calls its ``main()``). Every other module only
does ``logger = logging.getLogger(__name__)``.

The records written are those of the app's pages and services
(``pypath_shiny.*``), of the library (``pypath.*``) and of ``app.py``
(``pypath_app``); other packages keep Python's default (warnings only).
"""

import logging
import os
import sys
from pathlib import Path

APP_LOGGER_NAME = "pypath_app"

#: The loggers the app writes the records of.
LOGGER_NAMES = ("pypath_shiny", "pypath", APP_LOGGER_NAME)
_LIBRARY_LOGGER_NAME = "pypath"

#: Environment variable with the console level of a served app (e.g. DEBUG).
LOG_LEVEL_VARIABLE = "PYPATH_SHINY_LOG_LEVEL"

_FORMAT = (
    "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
)
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Module-level handle for convenience. Handlers are attached only by
# configure_logging(), so importing this module has no side effects.
logger = logging.getLogger(APP_LOGGER_NAME)


class _ConsoleHandler(logging.StreamHandler):
    """Writes to what ``sys.stderr`` is when a record comes.

    A server keeps the process's standard error as the app's log. The
    stream is looked up at each record, as Python's own last-resort handler
    does, so a stream replaced later (a test's capture) is still followed.
    """

    def __init__(self) -> None:
        logging.Handler.__init__(self)

    @property
    def stream(self):
        return sys.stderr


def level_from_environment() -> int:
    """The console level asked for in the environment; INFO without one.

    ``PYPATH_SHINY_LOG_LEVEL`` holds a level's name (``DEBUG``, ``WARNING``,
    ...), in either case. Anything else gives INFO.
    """
    name = os.environ.get(LOG_LEVEL_VARIABLE, "").strip().upper()
    return logging.getLevelNamesMapping().get(name, logging.INFO)


def _remove_own_handlers(target: logging.Logger) -> None:
    """Take off the handlers an earlier configure_logging() attached."""
    for handler in list(target.handlers):
        if getattr(handler, "_pypath_shiny", False):
            target.removeHandler(handler)
            if isinstance(handler, logging.FileHandler):
                handler.close()


def configure_logging(
    level: int | None = None,
    log_dir: Path | str | None = None,
    to_file: bool = True,
) -> logging.Logger:
    """Attach console (and optionally file) handlers to the app's loggers.

    Safe to call more than once: the handlers of an earlier call are taken
    off first, so repeated calls do not duplicate log lines.

    Parameters
    ----------
    level : int, optional
        Level for the console handler. Defaults to
        :func:`level_from_environment` (INFO unless the environment says
        otherwise).
    log_dir : Path or str, optional
        Directory for the log file. Defaults to a `logs/` directory beside the
        package.
    to_file : bool
        Whether to also write a plain log file, at the DEBUG level for the
        app's own records. The library's stay at the console level: its
        derivative logs at DEBUG inside the integration loop.

    Returns
    -------
    logging.Logger
        The application logger (``pypath_app``).
    """
    if level is None:
        level = level_from_environment()
    formatter = logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT)

    handlers: list[logging.Handler] = []
    console_handler = _ConsoleHandler()
    console_handler.setLevel(level)
    handlers.append(console_handler)

    file_error = None
    if to_file:
        directory = Path(log_dir) if log_dir else Path(__file__).parent.parent / "logs"
        try:
            # `exist_ok=True` matters: the handler must be attached on every
            # run, not only the first one that creates the directory.
            directory.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(
                directory / "pypath_app.log", encoding="utf-8"
            )
            file_handler.setLevel(logging.DEBUG)
            handlers.append(file_handler)
        except OSError as e:
            file_error = (directory, e)

    lowest = min(handler.level for handler in handlers)
    for handler in handlers:
        handler.setFormatter(formatter)
        handler._pypath_shiny = True
    for name in LOGGER_NAMES:
        target = logging.getLogger(name)
        _remove_own_handlers(target)
        for handler in handlers:
            target.addHandler(handler)
        target.setLevel(level if name == _LIBRARY_LOGGER_NAME else lowest)

    app_logger = logging.getLogger(APP_LOGGER_NAME)
    if file_error is not None:
        app_logger.warning("Could not create log directory '%s': %s", *file_error)
    return app_logger


def get_logger(name: str = None) -> logging.Logger:
    """Get a logger instance.

    Parameters
    ----------
    name : str, optional
        Logger name (typically __name__). If None, returns root app logger.

    Returns
    -------
    logging.Logger
        Configured logger instance
    """
    if name:
        return logging.getLogger(f"{APP_LOGGER_NAME}.{name}")
    return logging.getLogger(APP_LOGGER_NAME)
