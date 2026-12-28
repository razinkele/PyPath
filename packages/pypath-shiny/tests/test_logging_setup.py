"""The served app logs what its pages, its services and the library report.

Logging was configured for the logger ``pypath_app``, which only ``app.py``
uses, and only inside ``main()``. A server imports ``pypath_shiny.app`` and
never calls ``main()``, and the pages and services log under
``pypath_shiny.*``. Reproduced by importing the app as the server does: of
a debug, an info and a warning record from a page, an info record from the
library and one from ``app.py``, only the warning reached the log, as the
bare text "a warning from a page" with no time, level or module.
"""

import logging
import os
import re
import subprocess
import sys

import pytest

from pypath_shiny.logger import (
    LOG_LEVEL_VARIABLE,
    LOGGER_NAMES,
    configure_logging,
    level_from_environment,
)

STAMPED = r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d - "


class _Written:
    """What the app's logging wrote to standard error."""

    def __init__(self, capsys):
        self._capsys = capsys

    def getvalue(self) -> str:
        return self._capsys.readouterr().err


@pytest.fixture
def log(capsys):
    """Configure console logging; give what it writes; undo it afterwards."""
    before = {name: list(logging.getLogger(name).handlers) for name in LOGGER_NAMES}
    levels = {name: logging.getLogger(name).level for name in LOGGER_NAMES}

    def configure(**kwargs):
        configure_logging(to_file=False, **kwargs)
        return _Written(capsys)

    yield configure
    for name in LOGGER_NAMES:
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            if handler not in before[name]:
                logger.removeHandler(handler)
                handler.close()
        for handler in before[name]:
            if handler not in logger.handlers:
                logger.addHandler(handler)
        logger.setLevel(levels[name])


@pytest.mark.parametrize(
    "name",
    [
        "pypath_shiny.pages.ecosim",  # a page
        "pypath_shiny.services.io_tasks",  # a service
        "pypath.core.ecosim",  # the library
        "pypath_app",  # app.py
    ],
)
def test_an_info_record_is_written_with_its_time_level_and_module(log, name):
    stream = log()
    logging.getLogger(name).info("scenario created")
    (line,) = stream.getvalue().splitlines()
    assert re.match(STAMPED + re.escape(name) + r" - INFO - ", line)
    assert line.endswith("scenario created")


def test_a_warning_is_stamped_too(log):
    stream = log()
    logging.getLogger("pypath_shiny.pages.ecosim").warning("diet does not sum to 1")
    (line,) = stream.getvalue().splitlines()
    assert re.match(STAMPED + r"pypath_shiny\.pages\.ecosim - WARNING - ", line)


def test_debug_records_are_left_out_unless_asked_for(log):
    stream = log()
    logging.getLogger("pypath_shiny.pages.ecosim").debug("month 3 of 600")
    assert stream.getvalue() == ""


def test_debug_records_are_written_at_the_debug_level(log):
    stream = log(level=logging.DEBUG)
    logging.getLogger("pypath_shiny.pages.ecosim").debug("month 3 of 600")
    assert "month 3 of 600" in stream.getvalue()


def test_configuring_twice_does_not_write_each_record_twice(log):
    log()
    stream = log()
    logging.getLogger("pypath_shiny.pages.ecosim").info("once")
    assert stream.getvalue().count("once") == 1


def test_a_record_is_written_once_though_its_logger_has_parents(log):
    """pypath_shiny.pages.ecosim is under pypath_shiny: one line, not two."""
    stream = log()
    logging.getLogger("pypath_shiny.pages.ecosim").info("only one line")
    assert len(stream.getvalue().splitlines()) == 1


def test_other_libraries_are_not_made_louder(log):
    """Only this app's and the library's records: not every import's chatter."""
    stream = log()
    logging.getLogger("matplotlib.font_manager").info("font cache built")
    assert stream.getvalue() == ""


def test_the_library_is_not_slowed_by_debug_records_nobody_reads(log, tmp_path):
    """The derivative logs at the debug level; a log file must not switch that on."""
    configure_logging(log_dir=tmp_path)  # with a file at the debug level, as main()
    assert not logging.getLogger("pypath.core.ecosim_deriv").isEnabledFor(logging.DEBUG)
    # the pages' own debug records do go to the file
    assert logging.getLogger("pypath_shiny.pages.ecosim").isEnabledFor(logging.DEBUG)


# --- the level, from the environment ---------------------------------------------


@pytest.mark.parametrize(
    "value, level",
    [
        ("DEBUG", logging.DEBUG),
        ("debug", logging.DEBUG),
        ("WARNING", logging.WARNING),
        ("", logging.INFO),
        ("loud", logging.INFO),  # not a level: the default
    ],
)
def test_the_level_can_be_set_for_a_server(monkeypatch, value, level):
    monkeypatch.setenv(LOG_LEVEL_VARIABLE, value)
    assert level_from_environment() == level


def test_the_level_is_info_when_nothing_is_set(monkeypatch):
    monkeypatch.delenv(LOG_LEVEL_VARIABLE, raising=False)
    assert level_from_environment() == logging.INFO


# --- the served app ----------------------------------------------------------------

SERVED = """
import logging
import pypath_shiny.app  # as a server's entry file does: main() is never called
page = logging.getLogger("pypath_shiny.pages.ecosim")
page.debug("a debug record from a page")
page.info("an info record from a page")
page.warning("a warning from a page")
logging.getLogger("pypath.core.ecosim").info("an info record from the library")
logging.getLogger("pypath_app").info("an info record from app.py")
files = [
    type(h).__name__
    for name in ("pypath_shiny", "pypath", "pypath_app")
    for h in logging.getLogger(name).handlers
    if isinstance(h, logging.FileHandler)
]
print("FILE HANDLERS:", files)
"""


@pytest.fixture(scope="module")
def served():
    """What a server's log holds after the app was imported and used."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    env.pop(LOG_LEVEL_VARIABLE, None)
    done = subprocess.run(
        [sys.executable, "-c", SERVED],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return done


def _lines(served, text):
    return [line for line in served.stderr.splitlines() if text in line]


def test_importing_the_app_is_enough_to_log_what_a_page_reports(served):
    (line,) = _lines(served, "an info record from a page")
    assert re.match(STAMPED + r"pypath_shiny\.pages\.ecosim - INFO - ", line)


def test_the_served_app_stamps_a_page_s_warning(served):
    (line,) = _lines(served, "a warning from a page")
    assert re.match(STAMPED + r"pypath_shiny\.pages\.ecosim - WARNING - ", line)


def test_the_served_app_logs_the_library_and_app_py(served):
    assert len(_lines(served, "an info record from the library")) == 1
    assert len(_lines(served, "an info record from app.py")) == 1


def test_the_served_app_leaves_debug_records_out_by_default(served):
    assert _lines(served, "a debug record from a page") == []


def test_importing_the_app_opens_no_log_file(served):
    """A server keeps the process's output; a file beside the code is for main()."""
    assert "FILE HANDLERS: []" in served.stdout
