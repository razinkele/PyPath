"""No handler of the app swallows every error without a word.

The project's rule: log, never a bare ``except Exception: pass``. A handler
like that hides the one line that would have explained a page with a part
missing.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pypath_shiny

SOURCE = Path(pypath_shiny.__file__).parent

_EVERYTHING = {"Exception", "BaseException"}


def _catches_everything(handler: ast.ExceptHandler) -> bool:
    caught = handler.type
    if caught is None:
        return True
    names = caught.elts if isinstance(caught, ast.Tuple) else [caught]
    return any(getattr(name, "id", None) in _EVERYTHING for name in names)


def _says_nothing(handler: ast.ExceptHandler) -> bool:
    return all(
        isinstance(statement, ast.Pass)
        or (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
        )
        for statement in handler.body
    )


def silent_handlers(source: str) -> list[int]:
    """The lines of the handlers that catch everything and do nothing."""
    return sorted(
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ExceptHandler)
        and _catches_everything(node)
        and _says_nothing(node)
    )


def test_no_handler_catches_everything_and_does_nothing():
    found = [
        f"{file.relative_to(SOURCE).as_posix()}:{line}"
        for file in sorted(SOURCE.rglob("*.py"))
        for line in silent_handlers(file.read_text(encoding="utf-8"))
    ]
    assert found == []


def test_the_check_tells_a_silent_handler_from_one_that_speaks():
    source = """
try:
    work()
except Exception:
    pass
try:
    work()
except:
    ...
try:
    work()
except Exception:
    logger.debug("work failed", exc_info=True)
try:
    work()
except KeyError:
    pass
"""
    assert silent_handlers(source) == [4, 8]


def test_an_export_says_why_it_left_the_time_series_out(caplog):
    from pypath_shiny.pages.results_export import prepare_csv_export_tables

    with caplog.at_level("WARNING", logger="pypath_shiny.pages.results_export"):
        tables = prepare_csv_export_tables(simulation_output={"biomass": "not a run"})

    assert "timeseries" not in tables
    assert "left out of the export" in caplog.text
