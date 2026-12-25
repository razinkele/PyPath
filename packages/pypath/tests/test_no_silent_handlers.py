"""No handler of the library swallows every error without a word.

The project's rule: log with ``logger.debug()``, never a bare
``except Exception: pass``. A handler like that hides the one line that would
have explained a wrong result.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pypath

SOURCE = Path(pypath.__file__).parent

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
    source = '''
try:
    work()
except Exception:
    pass
try:
    work()
except (ValueError, Exception):
    """Nothing to do."""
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
try:
    work()
except Exception:
    result = None
'''
    assert silent_handlers(source) == [4, 8, 12]
