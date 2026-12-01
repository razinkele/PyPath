"""A run's notes (core RsimOutput.notes) reach the page.

The core puts notes about inputs a run did not use as given on its output,
as data; the Ecosim and Ecospace pages show them when they land a result.
"""

import ast
from pathlib import Path

from pypath_shiny.pages import ecosim as ecosim_page
from pypath_shiny.pages import ecospace as ecospace_page


def _function(module, name):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name == name
        ):
            return ast.unparse(node)
    raise AssertionError(f"{name} not found")


def test_the_ecosim_page_notifies_each_note_of_the_output():
    src = _function(ecosim_page, "_land_result")
    assert "output, 'notes'" in src or 'output, "notes"' in src
    assert "notify_warning(note" in src


def test_the_ecospace_page_lists_and_notifies_each_note_of_the_output():
    src = _function(ecospace_page, "_land_spatial_result")
    assert "result, 'notes'" in src or 'result, "notes"' in src
    assert "text-warning" in src
    assert "_notify_legacy(note" in src
