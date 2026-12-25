"""A step of the Ecospace wizard shows what was chosen on it when one returns.

The wizard draws one step at a time, and each time a step was drawn its
inputs were made with their defaults. Seen in a browser: 10 km hexagonal
cells became 5 km regular ones after Next and Back; the "Demersal" preset
became "Manual" and its table 0.5 everywhere; gravity 0.8 became 0.3 and
the dispersal rate 40 became 10. The summary on the last step then showed
the defaults, and the model was built from them.
"""

import ast
import re
from pathlib import Path

import pypath_shiny.pages as pages_pkg
from pypath_shiny.pages.ecospace_wizard import (
    _step2_configure_grid_ui,
    _step5_assign_preferences_ui,
    _step6_set_dispersal_ui,
)

PAGE = Path(pages_pkg.__file__).parent / "ecospace_wizard.py"


def _checked_radio(html: str) -> str:
    (tag,) = [t for t in re.findall(r"<input[^>]*>", html) if "checked" in t]
    return re.search(r'value="([^"]*)"', tag).group(1)


def _numeric_value(html: str, input_id: str) -> str:
    (tag,) = [t for t in re.findall(r"<input[^>]*>", html) if f'id="{input_id}"' in t]
    return re.search(r'\bvalue="([^"]*)"', tag).group(1)


def _selected_option(html: str) -> str:
    (tag,) = [t for t in re.findall(r"<option[^>]*>", html) if "selected" in t]
    return re.search(r'value="([^"]*)"', tag).group(1)


def _slider_from(html: str, input_id: str) -> float:
    (tag,) = [t for t in re.findall(r"<input[^>]*>", html) if f'id="{input_id}"' in t]
    return float(re.search(r'data-from="([^"]*)"', tag).group(1))


# --- the steps, drawn with given choices -----------------------------------------


def test_step_two_starts_with_its_defaults():
    html = str(_step2_configure_grid_ui())
    assert _checked_radio(html) == "regular"
    assert float(_numeric_value(html, "wizard_cell_size")) == 5


def test_step_two_is_drawn_with_the_cells_that_were_chosen():
    html = str(_step2_configure_grid_ui(grid_type="hexagonal", cell_size=10))
    assert _checked_radio(html) == "hexagonal"
    assert float(_numeric_value(html, "wizard_cell_size")) == 10


def test_step_five_starts_with_the_manual_preset():
    assert _selected_option(str(_step5_assign_preferences_ui())) == "none"


def test_step_five_is_drawn_with_the_preset_that_was_chosen():
    html = str(_step5_assign_preferences_ui(preset="demersal"))
    assert _selected_option(html) == "demersal"


def test_step_six_starts_with_its_defaults():
    html = str(_step6_set_dispersal_ui())
    assert _slider_from(html, "wizard_dispersal_default") == 10.0
    assert _slider_from(html, "wizard_gravity") == 0.3


def test_step_six_is_drawn_with_the_rates_that_were_chosen():
    html = str(_step6_set_dispersal_ui(dispersal_default=40.0, gravity=0.8))
    assert _slider_from(html, "wizard_dispersal_default") == 40.0
    assert _slider_from(html, "wizard_gravity") == 0.8


# --- the page hands them what was chosen -----------------------------------------


def _server_function(name):
    tree = ast.parse(PAGE.read_text(encoding="utf-8"))
    (server,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "ecospace_wizard_server"
    ]
    (found,) = [
        n for n in ast.walk(server) if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    return found


def _kept_inputs(builder: str) -> dict:
    """keyword -> input name, for the ``_kept(...)`` arguments of a step's call."""
    (call,) = [
        n
        for n in ast.walk(_server_function("wizard_step_content"))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == builder
    ]
    kept = {}
    for keyword in call.keywords:
        value = keyword.value
        assert isinstance(value, ast.Call) and value.func.id == "_kept", keyword.arg
        kept[keyword.arg] = value.args[0].value
    return kept


def test_every_input_of_a_step_is_drawn_with_what_was_last_chosen():
    assert _kept_inputs("_step2_configure_grid_ui") == {
        "grid_type": "wizard_grid_type",
        "cell_size": "wizard_cell_size",
    }
    assert _kept_inputs("_step5_assign_preferences_ui") == {"preset": "wizard_preset"}
    assert _kept_inputs("_step6_set_dispersal_ui") == {
        "dispersal_default": "wizard_dispersal_default",
        "gravity": "wizard_gravity",
    }


def test_reading_a_choice_does_not_draw_the_step_again():
    """Read without a dependency: typing a cell size must not redraw step 2."""
    kept = ast.unparse(_server_function("_kept"))
    assert "reactive.isolate()" in kept
    assert "SilentException" in kept, "a step never shown has no choice yet"
