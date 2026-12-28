"""The four choices a wizard draft carries, on the server's side.

The wizard draws one step at a time, so the inputs of steps 2 and 6 exist
only once those steps have been shown. Whatever reads them (the draft that
is saved, the grid, the last step's summary, the model that is built) must
get a value when they do not exist, and a loaded draft's choice when the
page has not reported one since. The behaviour itself is driven in a
browser in ``tests/ui/test_wizard_draft.py``.
"""

import ast
from pathlib import Path

import pypath_shiny.pages as pages_pkg
from pypath_shiny.pages import ecospace_wizard as wizard

PAGE = Path(pages_pkg.__file__).parent / "ecospace_wizard.py"
INPUTS = {
    "wizard_grid_type",
    "wizard_cell_size",
    "wizard_dispersal_default",
    "wizard_gravity",
}


def _server():
    tree = ast.parse(PAGE.read_text(encoding="utf-8"))
    (server,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "ecospace_wizard_server"
    ]
    return server


def _function(name):
    (found,) = [
        n
        for n in ast.walk(_server())
        if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    return found


def test_the_defaults_are_those_the_steps_are_drawn_with():
    assert wizard.DRAFT_INPUT_DEFAULTS == {
        "wizard_grid_type": wizard.DEFAULT_GRID_TYPE,
        "wizard_cell_size": wizard.DEFAULT_CELL_SIZE_KM,
        "wizard_dispersal_default": wizard.DEFAULT_DISPERSAL_RATE,
        "wizard_gravity": wizard.DEFAULT_GRAVITY,
    }


def test_a_draft_s_choices_by_the_input_that_holds_each():
    draft = wizard.deserialize_wizard_draft_payload(
        wizard.serialize_wizard_draft_payload(
            step=7,
            polygon=None,
            grid_type="hexagonal",
            cell_size_km=12,
            dispersal_default=3.5,
            gravity_strength=0.7,
        )
    )

    assert wizard.draft_choices(draft) == {
        "wizard_grid_type": "hexagonal",
        "wizard_cell_size": 12.0,
        "wizard_dispersal_default": 3.5,
        "wizard_gravity": 0.7,
    }


def test_a_whole_number_stays_one():
    """Drawn with 12.0, the cell-size field shows "12.0"."""
    chosen = wizard.draft_choices({"cell_size_km": 12.0, "dispersal_default": 2.5})
    assert chosen == {"wizard_cell_size": 12, "wizard_dispersal_default": 2.5}
    assert type(chosen["wizard_cell_size"]) is int


def test_a_draft_names_only_the_choices_it_has():
    assert wizard.draft_choices({"grid_type": "triangular", "cell_size_km": None}) == {}
    assert wizard.draft_choices({"gravity_strength": 0}) == {"wizard_gravity": 0.0}


def test_nothing_reads_a_draft_input_straight_from_the_page():
    """``input.wizard_cell_size()`` stops its reader, without a word, while
    step 2 has not been shown; ``_chosen`` has a value then."""
    straight = [
        node.attr
        for node in ast.walk(_server())
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "input"
        and node.attr in INPUTS
    ]
    assert straight == []


def test_the_saved_draft_reads_all_four_through_chosen():
    (call,) = [
        n
        for n in ast.walk(_function("_save_draft"))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "serialize_wizard_draft_payload"
    ]
    read = {
        keyword.value.args[0].value
        for keyword in call.keywords
        if isinstance(keyword.value, ast.Call)
        and isinstance(keyword.value.func, ast.Name)
        and keyword.value.func.id == "_chosen"
    }
    assert read == INPUTS


def test_a_loaded_draft_sets_the_grid_type_as_the_radio_buttons_it_is():
    """``update_select`` leaves radio buttons as they were (seen in a browser)."""
    calls = {
        n.func.attr
        for n in ast.walk(_function("_load_draft"))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.args
        and isinstance(n.args[0], ast.Constant)
        and n.args[0].value == "wizard_grid_type"
    }
    assert calls == {"update_radio_buttons"}


def test_a_reset_leaves_the_defaults_waiting_for_every_step():
    """The steps are drawn with what was last chosen; after a reset that is
    what they show the first time."""
    sets = [
        n
        for n in ast.walk(_function("_reset_draft"))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "set"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "from_draft"
    ]
    assert [ast.unparse(call.args[0]) for call in sets] == [
        "dict(DRAFT_INPUT_DEFAULTS)"
    ]
