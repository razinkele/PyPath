"""The wizard says what its "Auto-suggest" preset found.

The preset looks every group up online and leaves each group it finds no
depths for at 0.5, the same value "Manual" starts from. Until now it found
none at all (the lookup read a field a species record does not have), and
nothing on the page told a table of suggestions from a table of defaults.
"""

import ast
from pathlib import Path

import numpy as np

import pypath_shiny.pages as pages_pkg
from pypath_shiny.services.habitat_suggestions import (
    auto_preference_note,
    auto_preset_note,
)

WIZARD_PAGE = Path(pages_pkg.__file__).parent / "ecospace_wizard.py"


def test_it_counts_the_groups_that_got_a_suggestion():
    prefs = np.array([[0.5, 0.8, 0.2], [0.5, 0.5, 0.5], [0.5, 0.8, 0.7]])
    note = auto_preference_note(prefs)
    assert note.startswith("Suggested for 2 of 3 groups from their depth records")
    assert "the other 1 keeps the default 0.5" in note


def test_the_rest_is_plural_when_there_are_several():
    prefs = np.array([[0.5, 0.8], [0.5, 0.5], [0.5, 0.5]])
    assert "the other 2 keep the default 0.5" in auto_preference_note(prefs)


def test_nothing_is_said_about_a_rest_when_every_group_has_one():
    note = auto_preference_note(np.array([[0.5, 0.8], [0.2, 0.8]]))
    assert note.startswith("Suggested for 2 of 2 groups from their depth records")
    assert "keep" not in note


def test_it_says_so_when_no_group_got_one():
    note = auto_preference_note(np.full((4, 3), 0.5))
    assert note.startswith("No suggestion could be made for any of the 4 groups")
    assert "every value is the default 0.5" in note
    # why that is: the names
    assert "species name" in note


def test_missing_libraries_are_not_offered_as_a_reason_for_no_suggestion():
    """The lookups answered when this note is shown. Libraries that are not
    installed are a failure of their own, reported as one."""
    note = auto_preference_note(np.full((4, 3), 0.5))
    assert "pyworms" not in note and "librar" not in note


def test_an_area_with_no_habitat_the_rule_covers_is_named_as_the_reason():
    """Depths only move sublittoral sediment (A5) and the deep-sea bed (A6)."""
    note = auto_preference_note(np.full((4, 3), 0.5), ["A3.1", "A4.2", "B1.1"])
    assert "A5" in note and "A6" in note
    assert "this area has neither" in note
    assert "every value is the default 0.5" in note
    # the names and the libraries are not at fault here
    assert "species name" not in note and "pyworms" not in note


def test_with_such_a_habitat_and_no_suggestion_the_names_are_the_reason():
    note = auto_preference_note(np.full((4, 3), 0.5), ["A3.1", "A5.2", "A6.1"])
    assert note.startswith("No suggestion could be made for any of the 4 groups")
    assert "species name" in note


def test_the_habitats_do_not_change_what_is_said_of_suggestions_made():
    prefs = np.array([[0.5, 0.8, 0.2], [0.5, 0.5, 0.5]])
    assert auto_preference_note(prefs, ["A3.1", "A5.2", "A6.1"]) == (
        auto_preference_note(prefs)
    )


def test_the_editor_shows_the_note_for_the_auto_preset_only():
    tree = ast.parse(WIZARD_PAGE.read_text(encoding="utf-8"))
    (editor,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "wizard_preference_editor"
    ]
    guarded = [
        ast.unparse(n)
        for n in ast.walk(editor)
        if isinstance(n, ast.IfExp | ast.If) and "auto_preset_note(" in ast.unparse(n)
    ]
    assert guarded, "the note is not in the editor"
    # the outermost condition around the note is the preset
    outermost = max(guarded, key=len)
    assert "input.wizard_preset() == 'auto'" in outermost
    assert outermost.rstrip().endswith("if input.wizard_preset() == 'auto' else None")


# --- the note goes by where the lookups stand ---------------------------------------

DEFAULTS = np.full((5, 2), 0.5)
HABITATS = ["A5.25", "A6.1"]


def test_while_the_lookups_run_the_note_says_so_instead():
    note = auto_preset_note("pending", DEFAULTS, HABITATS)
    assert note.startswith("Looking 5 groups up online")
    assert "the values above are the defaults until that is done" in note


def test_failed_lookups_are_named_as_the_reason_for_the_defaults():
    note = auto_preset_note(
        "failed", DEFAULTS, HABITATS, failure="WoRMS: no result within 30 s"
    )
    assert "WoRMS: no result within 30 s" in note
    assert "default 0.5" in note
    assert "Auto-suggest again" in note, "it does not say how to try again"


LIBRARIES = "the species lookups need pyworms and pyobis, not installed on this server"


def test_a_failure_another_try_cannot_cure_does_not_offer_one():
    note = auto_preset_note(
        "failed", DEFAULTS, HABITATS, failure=LIBRARIES, retry=False
    )
    assert note == (
        f"Auto-suggest cannot work here ({LIBRARIES}), so every value is the "
        "default 0.5. Choose another preset, or keep the defaults."
    )


def test_a_failure_is_taken_for_one_that_may_pass_unless_told_otherwise():
    assert auto_preset_note(
        "failed", DEFAULTS, HABITATS, failure="no answer"
    ) == auto_preset_note("failed", DEFAULTS, HABITATS, failure="no answer", retry=True)


def test_failed_lookups_are_not_blamed_on_the_group_names():
    """Seen in a browser: "A suggestion needs a group named as a species name
    the online lookup knows", under a table of lookups that had broken."""
    note = auto_preset_note("failed", DEFAULTS, HABITATS, failure="no answer")
    assert "group named" not in note


def test_an_answer_is_described_as_it_was():
    prefs = np.array([[0.8, 0.2], [0.5, 0.5]])
    assert auto_preset_note("ready", prefs, HABITATS) == auto_preference_note(
        prefs, HABITATS
    )
