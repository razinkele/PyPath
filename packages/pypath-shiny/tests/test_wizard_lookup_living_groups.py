"""Auto-suggest looks a living group up online, not detritus or a fleet.

The wizard's group list is the model's, with its detritus and its fleets on
it. The lookups asked the online services for "Detritus" and "Trawlers" as
for a species, a few seconds each, and the note counted them among the
groups nothing was found for.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pypath.core.params import create_rpath_params
from pypath.io import biodata
from pypath.io.marine_data import HabitatPreferenceBuilder

import pypath_shiny.pages as pages_pkg
from pypath_shiny.pages.ecospace_wizard import (
    shared_group_names,
    shared_living_groups,
)
from pypath_shiny.services.habitat_suggestions import (
    auto_preference_note,
    auto_preset_note,
)
from pypath_shiny.services.wizard_jobs import (
    suggest_group_preferences,
    suggestion_key,
)

PAGE = Path(pages_pkg.__file__).parent / "ecospace_wizard.py"

NAMES = ("Cod", "Sprat", "Phytoplankton", "Detritus", "Trawlers")
TYPES = (0, 0, 1, 2, 3)
LIVING = (True, True, True, False, False)
HABITATS = ("A5.25", "A6.1")


def _entered_model():
    """The model as it is entered: the page keeps it in a reactive value."""
    params = create_rpath_params(list(NAMES), list(TYPES))
    return SimpleNamespace(params=lambda: params)


def _balanced_model():
    """A balanced model has its groups and their types as arrays."""
    balanced = SimpleNamespace(Group=np.array(NAMES), type=np.array(TYPES, float))
    return SimpleNamespace(params=lambda: balanced)


@pytest.fixture
def libraries(monkeypatch):
    """The libraries the lookups need count as installed; the lookup is replaced."""
    for library in ("HAS_REQUESTS", "HAS_PYWORMS", "HAS_PYOBIS"):
        monkeypatch.setattr(biodata, library, True)


@pytest.fixture
def asked(monkeypatch, libraries):
    """The names the lookups ask for; none is found."""
    names = []

    def lookup(name, **kwargs):
        names.append(name)
        raise biodata.SpeciesNotFoundError(name)

    monkeypatch.setattr(biodata, "get_species_info", lookup)
    return names


# --- which groups are living ---------------------------------------------------


@pytest.mark.parametrize("shared", [_entered_model, _balanced_model])
def test_detritus_and_fleets_are_not_living_groups(shared):
    data = shared()
    assert shared_group_names(data) == list(NAMES)
    assert shared_living_groups(data) == list(LIVING)


def test_a_mixotroph_is_a_living_group():
    params = create_rpath_params(["Ciliates", "Mixo", "Algae", "Det"], [0, 0.5, 1, 2])
    data = SimpleNamespace(params=lambda: params)
    assert shared_living_groups(data) == [True, True, True, False]


def test_without_a_model_every_placeholder_name_counts():
    assert shared_living_groups(None) == [True] * len(shared_group_names(None))


# --- what the lookups ask for --------------------------------------------------


def test_only_living_groups_are_looked_up(asked):
    prefs = suggest_group_preferences(NAMES, HABITATS, LIVING)

    assert asked == ["Cod", "Sprat", "Phytoplankton"]
    assert prefs.shape == (5, 2), "a row for every group all the same"
    assert (prefs == 0.5).all()


def test_every_group_is_looked_up_when_none_is_told_apart(asked):
    suggest_group_preferences(NAMES, HABITATS)

    assert asked == list(NAMES)


def test_a_suggestion_lands_on_the_row_of_its_own_group(monkeypatch, libraries):
    def suggest(self, group_names, habitat_types, *args, **kwargs):
        rows = [[0.1 * (i + 1)] * len(habitat_types) for i in range(len(group_names))]
        return np.array(rows)

    monkeypatch.setattr(HabitatPreferenceBuilder, "suggest_preferences", suggest)

    prefs = suggest_group_preferences(
        ("Detritus", "Cod", "Trawlers", "Sprat"), HABITATS, (False, True, False, True)
    )

    np.testing.assert_allclose(prefs, [[0.5, 0.5], [0.1, 0.1], [0.5, 0.5], [0.2, 0.2]])


def test_the_key_tells_which_groups_are_looked_up():
    assert suggestion_key(NAMES, HABITATS, LIVING) != suggestion_key(NAMES, HABITATS)
    assert suggestion_key(NAMES[:2], HABITATS, [True, True]) == suggestion_key(
        NAMES[:2], HABITATS
    )


def test_the_key_is_what_the_lookups_are_started_with(asked):
    """The page starts them with ``suggest_task.invoke(*key)``."""
    suggest_group_preferences(*suggestion_key(NAMES, HABITATS, LIVING))

    assert asked == ["Cod", "Sprat", "Phytoplankton"]


# --- what the note says --------------------------------------------------------


def _suggested_for_cod():
    prefs = np.full((5, 2), 0.5)
    prefs[0] = [0.8, 0.2]
    return prefs


def test_the_note_counts_the_groups_that_were_looked_up():
    note = auto_preference_note(_suggested_for_cod(), HABITATS, living=LIVING)

    assert note.startswith("Suggested for 1 of 3 groups from their depth records")
    assert "the other 2 keep the default 0.5" in note


def test_the_note_says_what_was_not_looked_up():
    note = auto_preference_note(_suggested_for_cod(), HABITATS, living=LIVING)

    assert note.endswith("Detritus and fleets (2 rows) are not looked up.")


def test_a_model_of_living_groups_only_gets_the_note_as_it_was():
    prefs = _suggested_for_cod()

    assert auto_preference_note(prefs, HABITATS, living=[True] * 5) == (
        auto_preference_note(prefs, HABITATS)
    )


def test_nothing_found_is_said_of_the_groups_looked_up():
    note = auto_preference_note(np.full((5, 2), 0.5), HABITATS, living=LIVING)

    assert "for any of the 3 groups" in note


def test_while_the_lookups_run_the_note_counts_the_same_groups():
    note = auto_preset_note("pending", np.full((5, 2), 0.5), HABITATS, living=LIVING)

    assert note.startswith("Looking 3 groups up online")


# --- the page ------------------------------------------------------------------


def _server():
    tree = ast.parse(PAGE.read_text(encoding="utf-8"))
    (server,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "ecospace_wizard_server"
    ]
    return server


def test_the_page_names_the_living_groups_wherever_it_makes_a_key():
    """One key without them and the lookups' answer would never be found."""
    keys = [
        n
        for n in ast.walk(_server())
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "suggestion_key"
    ]

    assert len(keys) >= 2
    for call in keys:
        assert "shared_living_groups(shared_data)" in ast.unparse(call)


def test_the_pages_note_is_told_which_groups_are_living():
    notes = [
        n
        for n in ast.walk(_server())
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "auto_preset_note"
    ]

    assert notes
    for call in notes:
        assert "living" in {keyword.arg for keyword in call.keywords}
