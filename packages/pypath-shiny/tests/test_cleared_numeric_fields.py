"""A cleared numeric field gets a message, not the end of the session.

A Shiny numeric input gives None when its field is empty. On the
Multi-Stanza page and in the forcing demo the button's effect computed with
that None; an error in an effect ends the session, so the page greyed out
and everything entered was lost.
"""

import ast
from pathlib import Path

import pytest

import pypath_shiny.pages as pages_pkg
from pypath_shiny.pages.forcing_demo import forcing_inputs_problem
from pypath_shiny.pages.multistanza import growth_inputs_problem
from pypath_shiny.services.numeric_inputs import NumberField, first_problem

PAGES = Path(pages_pkg.__file__).parent

# --- the rule ----------------------------------------------------------------


def test_numbers_are_fine():
    assert first_problem([NumberField("K", 0.2), NumberField("n", 3)]) is None


@pytest.mark.parametrize("empty", [None, float("nan"), "", "abc", True])
def test_a_field_with_no_number_is_named(empty):
    assert first_problem([NumberField("K", empty)]) == "Enter a number for K."


def test_every_empty_field_is_named_at_once():
    fields = [NumberField("K", None), NumberField("b", 3.0), NumberField("a", None)]
    assert first_problem(fields) == "Enter a number for K and a."
    fields.append(NumberField("t0", None))
    assert first_problem(fields) == "Enter a number for K, a and t0."


def test_limits_are_checked_once_every_field_has_a_number():
    assert first_problem([NumberField("K", 0, above=0)]) == "K must be above 0."
    assert first_problem([NumberField("n", 0, at_least=1)]) == "n must be at least 1."
    assert first_problem([NumberField("n", 11, at_most=10)]) == "n must be at most 10."
    assert (
        first_problem([NumberField("n", 2.5, whole=True)])
        == "n must be a whole number."
    )
    assert first_problem([NumberField("n", 3.0, whole=True, at_least=1)]) is None


# --- the Multi-Stanza page ------------------------------------------------------

GROWTH = dict(n_stanzas=3, K=0.2, Linf=100, t0=0, a=0.01, b=3.0)


def test_the_page_defaults_can_be_calculated():
    assert growth_inputs_problem(**GROWTH) is None


@pytest.mark.parametrize(
    "field, label",
    [
        ("n_stanzas", "Number of Stanzas"),
        ("K", "von Bertalanffy K"),
        ("Linf", "L∞"),
        ("t0", "t₀"),
        ("a", "Length-Weight a"),
        ("b", "Length-Weight b"),
    ],
)
def test_each_cleared_growth_field_is_named(field, label):
    problem = growth_inputs_problem(**{**GROWTH, field: None})
    assert problem == f"Enter a number for {label}."


def test_growth_values_that_cannot_be_computed_with_are_refused():
    assert "must be above 0" in growth_inputs_problem(**{**GROWTH, "K": 0})
    assert "whole number" in growth_inputs_problem(**{**GROWTH, "n_stanzas": 2.5})
    assert "at least 1" in growth_inputs_problem(**{**GROWTH, "n_stanzas": 0})
    assert growth_inputs_problem(**{**GROWTH, "t0": -0.5}) is None


# --- the forcing demo -----------------------------------------------------------

FORCING = dict(
    amplitude=0.5, baseline=10.0, start=10.0, end=20.0, strength=2.0, group_idx=0
)


@pytest.mark.parametrize("pattern", ["seasonal", "trend", "pulse", "step", "custom"])
def test_the_demo_defaults_can_be_generated(pattern):
    assert forcing_inputs_problem(pattern, **FORCING) is None


@pytest.mark.parametrize(
    "pattern, field, label",
    [
        ("seasonal", "baseline", "Baseline Value"),
        ("trend", "start", "Start Value"),
        ("trend", "end", "End Value"),
        ("step", "group_idx", "Group Index"),
    ],
)
def test_each_cleared_forcing_field_is_named(pattern, field, label):
    problem = forcing_inputs_problem(pattern, **{**FORCING, field: None})
    assert problem == f"Enter a number for {label}."


def test_a_field_of_another_pattern_may_be_empty():
    assert forcing_inputs_problem("seasonal", **{**FORCING, "start": None}) is None
    assert forcing_inputs_problem("trend", **{**FORCING, "baseline": None}) is None


def test_the_group_index_is_a_whole_number_from_zero():
    assert "whole number" in forcing_inputs_problem(
        "step", **{**FORCING, "group_idx": 1.5}
    )
    assert "at least 0" in forcing_inputs_problem(
        "step", **{**FORCING, "group_idx": -1}
    )


# --- the pages use it before computing ---------------------------------------


def _function(page: str, name: str) -> ast.FunctionDef:
    tree = ast.parse((PAGES / page).read_text(encoding="utf-8"))
    found = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    assert len(found) == 1, name
    return found[0]


def _stops_on_a_problem(function: ast.FunctionDef, check: str) -> bool:
    """An ``if problem:`` right after the check, notifying and returning."""
    for node in ast.walk(function):
        if isinstance(node, ast.If) and ast.unparse(node.test) == "problem":
            body = ast.unparse(node)
            return "_notify_legacy(problem, type='warning'" in body and isinstance(
                node.body[-1], ast.Return
            )
    return False


@pytest.mark.parametrize(
    "page, effect, check",
    [
        ("multistanza.py", "calculate_stanzas", "growth_inputs_problem"),
        ("forcing_demo.py", "generate_forcing", "forcing_inputs_problem"),
    ],
)
def test_the_button_checks_its_fields_first(page, effect, check):
    function = _function(page, effect)
    source = ast.unparse(function)
    assert f"problem = {check}(" in source
    assert _stops_on_a_problem(function, check)
    # nothing is computed before the check
    assert source.index(f"problem = {check}(") < source.index("np.")


def test_the_growth_plot_waits_for_numbers_too():
    source = ast.unparse(_function("multistanza.py", "growth_plot"))
    assert "growth_inputs_problem(" in source
