"""Which years the annual catch table lists.

The table kept every fifth year only, so a run of 2 to 4 years had no row at
all, and the page then said "Run a simulation to see the annual catch." under
the catch plot of a run that had just finished. A longer run lost its first
year and, unless its length was a multiple of five, its last.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

import pypath_shiny.pages as pages_pkg
from pypath_shiny.services.catch_table import (
    EVERY_YEAR_UP_TO,
    annual_catch_frame,
    years_shown,
)

ECOSIM_PAGE = Path(pages_pkg.__file__).parent / "ecosim.py"


@pytest.mark.parametrize("n_years", [1, 2, 3, 4, 5, 12, EVERY_YEAR_UP_TO])
def test_a_short_run_lists_every_year(n_years):
    assert years_shown(n_years) == list(range(1, n_years + 1))


def test_a_long_run_lists_the_first_year_every_fifth_and_the_last():
    assert years_shown(52) == [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 52]


def test_a_long_run_that_ends_on_a_fifth_year_lists_it_once():
    assert years_shown(50) == [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]


def test_the_first_run_past_the_limit_is_thinned():
    n = EVERY_YEAR_UP_TO + 1
    shown = years_shown(n)
    assert shown[0] == 1 and shown[-1] == n
    assert len(shown) < n


def test_no_year_no_row():
    assert years_shown(0) == []


def _catch(n_years, n_groups=4):
    """annual_Catch as the engine gives it: a column for "Outside" first."""
    catch = np.arange(n_years * (n_groups + 1), dtype=float)
    return catch.reshape(n_years, n_groups + 1)


NAMES = ["Outside", "Cod", "Herring", "Sprat", "Detritus"]


def test_a_two_year_run_has_two_rows():
    frame = annual_catch_frame(_catch(2), NAMES, n_living=3)
    assert list(frame["Year"]) == [1, 2]


def test_the_frame_has_the_living_groups_and_their_catch():
    catch = _catch(3)
    frame = annual_catch_frame(catch, NAMES, n_living=3)
    assert list(frame.columns) == ["Year", "Cod", "Herring", "Sprat"]
    np.testing.assert_array_equal(
        frame[["Cod", "Herring", "Sprat"]].to_numpy(), catch[:, 1:4]
    )


def test_a_long_run_keeps_the_catch_of_the_years_it_lists():
    catch = _catch(52)
    frame = annual_catch_frame(catch, NAMES, n_living=3)
    assert list(frame["Year"]) == years_shown(52)
    last = frame[frame["Year"] == 52]
    np.testing.assert_array_equal(last[["Cod"]].to_numpy().ravel(), [catch[51, 1]])


def test_the_page_table_is_this_frame():
    tree = ast.parse(ECOSIM_PAGE.read_text(encoding="utf-8"))
    table = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "annual_catch_table"
    ]
    assert len(table) == 1
    calls = [
        n
        for n in ast.walk(table[0])
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "annual_catch_frame"
    ]
    assert len(calls) == 1
    # no thinning of its own left behind
    assert "% 5" not in ast.unparse(table[0])


def test_the_help_states_the_years_that_are_listed():
    text = " ".join(ECOSIM_PAGE.read_text(encoding="utf-8").split())
    assert "for every 5 years" not in text
    assert "{EVERY_YEAR_UP_TO} years" in text
