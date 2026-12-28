"""A mixotroph's type can be entered in the page's own form and is shown as it is.

The pre-balance check accepts a type between 0 and 1 (the share of a
mixotroph's production that is primary). Two places still treated the type
as a whole number: the "Create Parameter Template" form read every type
with ``int()`` and refused 0.5, and the tables showed the type as an
integer, so a balanced mixotroph of type 0.5 read "0", a consumer.
"""

import ast
from pathlib import Path

import pandas as pd
import pytest
from pypath.core.params import create_rpath_params

import pypath_shiny.pages as pages_pkg
from pypath_shiny.pages.validation import get_quick_fix_for_issue, parse_group_types
from pypath_shiny.services.gt_formatters import (
    format_params_table,
    format_results_summary,
)

ECOPATH_PAGE = Path(pages_pkg.__file__).parent / "ecopath.py"

# --- the form ------------------------------------------------------------------


def test_whole_types_stay_whole_numbers():
    types = parse_group_types(["1", "0", "2", "3"])
    assert types == [1, 0, 2, 3]
    assert all(isinstance(t, int) for t in types)


def test_whole_types_written_with_a_decimal_point_are_whole_too():
    assert parse_group_types(["1.0", "0.0"]) == [1, 0]
    assert all(isinstance(t, int) for t in parse_group_types(["1.0", "0.0"]))


def test_a_mixotroph_share_is_kept():
    assert parse_group_types(["1", "0.5", "0", "2"]) == [1, 0.5, 0, 2]


@pytest.mark.parametrize("bad", ["abc", "4", "-1", "1.5", "nan"])
def test_anything_else_is_refused_with_its_line(bad):
    with pytest.raises(ValueError) as error:
        parse_group_types(["1", "0", bad])
    message = str(error.value)
    assert f"line 3 ({bad!r})" in message
    assert "between 0 and 1" in message


def test_the_library_makes_a_template_from_what_the_form_gives():
    params = create_rpath_params(
        ["Phyto", "Mixo", "Det"], parse_group_types("1 0.5 2".split())
    )
    assert params.model["Type"].tolist() == [1, 0.5, 2]


def test_the_form_reads_its_types_with_it():
    tree = ast.parse(ECOPATH_PAGE.read_text(encoding="utf-8"))
    (create,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_create_params"
    ]
    source = ast.unparse(create)
    assert "types = parse_group_types(types_str)" in source
    assert "int(t)" not in source


def test_the_form_s_label_names_the_mixotroph():
    page = ECOPATH_PAGE.read_text(encoding="utf-8")
    label = page[page.index('"group_types",') :][:260]
    assert "between 0 and 1" in label and "mixotroph" in label


# --- the tables ----------------------------------------------------------------


def _type_cells(gt) -> list[str]:
    """Text of the Type column's cells in a rendered table (Type is column 2)."""
    html = gt.as_raw_html()
    body = html[html.index("<tbody") :]
    cells = []
    for row in body.split("<tr")[1:]:
        tds = row.split("<td")[1:]
        cells.append(tds[1].split(">", 1)[1].split("<", 1)[0].strip())
    return cells


FRAME = pd.DataFrame(
    {
        "Group": ["Phyto", "Mixo", "Fish", "Det"],
        "Type": [1.0, 0.5, 0.0, 2.0],
        "Biomass": [10.0, 5.0, 1.0, 50.0],
    }
)


@pytest.mark.parametrize("table", [format_results_summary, format_params_table])
def test_a_table_shows_a_mixotroph_s_share_and_whole_codes_as_before(table):
    assert _type_cells(table(FRAME)) == ["1", "0.5", "0", "2"]


def test_a_missing_type_is_blank_not_an_error():
    frame = FRAME.assign(Type=[1.0, None, 0.0, 2.0])
    assert _type_cells(format_results_summary(frame))[1] in ("", "—", "NA")


# --- the hints ------------------------------------------------------------------


def test_the_hint_for_an_invalid_type_names_the_mixotroph():
    hint = get_quick_fix_for_issue("Invalid group types found: [7]")
    assert "between 0 and 1" in hint


def test_the_hint_for_a_diet_sum_goes_by_the_group_s_type():
    hint = get_quick_fix_for_issue(
        "Diet columns do not sum to what their group's type calls for"
    )
    assert "sum to 1.0 for each predator" not in hint
    assert "consumer" in hint and "producer" in hint
