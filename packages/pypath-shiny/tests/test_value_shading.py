"""Background shading of the diet and fisheries tables by value."""

import inspect

import numpy as np
import pandas as pd

from pypath_shiny.pages import ecopath
from pypath_shiny.pages.utils import (
    SHADE_ALPHA_MAX,
    SHADE_ALPHA_MIN,
    SHADE_DIET,
    value_shading_styles,
)


def _alpha(style):
    return float(style["style"]["background-color"].rsplit(",", 1)[1].rstrip(")"))


def test_diet_fractions_shade_linearly_from_zero_to_one():
    df = pd.DataFrame({"Group": ["a", "b", "c"], "Fish": [0.0, 0.5, 1.0]})
    styles = value_shading_styles(df, {"Fish": SHADE_DIET}, scale_max=1.0)
    assert [(s["rows"], s["cols"]) for s in styles] == [(1, 1), (2, 1)]  # 0 unshaded
    half, full = (_alpha(s) for s in styles)
    assert full == SHADE_ALPHA_MAX
    assert half == round((SHADE_ALPHA_MIN + SHADE_ALPHA_MAX) / 2, 3)


def test_catches_shade_by_square_root_of_the_table_maximum():
    df = pd.DataFrame(
        {"Group": ["a", "b"], "F_Land": [4.0, 1.0], "F_Disc": [None, 0.0]}
    )
    styles = value_shading_styles(
        df, {"F_Land": "1, 2, 3", "F_Disc": "4, 5, 6"}, sqrt=True
    )
    assert len(styles) == 2  # None and 0 unshaded
    top, small = (_alpha(s) for s in styles)
    assert top == SHADE_ALPHA_MAX
    expected = SHADE_ALPHA_MIN + (SHADE_ALPHA_MAX - SHADE_ALPHA_MIN) * np.sqrt(0.25)
    assert small == round(expected, 3)


def test_cells_already_styled_keep_their_style():
    df = pd.DataFrame({"Group": ["a"], "Fish": [0.4]})
    taken = [{"location": "body", "rows": 0, "cols": 1, "style": {}}]
    assert value_shading_styles(df, {"Fish": SHADE_DIET}, skip=taken) == []


def test_text_and_empty_tables_are_left_alone():
    df = pd.DataFrame({"Group": ["a"], "Fish": ["n/a"]})
    assert value_shading_styles(df, {"Fish": SHADE_DIET}) == []
    assert value_shading_styles(df, {"Missing": SHADE_DIET}) == []


def test_a_table_without_rows_has_no_shading():
    df = pd.DataFrame({"Group": [], "F_Land": [], "F_Disc": []})
    assert value_shading_styles(df, {"F_Land": "1, 2, 3", "F_Disc": "4, 5, 6"}) == []


def test_both_tables_use_the_shading():
    diet = inspect.getsource(ecopath.ecopath_server)
    assert "value_shading_styles(" in diet
    assert "SHADE_LANDINGS" in diet and "SHADE_DISCARDS" in diet
    # styles as a function of the data: Shiny shades again after an edit
    assert diet.count("def styles(data: pd.DataFrame)") == 2
