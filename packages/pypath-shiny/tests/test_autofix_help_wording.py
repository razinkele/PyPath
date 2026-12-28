"""The Auto-fix help says what the code does.

The box has been off by default since capping the flows a balanced model is
built from was seen to move runs off their balance. The help behind "What
does autofix do?" and three other help panels still told the user it was on
by default and to keep it on, called the base flows "density dependence", and
showed a table of example results with no source.
"""

import ast
import html
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pypath.core.autofix import autofix_parameters

import pypath_shiny.pages as pages_pkg
from pypath_shiny.config import THRESHOLDS
from pypath_shiny.services import autofix_help

PAGE = Path(pages_pkg.__file__).parent / "ecosim.py"
SOURCE = PAGE.read_text(encoding="utf-8")


def _joined(source: str) -> str:
    """Source with adjacent string literals joined and whitespace collapsed."""
    return re.sub(r"\s+", " ", re.sub(r'"\s+f?"', "", source))


def _modal() -> str:
    """The help's text as the browser shows it: no tags, single spaces."""
    text = re.sub(r"<[^>]+>", " ", str(autofix_help.autofix_help_body()))
    return re.sub(r"\s+", " ", html.unescape(text))


PAGE_TEXT = _joined(SOURCE)


def _checkbox_default() -> bool:
    calls = [
        n
        for n in ast.walk(ast.parse(SOURCE))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "input_checkbox"
        and n.args
        and isinstance(n.args[0], ast.Constant)
        and n.args[0].value == "enable_autofix"
    ]
    assert len(calls) == 1
    return next(k.value.value for k in calls[0].keywords if k.arg == "value")


def test_no_help_tells_the_user_to_keep_it_on():
    assert _checkbox_default() is False
    for advice in (
        "enabled by default",
        "highly recommended",
        "keep enabled",
        "keep it enabled",
        "always enable autofix",
        "should be checked",
    ):
        assert advice not in PAGE_TEXT.lower(), advice


def test_the_help_states_the_default_the_checkbox_has():
    assert _checkbox_default() is False
    assert "It is off by default" in _modal()


def test_creating_a_scenario_is_not_said_to_apply_fixes_whatever_the_box():
    assert "this validates parameters and applies fixes" not in PAGE_TEXT
    assert "applies Auto-fix when that box is ticked" in PAGE_TEXT


def test_the_page_opens_this_help():
    assert "ui.modal( autofix_help_body()," in PAGE_TEXT


def test_qq_is_called_the_base_flow_it_is():
    assert "Density Dependence" not in PAGE_TEXT
    assert "QQ (base consumption flow of a link)" in _modal()


def test_the_help_says_what_it_costs():
    assert "the run no longer starts at the Ecopath balance" in _modal()


def test_the_example_results_without_a_source_are_gone():
    assert "75% reduction" not in PAGE_TEXT
    assert "Example results" not in _modal()


def test_the_tooltip_names_what_comes_from_the_balance():
    """DD does not: at the starting state its term is 1 whatever DD is."""
    assert "QQ and DD are derived from the balanced model" not in PAGE_TEXT
    assert "info_tip(autofix_tip())" in PAGE_TEXT
    tip = autofix_help.autofix_tip()
    assert "QQ and the reference biomass come from the balanced model" in tip
    assert tip.endswith("Off by default.")


def test_the_limits_in_the_help_are_the_ones_the_code_applies():
    """The page's numbers and the core's are written in two places."""
    n = 3
    model = SimpleNamespace(NUM_LIVING=n, EE=np.full(n + 2, 0.5), Group=["a"] * (n + 2))
    params = SimpleNamespace(
        VV=np.array([0.0, 2.0, 100.0]),
        QQ=np.array([0.0, 1.0, 100.0]),
        DD=np.array([1000.0, 0.1, 1.5]),
        B_BaseRef=np.array([1.0, 1e-6, 2.0, 3.0]),
    )
    fixed, _ = autofix_parameters(model, params)
    assert list(fixed.VV) == [0.0, 2.0, THRESHOLDS.vv_cap]
    assert list(fixed.QQ) == [0.0, 1.0, THRESHOLDS.qq_cap]
    assert list(fixed.B_BaseRef) == [1.0, THRESHOLDS.min_biomass, 2.0, 3.0]
    assert list(fixed.DD) == [autofix_help.HANDLING_SET_TO, 1.0, 1.5]
    # the default of 1000 is above the limit, so every link is changed
    assert autofix_help.HANDLING_BELOW < 1.5 < autofix_help.HANDLING_ABOVE < 1000.0
    assert (
        f"above {autofix_help.HANDLING_ABOVE:g} is set to "
        f"{autofix_help.HANDLING_SET_TO:g}, below {autofix_help.HANDLING_BELOW:g} to 1"
    ) in _modal()


def test_the_help_carries_the_limits():
    text = _modal()
    assert f"above {THRESHOLDS.vv_cap:g} is set to {THRESHOLDS.vv_cap:g}" in text
    assert f"above {THRESHOLDS.qq_cap:g} is set to {THRESHOLDS.qq_cap:g}" in text
    assert f"below {THRESHOLDS.min_biomass:g}" in text
