"""The optimisation demo's help says what can be tuned, and by what.

The help listed four kinds of parameter "you can optimize" (vulnerabilities,
search rates, feeding time, mortality rates), each with advice on when to
use it. The page's own run fits one number to a synthetic curve whatever is
chosen, and the library's optimiser, ``EcosimOptimizer``, tunes other
things: the vulnerability, and single entries of four parameter arrays that
it names ``VV_``, ``QQ_``, ``DD_`` and ``PB_``. It refuses the page's other
three kinds.
"""

import re
from types import SimpleNamespace

import numpy as np
import pytest
from pypath.core.optimization import EcosimOptimizer

from pypath_shiny.pages.optimization_demo import optimization_demo_ui

#: What ``param_bounds`` may name, with the array each name writes to.
TUNED = {
    "vulnerability": "VV",
    "VV_2": "VV",
    "QQ_2": "QQ",
    "DD_2": "DD",
    "PB_2": "PBopt",
}
#: The page's other three choices, by the select's own keys.
NOT_TUNED = ["search_rates", "Q0", "mortality"]


def _scenario():
    arrays = {name: np.ones(4) for name in set(TUNED.values())}
    return SimpleNamespace(params=SimpleNamespace(**arrays))


def _section():
    """The help between its "Parameters" and "Objective Functions" headings."""
    page = " ".join(str(optimization_demo_ui()).split())
    start = page.index("Parameters You Can Optimize")
    return page[start : page.index("Objective Functions", start)]


@pytest.mark.parametrize("name, array", TUNED.items())
def test_the_optimiser_tunes_what_the_help_names(name, array):
    scenario = _scenario()

    EcosimOptimizer._update_scenario_parameter(None, scenario, name, 7.0)

    assert 7.0 in getattr(scenario.params, array)
    written = name if name == "vulnerability" else name.split("_")[0] + "_"
    assert f"<code>{written}" in _section()


@pytest.mark.parametrize("name", NOT_TUNED)
def test_the_optimiser_refuses_the_page_s_other_choices(name):
    with pytest.raises(ValueError, match="Unknown parameter"):
        EcosimOptimizer._update_scenario_parameter(None, _scenario(), name, 7.0)


def test_a_group_s_q_b_cannot_be_tuned_and_the_help_says_so():
    """Ecosim's parameters hold no Q/B of a group. The optimiser's code for
    ``QB_`` writes to a field that does not exist (``AttributeError``), and
    refuses the name with a reason once that is corrected (``ValueError``)."""
    with pytest.raises((AttributeError, ValueError)):
        EcosimOptimizer._update_scenario_parameter(None, _scenario(), "QB_2", 7.0)

    assert "<code>QB_" not in _section()
    assert "neither is a group's Q/B" in _section().replace("&#x27;", "'")


def test_the_help_gives_no_advice_on_tuning_what_cannot_be_tuned():
    section = _section()

    headings = re.findall(r"<h4[^>]*>(.*?)</h4>", section, flags=re.S)
    assert headings == ["Vulnerabilities"]
    assert section.count("Use when") == 1
    assert "Search rates, feeding time and mortality rates are not among" in section


def test_the_help_says_what_the_choice_does_on_this_page():
    """One number is fitted to a synthetic curve, whatever is chosen."""
    section = _section()

    assert "synthetic" in section
    assert "whatever is chosen" in section
