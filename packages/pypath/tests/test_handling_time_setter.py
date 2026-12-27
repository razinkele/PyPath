"""``set_handling_time`` says what its value does, and where it does nothing.

The value is Rpath's per-link handling term DD: a link's intake is multiplied
by DD / (DD - 1 + prey), prey being the prey's biomass relative to its base.
At the default 1000 the term stays at 1; toward 1 the intake stops following
the prey. Below 1 the term has no meaning: at 0 the link stops feeding, and
between 0 and 1 its denominator reaches 0 as the prey declines. The setter
documented "d = 0: maximum satiation effect".

Under the EwE rule set, the default for EwE, EwE-F and EcoBase models, a run
has no per-link handling term at all (docs/parity/deviations.md, row D5):
the setter took a value there and said nothing.
"""

import copy
import logging
import warnings

import numpy as np
import pytest

from pypath.core.adjustments import set_handling_time
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_run, rsim_scenario
from pypath.examples import load_example_model


def _scenario(rule):
    logging.disable(logging.WARNING)
    try:
        params = load_example_model("Central_Baltic")
        return rsim_scenario(
            rpath(params), params, years=range(1, 4), fast_group_rule=rule
        )
    finally:
        logging.disable(logging.NOTSET)


@pytest.fixture(scope="module")
def built():
    return {rule: _scenario(rule) for rule in ("rpath", "ewe")}


@pytest.fixture
def rpath_rule(built):
    return copy.deepcopy(built["rpath"])


@pytest.fixture
def ewe_rule(built):
    return copy.deepcopy(built["ewe"])


def _a_link(scenario):
    """(predator, prey) names of the first link between two groups."""
    p = scenario.params
    for link in range(1, p.NumPredPreyLinks + 1):
        if p.PreyFrom[link] > 0:
            return p.spname[int(p.PreyTo[link])], p.spname[int(p.PreyFrom[link])]
    raise AssertionError("the example has no link")


def _biomass(scenario):
    logging.disable(logging.WARNING)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return rsim_run(scenario, method="AB").out_Biomass
    finally:
        logging.disable(logging.NOTSET)


@pytest.mark.parametrize("value", [0.0, 0.5, 0.999, -1.0, np.nan, np.inf])
def test_a_value_below_one_is_refused(rpath_rule, value):
    predator, prey = _a_link(rpath_rule)
    before = rpath_rule.params.DD.copy()

    with pytest.raises(ValueError, match="1 or more"):
        set_handling_time(rpath_rule, predator, prey, value)

    assert np.array_equal(rpath_rule.params.DD, before)


@pytest.mark.parametrize("value", [1.0, 2.0, 1000.0])
def test_one_and_above_are_taken(rpath_rule, value):
    predator, prey = _a_link(rpath_rule)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        set_handling_time(rpath_rule, predator, prey, value)

    assert np.sum(rpath_rule.params.DD == value) >= 1


def test_under_the_ewe_rule_set_it_says_a_run_will_not_read_the_value(ewe_rule):
    predator, prey = _a_link(ewe_rule)

    with pytest.warns(UserWarning, match="EwE rule set") as caught:
        set_handling_time(ewe_rule, predator, prey, 2.0)

    assert len(caught) == 1
    assert "fast_group_rule" in str(caught[0].message)


def test_what_the_warning_says_is_true(built):
    """Handling time 2 on every link: nothing under the EwE rule set, and a
    different run under Rpath's."""
    changed = {}
    for rule in ("ewe", "rpath"):
        plain = copy.deepcopy(built[rule])
        handled = copy.deepcopy(built[rule])
        handled.params.DD[1:] = 2.0
        changed[rule] = not np.array_equal(_biomass(plain), _biomass(handled))

    assert changed == {"ewe": False, "rpath": True}
