"""A predator-prey link is addressed by its two groups, by name or position.

``set_vulnerability`` and ``set_handling_time`` looked a name up as the
group's position in the model and compared it with the link arrays, which
hold Ecosim numbers: one higher, because "Outside" is number 0. Over the 89
links of the Central Baltic example a call by name changed the link asked
for 0 times, another link 45 times, and raised 44 times.
"""

import copy
import logging

import numpy as np
import pytest

from pypath.core.adjustments import (
    adjust_group_parameter,
    set_handling_time,
    set_vulnerability,
)
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_scenario
from pypath.examples import load_example_model

SETTERS = [(set_vulnerability, "VV"), (set_handling_time, "DD")]


@pytest.fixture(scope="module")
def baltic():
    logging.disable(logging.WARNING)
    try:
        params = load_example_model("Central_Baltic")
        return rsim_scenario(rpath(params), params, years=range(1, 3))
    finally:
        logging.disable(logging.NOTSET)


@pytest.fixture
def scenario(baltic):
    return copy.deepcopy(baltic)


def _links(scenario):
    """(link, predator's Ecosim number, prey's Ecosim number), prey a group."""
    p = scenario.params
    return [
        (i, int(p.PreyTo[i]), int(p.PreyFrom[i]))
        for i in range(1, p.NumPredPreyLinks + 1)
        if p.PreyFrom[i] > 0
    ]


@pytest.mark.parametrize("setter, array", SETTERS)
def test_every_link_is_set_by_the_names_of_its_groups(scenario, setter, array):
    p = scenario.params
    names = list(p.spname)
    values = getattr(p, array)
    links = _links(scenario)
    assert len(links) > 50, "the example lost its links"
    for link, predator, prey in links:
        before = values.copy()
        setter(scenario, names[predator], names[prey], 77.0)
        changed = np.flatnonzero(values != before)
        assert list(changed) == [link], (
            f"asked for the link {names[predator]} eats {names[prey]} "
            f"(link {link}), changed {list(changed)}"
        )
        values[:] = before


@pytest.mark.parametrize("setter, array", SETTERS)
def test_a_position_addresses_the_link_its_names_do(scenario, setter, array):
    """An integer is the group's 0-based position in the model, as for
    ``adjust_fishing``, ``adjust_forcing`` and ``adjust_group_parameter``."""
    p = scenario.params
    values = getattr(p, array)
    link, predator, prey = _links(scenario)[7]
    setter(scenario, predator - 1, prey - 1, 77.0)
    assert values[link] == 77.0
    assert np.count_nonzero(values == 77.0) == 1


@pytest.mark.parametrize("setter, array", SETTERS)
def test_a_numpy_integer_is_a_position_too(scenario, setter, array):
    values = getattr(scenario.params, array)
    link, predator, prey = _links(scenario)[7]
    setter(scenario, np.int64(predator - 1), np.int64(prey - 1), 77.0)
    assert values[link] == 77.0


@pytest.mark.parametrize("setter, array", SETTERS)
def test_two_groups_with_no_link_are_refused(scenario, setter, array):
    p = scenario.params
    names = list(p.spname)
    linked = {(predator, prey) for _, predator, prey in _links(scenario)}
    predator, prey = next(
        (a, b)
        for a in range(1, p.NUM_LIVING + 1)
        for b in range(1, p.NUM_LIVING + 1)
        if (a, b) not in linked
    )
    before = getattr(p, array).copy()
    with pytest.raises(ValueError, match="No predator-prey link"):
        setter(scenario, names[predator], names[prey], 77.0)
    assert np.array_equal(getattr(p, array), before)


@pytest.mark.parametrize("setter, array", SETTERS)
def test_a_name_the_model_does_not_have_is_refused(scenario, setter, array):
    names = list(scenario.params.spname)
    with pytest.raises(ValueError, match="Nessie"):
        setter(scenario, "Nessie", names[1], 77.0)


@pytest.mark.parametrize("group", [-1, 10_000])
def test_a_position_outside_the_model_is_refused(scenario, group):
    """-1 used to address "Outside", the slot before the first group."""
    names = list(scenario.params.spname)
    with pytest.raises(ValueError, match="position"):
        set_vulnerability(scenario, group, names[1], 77.0)
    before = scenario.params.MzeroMort.copy()
    with pytest.raises(ValueError, match="position"):
        adjust_group_parameter(scenario, group, "MzeroMort", 0.5)
    assert np.array_equal(scenario.params.MzeroMort, before)


def test_outside_is_not_a_group(scenario):
    before = scenario.params.MzeroMort.copy()
    with pytest.raises(ValueError, match="Outside"):
        adjust_group_parameter(scenario, "Outside", "MzeroMort", 0.5)
    assert np.array_equal(scenario.params.MzeroMort, before)


def test_a_group_parameter_is_set_for_the_group_named(scenario):
    """It always was: the guard for the lookup the setters now share."""
    p = scenario.params
    names = list(p.spname)
    adjust_group_parameter(scenario, names[5], "MzeroMort", 0.123)
    assert p.MzeroMort[5] == 0.123
    adjust_group_parameter(scenario, 4, "MzeroMort", 0.456)
    assert p.MzeroMort[5] == 0.456
