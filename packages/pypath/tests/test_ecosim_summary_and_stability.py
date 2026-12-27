"""The Ecosim summary and stability check name the groups their numbers are of.

On the balanced Central Baltic example ``summarize_ecosim_output`` gave 23
names for 24 values, the first value being that of "Outside", so every name
was paired with its neighbour's numbers. ``check_ecosim_stability`` reported
"Group 23: Crashed to near zero", group 23 being the fleet, which has no
biomass, and ran the whole scenario whatever ``burn_years`` said.
"""

import copy
import logging

import numpy as np
import pytest

from pypath.core.adjustments import adjust_fishing
from pypath.core.analysis import check_ecosim_stability, summarize_ecosim_output
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_run, rsim_scenario
from pypath.examples import load_example_model

YEARS = 5


@pytest.fixture(scope="module")
def baltic():
    logging.disable(logging.WARNING)
    try:
        params = load_example_model("Central_Baltic")
        return rsim_scenario(rpath(params), params, years=range(1, YEARS + 1))
    finally:
        logging.disable(logging.NOTSET)


@pytest.fixture
def scenario(baltic):
    return copy.deepcopy(baltic)


@pytest.fixture(scope="module")
def output(baltic):
    return rsim_run(copy.deepcopy(baltic), method="RK4")


def _fished(scenario) -> int:
    """Ecosim number of a group the example's fleet catches."""
    out = rsim_run(copy.deepcopy(scenario), method="RK4", years=range(1, 2))
    return int(np.flatnonzero(out.annual_Catch[0] > 0)[0])


def _fish_hard(scenario, group_number: int, years) -> None:
    """Twenty times the group's base fishing mortality... as a forced rate."""
    adjust_fishing(scenario, "ForcedFRate", group_number - 1, list(years), 5.0)


# --- the summary --------------------------------------------------------------------

ARRAYS = (
    "biomass_start biomass_end biomass_min biomass_max biomass_mean biomass_cv "
    "biomass_change total_catch mean_annual_catch catch_cv"
).split()


def test_a_summary_has_a_name_for_every_value(baltic, output):
    summary = summarize_ecosim_output(output, baltic)
    for array in ARRAYS:
        assert len(getattr(summary, array)) == len(summary.group_names), array


def test_a_name_goes_with_the_numbers_of_its_own_group(baltic, output):
    """The arrays are numbered as the output's columns: 0 is "Outside"."""
    summary = summarize_ecosim_output(output, baltic)
    names = list(baltic.params.spname)
    assert summary.group_names == names[: output.annual_Biomass.shape[1]]
    for number in (1, 7, 20, 22):
        at = summary.group_names.index(names[number])
        assert summary.biomass_start[at] == output.annual_Biomass[0, number]
        assert summary.total_catch[at] == output.annual_Catch[:, number].sum()


def test_without_a_scenario_the_names_still_match_the_values(output):
    summary = summarize_ecosim_output(output)
    assert len(summary.group_names) == len(summary.biomass_start)
    assert summary.group_names[0] == "Outside"
    assert summary.group_names[7] == "Group_7"


# --- the stability check ------------------------------------------------------------


def test_a_fleet_is_not_a_crashed_group(scenario):
    result = check_ecosim_stability(scenario, burn_years=2)
    assert result["crashed_groups"] == []
    assert result["is_stable"] is True
    assert result["messages"] == ["Model is stable at equilibrium"]


def test_a_group_that_changes_is_reported_by_number_and_name(scenario):
    fished = _fished(scenario)
    _fish_hard(scenario, fished, range(1, YEARS + 1))
    result = check_ecosim_stability(scenario, burn_years=YEARS)
    assert fished in result["unstable_groups"]
    name = scenario.params.spname[fished]
    assert any(
        f"Group {fished} ({name})" in message for message in result["messages"]
    ), result["messages"]


def test_burn_years_is_how_long_the_check_runs(scenario):
    """Fishing that starts in year 4 cannot be seen in a check of 3 years."""
    fished = _fished(scenario)
    _fish_hard(scenario, fished, range(4, YEARS + 1))

    short = check_ecosim_stability(scenario, burn_years=3)
    assert short["years_run"] == 3
    assert fished not in short["unstable_groups"]

    whole = check_ecosim_stability(scenario, burn_years=YEARS)
    assert whole["years_run"] == YEARS
    assert fished in whole["unstable_groups"]


def test_a_scenario_shorter_than_burn_years_is_checked_over_its_length(scenario):
    result = check_ecosim_stability(scenario)  # burn_years=10, the scenario has 5
    assert result["years_run"] == YEARS
    assert any("5 years" in message for message in result["messages"])
    assert result["is_stable"] is True


@pytest.mark.parametrize("burn_years", [0, -3])
def test_a_check_of_no_years_is_refused(scenario, burn_years):
    with pytest.raises(ValueError, match="burn_years"):
        check_ecosim_stability(scenario, burn_years=burn_years)


def test_the_check_leaves_the_scenario_as_it_was(scenario):
    before = copy.deepcopy(scenario)
    check_ecosim_stability(scenario, burn_years=2)
    assert np.array_equal(scenario.start_state.Biomass, before.start_state.Biomass)
    assert np.array_equal(scenario.fishing.ForcedFRate, before.fishing.ForcedFRate)
