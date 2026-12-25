"""A run says which of the scenario's options it does not apply.

``set_parameter_ramp``, ``set_environmental_forcing`` and
``set_recruitment_model`` store what they are given on the scenario. A run
reads the scenario's forcing and fishing matrices and nothing else, so a
scenario with any of the three ran exactly as one without, in silence:
with 14 ramps, a forcing or 7 recruitment models on the Central Baltic
example every month of every group was the plain run's, on RK4, AB and
LSODA alike.

The run now does what it does for the other thing it cannot honour
(biomass forcing of a multi-stanza group): it warns, and the note goes
with its output.
"""

import copy
import warnings

import numpy as np
import pytest

from pypath.core.ecosim import rsim_run
from pypath.core.environmental_forcing import HabitatProductivity
from pypath.core.ramping import LinearRamp
from pypath.core.recruitment import RickerRecruitment


@pytest.fixture
def scenario(spatial_scenario):
    return spatial_scenario[0]


def _plain_run(scenario):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a plain scenario has nothing to say
        return rsim_run(copy.deepcopy(scenario), method="RK4")


def test_a_plain_scenario_runs_without_a_note(scenario):
    assert _plain_run(scenario).notes == []


def test_a_ramp_is_reported_and_changes_nothing(scenario):
    plain = _plain_run(scenario)
    scenario.set_parameter_ramp("Fish", "M2", LinearRamp(t0=0, v0=1.0, t1=5, v1=5.0))
    scenario.set_parameter_ramp("Zoo", "PB", LinearRamp(t0=0, v0=1.0, t1=5, v1=0.2))

    with pytest.warns(UserWarning, match="ramps.*not applied"):
        output = rsim_run(scenario, method="RK4")

    (note,) = output.notes
    assert "Fish.M2" in note and "Zoo.PB" in note
    assert np.array_equal(output.out_Biomass, plain.out_Biomass)


def test_an_environmental_forcing_is_reported_and_changes_nothing(scenario):
    plain = _plain_run(scenario)
    scenario.set_environmental_forcing(
        "warm years", HabitatProductivity(base_productivity=3.0)
    )

    with pytest.warns(UserWarning, match="environmental forcings.*not applied"):
        output = rsim_run(scenario, method="RK4")

    (note,) = output.notes
    assert "warm years" in note
    assert np.array_equal(output.out_Biomass, plain.out_Biomass)


def test_a_recruitment_model_that_was_never_applied_is_reported(scenario):
    plain = _plain_run(scenario)
    scenario.set_recruitment_model(
        "Fish", RickerRecruitment(alpha=0.8, beta=0.02, rmax=1.5)
    )

    with pytest.warns(UserWarning, match="recruitment models.*not applied"):
        output = rsim_run(scenario, method="RK4")

    (note,) = output.notes
    assert "Fish" in note and "apply_recruitment_to_forcing" in note
    assert np.array_equal(output.out_Biomass, plain.out_Biomass)


def test_a_recruitment_model_written_into_the_forcing_is_not_reported(scenario):
    """The model has a way into the run: the recruitment multipliers."""
    scenario.set_recruitment_model(
        "Fish", RickerRecruitment(alpha=0.8, beta=0.02, rmax=1.5)
    )
    for month in range(scenario.forcing.ForcedRecs.shape[0]):
        scenario.apply_recruitment_to_forcing(
            month_index=month, time=month / 12.0, ssb_by_group={"Fish": 2.0}
        )
    assert not np.all(scenario.forcing.ForcedRecs == 1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        output = rsim_run(scenario, method="RK4")

    assert output.notes == []


def test_every_integration_path_reports_it(scenario):
    scenario.set_parameter_ramp("Fish", "M2", LinearRamp(t0=0, v0=1.0, t1=5, v1=5.0))
    for method in ("RK4", "AB", "lsoda"):
        with pytest.warns(UserWarning, match="ramps.*not applied"):
            output = rsim_run(copy.deepcopy(scenario), method=method)
        assert len(output.notes) == 1, method


def test_the_spatial_run_reports_it_too(scenario, simple_ecospace):
    from pypath.spatial.integration import rsim_run_spatial

    ecospace = simple_ecospace
    scenario.set_parameter_ramp("Fish", "M2", LinearRamp(t0=0, v0=1.0, t1=5, v1=5.0))

    with pytest.warns(UserWarning, match="ramps.*not applied"):
        output = rsim_run_spatial(scenario, years=range(1, 2), ecospace=ecospace)

    assert any("Fish.M2" in note for note in output.notes)


# Options of Rpath's parameter list that a run stores and does not read
# (review A5.7), and the handling time under the EwE rule set (A5.3).


def test_burn_years_is_reported_and_changes_nothing(scenario):
    """Rpath ends a run whose biomass leaves SENSE_LIMIT during the burn-in
    years; this run has no such check."""
    plain = _plain_run(scenario)
    scenario.params.BURN_YEARS = 10

    with pytest.warns(UserWarning, match="BURN_YEARS.*not applied"):
        output = rsim_run(scenario, method="RK4")

    (note,) = output.notes
    assert "SENSE_LIMIT" in note
    assert np.array_equal(output.out_Biomass, plain.out_Biomass)


def test_the_note_gives_the_limits_the_burn_in_would_have_used(scenario):
    scenario.params.BURN_YEARS = 3
    scenario.params.SENSE_LIMIT = (0.5, 2.0)

    with pytest.warns(UserWarning, match="BURN_YEARS.*not applied"):
        output = rsim_run(scenario, method="RK4")

    (note,) = output.notes
    assert "BURN_YEARS (3)" in note and "SENSE_LIMIT (0.5, 2)" in note


@pytest.mark.parametrize("burn_years", [-1, 0])
def test_other_limits_without_burn_in_years_are_not_reported(scenario, burn_years):
    """Rpath reads SENSE_LIMIT during the burn-in years only: with none,
    it ignores the limits as this run does."""
    scenario.params.BURN_YEARS = burn_years
    scenario.params.SENSE_LIMIT = (0.5, 2.0)
    assert _plain_run(scenario).notes == []


def test_an_uncoupled_scenario_is_reported_and_changes_nothing(scenario):
    """Rpath's COUPLED = 0 makes each group its own production model."""
    plain = _plain_run(scenario)
    scenario.params.COUPLED = 0

    with pytest.warns(UserWarning, match="COUPLED.*not applied"):
        output = rsim_run(scenario, method="RK4")

    assert len(output.notes) == 1
    assert np.array_equal(output.out_Biomass, plain.out_Biomass)


@pytest.fixture(scope="module")
def baltic():
    import logging

    from pypath.core.ecopath import rpath
    from pypath.core.ecosim import rsim_scenario
    from pypath.examples import load_example_model

    logging.disable(logging.WARNING)
    try:
        params = load_example_model("Central_Baltic")
        model = rpath(params)
        return {
            rule: rsim_scenario(model, params, years=range(1, 4), fast_group_rule=rule)
            for rule in ("ewe", "rpath")
        }
    finally:
        logging.disable(logging.NOTSET)


def _quiet_run(scenario):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rsim_run(copy.deepcopy(scenario), method="RK4")


def test_handling_time_under_the_ewe_rule_set_is_reported(baltic):
    plain = _quiet_run(baltic["ewe"])
    handled = copy.deepcopy(baltic["ewe"])
    handled.params.DD[1:] = 2.0
    links = len(handled.params.DD) - 1

    with pytest.warns(UserWarning, match="handling time.*not applied") as caught:
        output = rsim_run(handled, method="RK4")

    notes = [n for n in output.notes if "handling time" in n]
    assert len(notes) == 1 and f"{links} links" in notes[0]
    assert "fast_group_rule" in notes[0]
    assert sum("handling time" in str(w.message) for w in caught) == 1
    assert np.array_equal(output.out_Biomass, plain.out_Biomass)


def test_handling_time_left_at_its_default_is_not_reported(baltic):
    assert not any("handling time" in n for n in _quiet_run(baltic["ewe"]).notes)


def test_handling_time_under_the_rpath_rule_set_is_applied_not_reported(baltic):
    plain = _quiet_run(baltic["rpath"])
    handled = copy.deepcopy(baltic["rpath"])
    handled.params.DD[1:] = 2.0

    output = _quiet_run(handled)

    assert not any("handling time" in n for n in output.notes)
    assert not np.array_equal(output.out_Biomass, plain.out_Biomass)
