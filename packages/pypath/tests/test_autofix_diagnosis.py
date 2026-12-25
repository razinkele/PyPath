"""The crash diagnosis reads each group's own numbers and names that group.

``diagnose_crash_causes`` walked the balanced model's arrays, which start
at 0, with the Ecosim numbers 1..n, and added up a prey's row of the diet
matrix where it meant a predator's column. Seen on the balanced Central
Baltic example: critical "incomplete diet" findings such as "Group 6
(meiozoobenthos): Diet sums to 0.065 < 1.0", where every consumer's diet
sums to 1. The model's first group was never looked at, and the first
detritus pool was looked at as a living group.
"""

import copy
import logging

import numpy as np
import pytest

from pypath.core.autofix import (
    autofix_parameters,
    diagnose_crash_causes,
    validate_and_fix_scenario,
)
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_scenario
from pypath.examples import load_example_model

EXAMPLES = ["Central_Baltic", "Curonian_Lagoon", "Lithuanian_Coast"]


def _balanced(name):
    logging.disable(logging.WARNING)
    try:
        params = load_example_model(name)
        model = rpath(params)
        return model, rsim_scenario(model, params, years=range(1, 3))
    finally:
        logging.disable(logging.NOTSET)


@pytest.fixture(scope="module")
def baltic():
    return _balanced("Central_Baltic")


@pytest.fixture
def model(baltic):
    return copy.deepcopy(baltic[0])


@pytest.fixture
def scenario(baltic):
    return copy.deepcopy(baltic[1])


def _of(issues, kind):
    return [i for i in issues if i["type"] == kind]


def _consumer(model) -> int:
    """Position of a consumer that is not the model's first group."""
    return next(g for g in range(1, model.NUM_LIVING) if model.QB[g] > 0)


@pytest.mark.parametrize("name", EXAMPLES)
def test_a_balanced_example_has_no_incomplete_diet(name):
    model, scenario = _balanced(name)
    found = diagnose_crash_causes(model, scenario.params)
    assert _of(found["critical"], "incomplete_diet") == []


def test_a_consumer_with_half_a_diet_is_the_one_reported(model, scenario):
    eater = _consumer(model)
    model.DC[:, eater] *= 0.5
    (issue,) = _of(
        diagnose_crash_causes(model, scenario.params)["critical"], "incomplete_diet"
    )
    assert issue["group"] == eater + 1  # its Ecosim number
    assert f"Group {eater + 1} ({model.Group[eater]})" in issue["message"]
    assert issue["diet_sum"] == pytest.approx(0.5, abs=0.001)


def test_the_first_group_is_looked_at(model, scenario):
    model.EE[0] = 1.4
    (issue,) = _of(
        diagnose_crash_causes(model, scenario.params)["critical"], "ee_too_high"
    )
    assert issue["group"] == 1
    assert f"Group 1 ({model.Group[0]})" in issue["message"]


def test_a_detritus_pool_is_not_a_living_group(model, scenario):
    model.EE[model.NUM_LIVING] = 1.7
    found = diagnose_crash_causes(model, scenario.params)
    assert _of(found["critical"], "ee_too_high") == []


def test_a_small_biomass_is_reported_for_its_own_group(model, scenario):
    number = 5
    assert scenario.params.B_BaseRef[number] > 0.001
    scenario.params.B_BaseRef[number] = 1e-5
    (issue,) = [
        i
        for i in _of(
            diagnose_crash_causes(model, scenario.params)["warnings"], "low_biomass"
        )
        if i["value"] == 1e-5
    ]
    assert issue["group"] == number
    assert f"Group {number} ({scenario.params.spname[number]})" in issue["message"]


def test_an_unusual_food_conversion_is_reported_for_its_own_group(model, scenario):
    eater = _consumer(model)
    before = _of(
        diagnose_crash_causes(model, scenario.params)["warnings"], "unrealistic_qb_pb"
    )
    model.QB[eater] = model.PB[eater] * 50.0
    after = _of(
        diagnose_crash_causes(model, scenario.params)["warnings"], "unrealistic_qb_pb"
    )
    new = [i for i in after if i["group"] not in {b["group"] for b in before}]
    (issue,) = new
    assert issue["group"] == eater + 1
    assert issue["ratio"] == pytest.approx(50.0)
    assert f"Group {eater + 1} ({model.Group[eater]})" in issue["message"]


def test_the_fixer_warns_of_the_first_group_too(model, scenario):
    model.EE[0] = 1.4
    _, result = autofix_parameters(model, scenario.params)
    assert result.success is False
    (warning,) = result.warnings
    assert f"Group 1 ({model.Group[0]})" in warning


def test_a_sound_scenario_is_valid(model, scenario):
    _, report = validate_and_fix_scenario(
        scenario, model, auto_fix=False, verbose=False
    )
    assert report["valid"] is True
    assert report["issues"] == []


def test_a_critical_issue_is_not_made_valid_by_fixing_something_else(model, scenario):
    """``valid`` was overwritten with whether the fixer had no warning of its
    own, and the fixer does not look at diets."""
    model.DC[:, _consumer(model)] *= 0.5  # critical, and not the fixer's to mend
    scenario.params.VV[3] = 50.0  # the fixer caps this
    fixed, report = validate_and_fix_scenario(
        scenario, model, auto_fix=True, verbose=False
    )
    assert report["fixes"], "nothing was fixed, so the case is not the one meant"
    assert _of(report["issues"], "incomplete_diet")
    assert report["valid"] is False


def test_the_diagnosis_changes_nothing(model, scenario):
    before_model, before_params = copy.deepcopy(model), copy.deepcopy(scenario.params)
    diagnose_crash_causes(model, scenario.params)
    assert np.array_equal(model.DC, before_model.DC)
    assert np.array_equal(scenario.params.VV, before_params.VV)
