"""The calibration entry points fit the group they are given.

Each took a group by a number with a meaning of its own, and none said so
where it mattered:

- ``PestCalibrator`` documents an observation's ``group_index`` as 0-based
  and read that column of the run's biomass, where column 0 is "Outside":
  every observation was compared with its neighbour's biomass. Its update
  also had the wrong sign, so a fit moved away from the data.
- ``EcosimOptimizer`` takes Ecosim numbers (1 is the first group) and
  titled its plots with the next group's name. Its ``QB_<n>`` parameter
  wrote a field Ecosim parameters do not have.
- ``EweTimeSeriesCollection.to_observed_dict`` is "compatible with
  EcosimOptimizer" and keyed by 0-based positions.
"""

import copy
import logging

import numpy as np
import pytest

from pypath.core import optimization
from pypath.core.adjustments import adjust_fishing, set_vulnerability
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_run, rsim_scenario
from pypath.core.pest_calibration import (
    PestCalibrator,
    PestObservation,
    PestParameter,
)
from pypath.core.timeseries import (
    DATTYPE_ABS_BIOMASS,
    EweTimeSeries,
    EweTimeSeriesCollection,
)

FISH = 2  # position of "Fish" in the five-group model of conftest.py


@pytest.fixture
def five_groups(spatial_scenario):
    """(balanced model, its parameters) of the five-group model."""
    params = spatial_scenario[1]
    return rpath(params, debug=False), params


# --- PestCalibrator -----------------------------------------------------------------


@pytest.mark.parametrize("position", [0, 1, FISH, 3])
def test_an_observation_is_compared_with_its_own_groups_biomass(five_groups, position):
    model, params = five_groups
    output = rsim_run(rsim_scenario(model, params, years=range(1, 4)), method="RK4")
    observation = PestObservation(
        name="b", value=1.0, group_index=position, time_year=1.0
    )
    predicted = PestCalibrator(model, params)._extract_prediction(output, observation)
    # the run's columns are Ecosim numbers: the group at a position is one on
    assert predicted == output.out_Biomass[12, position + 1]


def _fished_harder(base, parmvec):
    """The scenario with more fishing on Fish and one vulnerability to fit."""
    scenario = copy.deepcopy(base)
    adjust_fishing(scenario, "ForcedFRate", "Fish", list(range(1, 21)), 0.6)
    set_vulnerability(scenario, "Fish", "Zoo", float(parmvec[0]))
    return scenario


def test_a_fit_moves_toward_the_data(five_groups):
    model, params = five_groups
    truth, start = 4.0, 2.0
    base = rsim_scenario(model, params, years=np.arange(1, 21))
    data = rsim_run(_fished_harder(base, [truth]), method="RK4")

    calibrator = PestCalibrator(model, params)
    calibrator.add_parameter(
        PestParameter(name="vv", initial=start, lower=1.01, upper=10.0)
    )
    for year in (3, 6, 9, 12, 15, 18):
        calibrator.add_observation(
            PestObservation(
                name=f"fish_{year}",
                value=float(data.out_Biomass[year * 12, FISH + 1]),
                group_index=FISH,
                time_year=float(year),
            )
        )
    start_ssr, _, _ = calibrator._evaluate_residuals_and_jacobian(
        _fished_harder, base, np.array([start])
    )
    assert start_ssr > 0, "the data do not tell the start from the truth"

    logging.disable(logging.WARNING)
    try:
        result = calibrator.calibrate(_fished_harder, max_iterations=6, verbose=False)
    finally:
        logging.disable(logging.NOTSET)

    fitted = result.best_params["vv"]
    assert abs(fitted - truth) < abs(start - truth), (
        f"started at {start}, the data were made with {truth}, ended at {fitted}"
    )
    assert result.sum_of_squared_residuals < start_ssr


def test_an_observation_that_is_not_a_biomass_is_refused(five_groups):
    """Every observation is compared with a biomass: a catch would be too."""
    model, params = five_groups
    calibrator = PestCalibrator(model, params)
    with pytest.raises(ValueError, match="biomass"):
        calibrator.add_observation(
            PestObservation(name="c", value=0.5, o_type="catch", group_index=FISH)
        )
    assert calibrator.pest_observations == []


def test_a_weight_counts_in_the_step_as_in_the_misfit(five_groups):
    """A residual is scaled by the root of its weight; so is its Jacobian row.

    The rows were left unscaled, so the normal equations mixed weighted
    residuals with unweighted sensitivities.
    """
    model, params = five_groups
    base = rsim_scenario(model, params, years=np.arange(1, 21))

    def at(weight):
        calibrator = PestCalibrator(model, params)
        calibrator.add_parameter(
            PestParameter(name="vv", initial=2.0, lower=1.01, upper=10.0)
        )
        calibrator.add_observation(
            PestObservation(
                name="fish", value=1.0, weight=weight, group_index=FISH, time_year=9.0
            )
        )
        return calibrator._evaluate_residuals_and_jacobian(
            _fished_harder, base, np.array([2.0])
        )

    _, residuals_1, jacobian_1 = at(1.0)
    _, residuals_4, jacobian_4 = at(4.0)
    assert jacobian_1[0, 0] != 0
    assert residuals_4[0] == pytest.approx(2.0 * residuals_1[0])
    assert jacobian_4[0, 0] == pytest.approx(2.0 * jacobian_1[0, 0])


# --- EcosimOptimizer ----------------------------------------------------------------


@pytest.mark.parametrize("name", ["vulnerability", "VV_1", "QQ_5", "DD_2", "PB_3"])
def test_the_parameters_the_optimiser_can_set_pass(name):
    optimization.check_parameter_names([name])


def test_a_qb_parameter_is_refused_and_says_why():
    """It wrote ``params.QBopt``, which Ecosim parameters do not have."""
    with pytest.raises(ValueError, match="QB_3.*consumption"):
        optimization.check_parameter_names(["VV_1", "QB_3"])


@pytest.mark.parametrize("name", ["vv_1", "VV_x", "Biomass_2", ""])
def test_a_name_the_optimiser_does_not_know_is_refused(name):
    with pytest.raises(ValueError, match="Unknown parameter"):
        optimization.check_parameter_names([name])


@pytest.mark.parametrize("name", ["VV_1", "QQ_1", "DD_1", "PB_1", "PB_3"])
def test_a_number_inside_the_model_passes(five_groups, name):
    model, params = five_groups
    scenario = rsim_scenario(model, params, years=range(1, 3))
    optimization.check_parameter_numbers([name, "vulnerability"], scenario.params)


@pytest.mark.parametrize(
    "name, what",
    [
        ("VV_0", "links"),  # entry 0 of the link arrays is a placeholder
        ("QQ_99", "links"),
        ("DD_99", "links"),
        ("PB_0", "groups"),  # "Outside"
        ("PB_4", "groups"),  # the detritus group: no production rate
        ("PB_99", "groups"),
    ],
)
def test_a_number_outside_the_model_is_refused(five_groups, name, what):
    """``PB_99`` ended the first simulation with a bare IndexError."""
    model, params = five_groups
    scenario = rsim_scenario(model, params, years=range(1, 3))
    with pytest.raises(ValueError, match=f"{name}.*{what}"):
        optimization.check_parameter_numbers([name], scenario.params)


def test_a_plot_is_titled_with_the_group_it_shows(five_groups):
    """Observed data are keyed by Ecosim number; the model's names start at 0."""
    model, _ = five_groups
    assert optimization.observed_group_name(model, FISH + 1) == "Fish"
    assert optimization.observed_group_name(model, 1) == "Phyto"


def test_parameters_are_checked_before_anything_is_run(five_groups):
    pytest.importorskip("skopt")
    model, params = five_groups
    optimizer = optimization.EcosimOptimizer(
        model, params, {FISH + 1: np.full(5, 2.0)}, years=range(1, 6), verbose=False
    )
    with pytest.raises(ValueError, match="QB_3"):
        optimizer.optimize({"QB_3": (1.0, 5.0)}, n_calls=5, n_initial_points=2)
    with pytest.raises(ValueError, match="PB_99"):
        optimizer.optimize({"PB_99": (1.0, 5.0)}, n_calls=5, n_initial_points=2)
    assert optimizer.n_calls == 0


# --- observed series for the optimiser ----------------------------------------------


@pytest.fixture
def observed():
    return EweTimeSeriesCollection(
        series=[
            EweTimeSeries(1, "first group", DATTYPE_ABS_BIOMASS, 0, None, np.ones(3)),
            EweTimeSeries(2, "fourth group", DATTYPE_ABS_BIOMASS, 3, None, np.ones(3)),
        ]
    )


def test_series_are_keyed_by_position_as_documented(observed):
    assert sorted(observed.to_observed_dict(3)) == [0, 3]


def test_series_can_be_keyed_as_the_optimiser_takes_them(observed):
    """``EcosimOptimizer`` reads key ``k`` from column ``k`` of the run."""
    keyed = observed.to_observed_dict(3, numbering="ecosim")
    assert sorted(keyed) == [1, 4]
    assert np.array_equal(keyed[1], np.ones(3))


def test_another_numbering_is_refused(observed):
    with pytest.raises(ValueError, match="numbering"):
        observed.to_observed_dict(3, numbering="one-based")
