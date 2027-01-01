"""Integration tests for Fleet Dynamics with Ecosim."""

import warnings

import numpy as np
import pytest

from pypath.core.ecopath import rpath
from pypath.core.ecosim import RunCancelled, rsim_run, rsim_scenario
from pypath.core.fleet_dynamics import create_fleet_econ_params
from pypath.core.params import create_rpath_params


def _make_fleet_model():
    """Create a balanced model with 1 fleet for fleet dynamics testing.

    Groups: Phyto(1), Zoo(0), Fish(0), Det(2), Fleet(3)
    Fleet catches Fish with landing rate 0.5.
    """
    params = create_rpath_params(
        groups=["Phyto", "Zoo", "Fish", "Det", "Fleet"],
        types=[1, 0, 0, 2, 3],
    )
    params.model.loc[0, "Biomass"] = 10.0
    params.model.loc[0, "PB"] = 200.0
    params.model.loc[0, "EE"] = 0.8
    params.model.loc[1, "Biomass"] = 5.0
    params.model.loc[1, "PB"] = 50.0
    params.model.loc[1, "QB"] = 150.0
    params.model.loc[1, "EE"] = 0.9
    params.model.loc[2, "Biomass"] = 3.0
    params.model.loc[2, "PB"] = 10.0
    params.model.loc[2, "QB"] = 30.0
    params.model.loc[2, "EE"] = 0.9
    params.model.loc[3, "Biomass"] = 100.0
    params.model["BioAcc"] = 0.0
    params.model["Unassim"] = 0.2
    params.model.loc[0, "Unassim"] = 0.0
    params.model.loc[3, "Unassim"] = 0.0
    params.model.loc[4, "Unassim"] = 0.0
    params.model["Detritus"] = 1.0
    params.model.loc[3, "Detritus"] = 0.0
    params.model.loc[4, "Detritus"] = 0.0
    # Diet: Zoo eats Phyto, Fish eats Zoo
    params.diet["Zoo"] = [1.0, 0.0, 0.0, 0.0, 0.0]
    params.diet["Fish"] = [0.0, 1.0, 0.0, 0.0, 0.0]
    # Fleet catches Fish
    params.model.loc[2, "Fleet"] = 0.5
    return params


@pytest.mark.slow
class TestFleetDynamicsIntegration:
    def test_rsim_run_with_fleet_dynamics(self):
        """rsim_run returns output with .fleet_dynamics attribute."""
        params = _make_fleet_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rpath_result = rpath(params)
        scenario = rsim_scenario(rpath_result, params, years=range(1, 6))
        n_links = len(scenario.params.FishFrom)
        fd_params = create_fleet_econ_params(1, n_links)
        fd_params.price[:] = 10.0
        fd_params.cap_base_growth = np.array([0.3])
        fd_params.cap_depreciate = np.array([0.05])

        result = rsim_run(scenario, fleet_dynamics=fd_params)

        assert result.fleet_dynamics is not None
        assert result.fleet_dynamics.out_Effort.shape[1] == 1
        assert result.fleet_dynamics.annual_Effort.shape == (5, 1)
        assert len(result.fleet_dynamics.fleet_names) == 1

    def test_high_price_effort_increases(self):
        """High-price catch -> fleet effort increases over time."""
        params = _make_fleet_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rpath_result = rpath(params)
        scenario = rsim_scenario(rpath_result, params, years=range(1, 6))
        n_links = len(scenario.params.FishFrom)
        fd_params = create_fleet_econ_params(1, n_links)
        fd_params.price[:] = 100.0  # very high price -> very profitable
        fd_params.cap_base_growth = np.array([0.5])
        fd_params.cap_depreciate = np.array([0.05])

        result = rsim_run(scenario, fleet_dynamics=fd_params)

        effort = result.fleet_dynamics.out_Effort[:, 0]
        assert effort[-1] > effort[0]

    def test_zero_price_effort_decays(self):
        """Zero-price (no revenue) -> fleet effort decays toward floor."""
        params = _make_fleet_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rpath_result = rpath(params)
        scenario = rsim_scenario(rpath_result, params, years=range(1, 6))
        n_links = len(scenario.params.FishFrom)
        fd_params = create_fleet_econ_params(1, n_links)
        # price stays 0 (default) -> no revenue
        fd_params.cap_depreciate = np.array([0.2])

        result = rsim_run(scenario, fleet_dynamics=fd_params)

        effort = result.fleet_dynamics.out_Effort[:, 0]
        assert effort[-1] < effort[0]

    def test_no_fleet_dynamics_returns_none(self):
        """Without fleet_dynamics kwarg, output.fleet_dynamics is None."""
        params = _make_fleet_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rpath_result = rpath(params)
        scenario = rsim_scenario(rpath_result, params, years=range(1, 3))

        result = rsim_run(scenario)
        assert result.fleet_dynamics is None

    def test_result_shapes(self):
        """Output arrays have correct shapes."""
        params = _make_fleet_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rpath_result = rpath(params)
        n_years = 3
        scenario = rsim_scenario(rpath_result, params, years=range(1, n_years + 1))
        n_links = len(scenario.params.FishFrom)
        fd_params = create_fleet_econ_params(1, n_links)

        result = rsim_run(scenario, fleet_dynamics=fd_params)

        n_months = n_years * 12
        assert result.fleet_dynamics.out_Effort.shape == (n_months + 1, 1)
        assert result.fleet_dynamics.out_Revenue.shape == (n_months + 1, 1)
        assert result.fleet_dynamics.annual_Effort.shape == (n_years, 1)
        assert result.fleet_dynamics.annual_Profit.shape == (n_years, 1)


def test_a_new_quota_year_reopens_closed_links_in_its_first_month():
    """A TAC closes the Fish link within year 1 (about 0.04 caught a month
    against a TAC of 0.1). The quota year restarts in month 13: the link fishes
    again from that month on, its F applied and its catch counted."""
    params = _make_fleet_model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenario = rsim_scenario(rpath(params), params, years=range(1, 3))
    n_links = len(scenario.params.FishFrom)
    fd_params = create_fleet_econ_params(1, n_links)
    fd_params.tac = np.zeros((1, scenario.params.NUM_GROUPS))
    fd_params.tac[0, 2] = 0.1  # Fish (group 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = rsim_run(scenario, fleet_dynamics=fd_params, method="RK4")
    fish = 3
    assert out.out_FishMort[12, fish] == 0.0  # closed by the TAC in year 1
    assert out.out_FishMort[13, fish] > 0.0
    assert out.out_Catch[13, fish] > 0.0


def test_a_run_with_fleet_dynamics_leaves_the_scenarios_effort_as_it_was():
    """The dynamics set the fleet's effort month by month (here it grows: the
    catch sells well), and the run fishes at it. That effort is the run's own:
    the scenario's ForcedEffort is the caller's, which a later run of the same
    scenario reads, so it comes out of the run as it went in."""
    params = _make_fleet_model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenario = rsim_scenario(rpath(params), params, years=range(1, 3))
    n_links = len(scenario.params.FishFrom)
    fd_params = create_fleet_econ_params(1, n_links)
    fd_params.price[:] = 100.0
    fd_params.cap_base_growth = np.array([0.5])
    fd_params.cap_depreciate = np.array([0.05])
    effort_before = scenario.fishing.ForcedEffort.copy()

    out = rsim_run(scenario, fleet_dynamics=fd_params, method="RK4")

    fish = 3
    effort = out.fleet_dynamics.out_Effort[:, 0]
    assert effort[-1] > effort[0]
    # the run fishes at the dynamics' effort: month m + 1 at the effort set at
    # the end of month m
    np.testing.assert_allclose(
        out.out_FishMort[2:, fish], out.out_FishMort[0, fish] * effort[1:-1], rtol=1e-12
    )
    np.testing.assert_array_equal(scenario.fishing.ForcedEffort, effort_before)


def test_a_run_with_a_tac_leaves_the_scenarios_fishq_as_it_was():
    """A TAC closes the Fish link when the year's catch reaches it, in both
    quota years here, so the run ends with the link closed. The closed link is
    the run's own: the scenario's FishQ is the caller's, which a later run of
    the same scenario reads, so it comes out of the run as it went in."""
    params = _make_fleet_model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenario = rsim_scenario(rpath(params), params, years=range(1, 3))
    n_links = len(scenario.params.FishFrom)
    fd_params = create_fleet_econ_params(1, n_links)
    fd_params.tac = np.zeros((1, scenario.params.NUM_GROUPS))
    fd_params.tac[0, 2] = 0.1  # Fish (group 3)
    fishq_before = scenario.params.FishQ.copy()

    out = rsim_run(scenario, fleet_dynamics=fd_params, method="RK4")

    fish = 3
    # the TAC closed the link in this run, and it is closed at the run's end
    assert out.out_FishMort[1, fish] > 0.0
    assert out.out_FishMort[-1, fish] == 0.0
    np.testing.assert_array_equal(scenario.params.FishQ, fishq_before)


def test_a_run_stopped_with_the_link_closed_leaves_the_scenarios_fishq_as_it_was():
    """A run stopped by its on_month callback ends in RunCancelled after the
    month it was stopped in, so nothing meant for the end of a run runs. This
    one is stopped after month 6, with the Fish link closed by the TAC: the
    whole run of a twin scenario shows it closed in that month. The scenario's
    FishQ comes out of it as it went in."""
    params = _make_fleet_model()
    twin_params = _make_fleet_model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenario = rsim_scenario(rpath(params), params, years=range(1, 3))
        twin = rsim_scenario(rpath(twin_params), twin_params, years=range(1, 3))
    n_links = len(scenario.params.FishFrom)
    fd_params = create_fleet_econ_params(1, n_links)
    fd_params.tac = np.zeros((1, scenario.params.NUM_GROUPS))
    fd_params.tac[0, 2] = 0.1  # Fish (group 3)
    fishq_before = scenario.params.FishQ.copy()

    whole = rsim_run(twin, fleet_dynamics=fd_params, method="RK4")
    with pytest.raises(RunCancelled):
        rsim_run(
            scenario,
            fleet_dynamics=fd_params,
            method="RK4",
            on_month=lambda month, n_months: month == 6,
        )

    fish = 3
    # the twin's whole run: the link fished in month 1, and the TAC had closed
    # it by month 6, the month the run above was stopped after
    assert whole.out_FishMort[1, fish] > 0.0
    assert whole.out_FishMort[6, fish] == 0.0
    np.testing.assert_array_equal(scenario.params.FishQ, fishq_before)
