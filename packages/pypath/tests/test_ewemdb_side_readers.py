"""The readers of a database's side tables, on the columns EwE writes.

Ecotracer, fleet dynamics, protected areas and mediation each had a reader
that was only ever run on tables made up for its tests. The databases here
are bundles of CSV tables with EwE's own column names, and with group and
fleet ids that are not 1, 2, 3: an id is a key, not a position.
"""

import zipfile

import numpy as np
import pandas as pd
import pytest

from pypath.io.ewemdb import EwEDatabaseError, read_ecotracer, read_fleet_dynamics

# Three groups: by Sequence they are Algae, Zooplankton, Detritus
GROUPS = {
    "GroupID": [20, 10, 30],
    "GroupName": ["Zooplankton", "Algae", "Detritus"],
    "Sequence": [2, 1, 3],
    "Type": [0, 1, 2],
}


def _database(tmp_path, **tables):
    """A database with the given tables (EcopathGroup unless given)."""
    path = tmp_path / "model.ewecsv.zip"
    tables = {"EcopathGroup": GROUPS, **tables}
    with zipfile.ZipFile(path, "w") as archive:
        for name, table in tables.items():
            archive.writestr(f"{name}.csv", pd.DataFrame(table).to_csv(index=False))
    return str(path)


# --- Ecotracer ----------------------------------------------------------------

TRACER_SCENARIOS = {
    "ScenarioID": [4, 7],
    "ScenarioName": ["Caesium", "Mercury"],
    "Czero": [0.5, 0.0],
    "Cinflow": [0.1, 0.0],
    "Coutflow": [0.0, 0.0],
    "Cdecay": [0.05, 0.2],
}
TRACER_GROUPS = {
    "ScenarioID": [4, 4, 7],
    "EcopathGroupID": [30, 20, 10],
    "Czero": [7.0, 2.0, 9.0],
    "Cimmig": [0.0, 0.3, 0.0],
    "Cenv": [0.0, 0.4, 0.0],
    "Cdecay": [0.05, 0.6, 0.2],
    "CassimProp": [1.0, 0.8, 0.5],
    "CmetabolismRate": [0.0, 0.01, 0.0],
}


def test_a_tracer_row_goes_to_the_group_its_id_names(tmp_path):
    """The row was placed at "id minus one": for ids 20 and 30 in a model
    of three groups that is nowhere, and the row was dropped."""
    path = _database(
        tmp_path,
        EcotracerScenario=TRACER_SCENARIOS,
        EcotracerScenarioGroup=TRACER_GROUPS,
    )

    params = read_ecotracer(path, n_groups=3)

    np.testing.assert_allclose(params.czero, [0.5, 2.0, 7.0])  # Algae, Zoo, Det
    np.testing.assert_allclose(params.cenv, [0.0, 0.4, 0.0])
    np.testing.assert_allclose(params.cassim, [1.0, 0.8, 1.0])
    np.testing.assert_allclose(params.cmetab, [0.0, 0.01, 0.0])


def test_the_tracer_scenario_asked_for_is_read(tmp_path):
    """Every scenario's group rows were laid over one another."""
    path = _database(
        tmp_path,
        EcotracerScenario=TRACER_SCENARIOS,
        EcotracerScenarioGroup=TRACER_GROUPS,
    )

    mercury = read_ecotracer(path, n_groups=3, scenario=7)

    np.testing.assert_allclose(mercury.czero, [9.0, 0.0, 0.0])
    np.testing.assert_allclose(mercury.cdecay, [0.2, 0.2, 0.2])
    np.testing.assert_allclose(mercury.cassim, [0.5, 1.0, 1.0])


def test_a_tracer_scenario_the_database_does_not_have_is_an_error(tmp_path):
    path = _database(
        tmp_path,
        EcotracerScenario=TRACER_SCENARIOS,
        EcotracerScenarioGroup=TRACER_GROUPS,
    )

    with pytest.raises(EwEDatabaseError, match="scenario 5.*4, 7"):
        read_ecotracer(path, n_groups=3, scenario=5)


def test_a_database_without_tracer_tables_gives_the_defaults(tmp_path):
    params = read_ecotracer(_database(tmp_path), n_groups=3)

    np.testing.assert_array_equal(params.czero, 0.0)
    np.testing.assert_array_equal(params.cassim, 1.0)


def test_a_database_that_cannot_be_read_is_not_a_model_without_tracer(tmp_path):
    """It gave the defaults: a missing file read as "no tracer anywhere"."""
    with pytest.raises((EwEDatabaseError, FileNotFoundError)):
        read_ecotracer(str(tmp_path / "missing.eweaccdb"), n_groups=3)


def test_a_tracer_row_of_a_group_the_model_does_not_have_is_reported(tmp_path, caplog):
    rows = {**TRACER_GROUPS, "EcopathGroupID": [30, 99, 10]}
    path = _database(
        tmp_path, EcotracerScenario=TRACER_SCENARIOS, EcotracerScenarioGroup=rows
    )

    with caplog.at_level("WARNING", logger="pypath.io.ewemdb"):
        params = read_ecotracer(path, n_groups=3)

    np.testing.assert_allclose(params.czero, [0.5, 0.5, 7.0])
    assert "99" in caplog.text and "Ecotracer" in caplog.text


# --- fleet dynamics -----------------------------------------------------------

# Two fleets, Trawl then Gillnet; their ids are 5 and 3. A fleet's costs are
# what EwE stores: percentages of the value it lands
FLEETS = {
    "FleetID": [5, 3],
    "FleetName": ["Trawl", "Gillnet"],
    "Sequence": [1, 2],
    "FixedCost": [10.0, 0.0],
    "VariableCost": [40.0, 30.0],
    "SailingCost": [20.0, 5.0],
}
# The Trawl lands and discards Zooplankton (id 20); the Gillnet lands it too,
# and lands Detritus (id 30)
CATCHES = {
    "GroupID": [20, 20, 30],
    "FleetID": [5, 3, 3],
    "Landing": [1.0, 0.5, 0.2],
    "Discards": [0.4, 0.1, 0.0],
    "DiscardMortality": [1.0, 1.0, 1.0],
    "Price": [2.0, 3.5, 0.7],
}
SCENARIO_FLEETS = {
    "ScenarioID": [1, 1, 2, 2],
    "EcopathFleetID": [5, 3, 5, 3],
    "FleetID": [1, 2, 3, 4],
    "FishRateShapeID": [0, 0, 0, 0],
    "Epower": [3.0, 3.0, 3.0, 3.0],
    "PCapBase": [0.5, 0.5, 0.5, 0.5],
    "CapDepreciate": [0.06, 0.07, 0.5, 0.5],
    "CapBaseGrowth": [0.2, 0.3, 0.9, 0.9],
}
# What EwE keeps of quotas: each fleet's share of a group's quota
QUOTAS = {
    "ScenarioID": [1, 1],
    "EcosimGroupID": [2, 2],
    "FleetID": [5, 3],
    "Quota": [0.0, 0.0],
    "Fweight": [0.0, 0.0],
    "QuotaShare": [0.7, 0.3],
}
# The fishing links of a scenario of this model, as RsimParams holds them.
# Index 0 is not a link. A link takes a group (its place: 2 is Zooplankton)
# through a gear (the fleet's place after the three groups: 4 is the Trawl)
LINKS = {
    "FishFrom": [0, 2, 2, 2, 2, 3],
    "FishThrough": [0, 4, 4, 5, 5, 5],
    "FishTo": [0, 0, 3, 0, 0, 0],  # 3: discards that go to Detritus
    "FishDiscard": [False, False, True, False, True, False],
}


def _fleet_dynamics(path, links=None, **more):
    links = LINKS if links is None else links
    return read_fleet_dynamics(
        path,
        n_fleets=2,
        n_links=len(links["FishFrom"]),
        n_groups=3,
        fleet_ids=[5, 3],
        fishing_links=links,
        **more,
    )


def test_a_landing_gets_the_price_of_its_group_in_its_fleet(tmp_path):
    """A price was looked up by the group's place as if it were its id, in
    the first fleet that sells the group, and given to discards as well."""
    path = _database(tmp_path, EcopathFleet=FLEETS, EcopathCatch=CATCHES)

    params = _fleet_dynamics(path)

    np.testing.assert_allclose(params.price, [0.0, 2.0, 0.0, 3.5, 0.0, 0.7])


def test_without_the_discard_marks_a_link_to_outside_is_a_landing(tmp_path):
    path = _database(tmp_path, EcopathFleet=FLEETS, EcopathCatch=CATCHES)
    links = {k: v for k, v in LINKS.items() if k != "FishDiscard"}

    params = _fleet_dynamics(path, links)

    np.testing.assert_allclose(params.price, [0.0, 2.0, 0.0, 3.5, 3.5, 0.7])


def test_links_that_do_not_say_where_the_catch_goes_are_refused(tmp_path):
    path = _database(tmp_path, EcopathFleet=FLEETS, EcopathCatch=CATCHES)
    links = {k: LINKS[k] for k in ("FishFrom", "FishThrough")}

    with pytest.raises(ValueError, match="FishDiscard"):
        _fleet_dynamics(path, links)


def test_a_cost_is_a_share_of_the_value_the_fleet_lands(tmp_path):
    """EwE stores a fleet's costs as percentages of the value of its landings
    (cEcoPathModel: cost = value * CostPct / 100). They were read as money:
    80 against a catch worth 2, and no fleet could ever make a profit."""
    path = _database(tmp_path, EcopathFleet=FLEETS, EcopathCatch=CATCHES)

    params = _fleet_dynamics(path)

    # EwE counts the landings of living groups: not the Gillnet's Detritus
    value = np.array([1.0 * 2.0, 0.5 * 3.5])
    np.testing.assert_allclose(params.fixed_cost, value * [0.10, 0.0])  # a year
    np.testing.assert_allclose(params.variable_cost, value * [0.40, 0.30] / 12)
    np.testing.assert_allclose(params.sailing_cost, value * [0.20, 0.05] / 12)
    # A month at the base effort, as fleet_dynamics_step counts it, costs the
    # fleet that share of a month's landings
    month = params.fixed_cost / 12 + params.variable_cost + params.sailing_cost
    np.testing.assert_allclose(month, value / 12 * [0.70, 0.35])


def test_the_capacity_rates_are_those_of_one_scenario(tmp_path):
    """Every scenario's rows were laid over one another: the last one won."""
    path = _database(
        tmp_path,
        EcopathFleet=FLEETS,
        EcosimScenarioFleet=SCENARIO_FLEETS,
        EcosimScenarioQuota=QUOTAS,
    )

    params = _fleet_dynamics(path)

    np.testing.assert_allclose(params.cap_depreciate, [0.06, 0.07])
    np.testing.assert_allclose(params.cap_base_growth, [0.2, 0.3])
    # EwE's Epower is the power of income in its own effort response, not
    # the power of capacity that eff_power is; and EwE stores quota shares,
    # not catches
    np.testing.assert_allclose(params.eff_power, [1.0, 1.0])
    assert params.tac is None


def test_the_capacity_rates_of_the_scenario_asked_for_are_read(tmp_path):
    path = _database(tmp_path, EcopathFleet=FLEETS, EcosimScenarioFleet=SCENARIO_FLEETS)

    params = _fleet_dynamics(path, scenario=2)

    np.testing.assert_allclose(params.cap_depreciate, [0.5, 0.5])
    np.testing.assert_allclose(params.cap_base_growth, [0.9, 0.9])


def test_a_database_that_cannot_be_read_is_not_a_fishery_without_costs(tmp_path):
    with pytest.raises((EwEDatabaseError, FileNotFoundError)):
        _fleet_dynamics(str(tmp_path / "missing.eweaccdb"))
