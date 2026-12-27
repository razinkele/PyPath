"""A database's Ecospace tables are read once, not once per Ecosim scenario.

``read_ewemdb(..., include_ecosim=True)`` attaches the database's Ecospace
tables to every Ecosim scenario it lists. The tables belong to the file,
not to a scenario, yet they were read again inside the loop over the
scenarios: four tables under fourteen possible names, each try a call of
``mdb-export``. Measured on a database with 16 Ecosim scenarios
(LT2022_calibrated, the server's Python): 16 passes took 1.14 s of the
1.96 s that ``ecosim_scenario_from_ewemdb`` needs.
"""

from unittest.mock import patch

import pandas as pd
import pytest

from pypath.io.ewemdb import EwEDatabaseError, read_ewemdb

N_SCENARIOS = 3


@pytest.fixture
def database(tmp_path):
    """A database of three Ecosim scenarios and an Ecospace grid; what was asked."""
    groups = pd.DataFrame(
        {
            "GroupID": [1, 2],
            "GroupName": ["Fish", "Detritus"],
            "Type": [0, 2],
            "Biomass": [2.0, 100.0],
            "PB": [1.5, 0.0],
            "QB": [5.0, 0.0],
            "EE": [0.80, 0.0],
        }
    )
    diet = pd.DataFrame({"PreyName": [], "PredName": [], "Diet": []})
    scenarios = pd.DataFrame(
        {
            "ScenarioID": list(range(1, N_SCENARIOS + 1)),
            "ScenarioName": [f"Scenario {i}" for i in range(1, N_SCENARIOS + 1)],
            "StartYear": [2000] * N_SCENARIOS,
            "EndYear": [2005] * N_SCENARIOS,
        }
    )
    grid = pd.DataFrame({"PatchID": [1, 2, 3], "Area": [1.0, 1.0, 2.0]})
    asked = []

    def reader(filepath, table):
        asked.append(table)
        if table == "EcopathGroup":
            return groups.copy()
        if table in ("EcopathDietComp", "DietComp"):
            return diet.copy()
        if table in ("EcosimScenario", "EcosimScenarios"):
            return scenarios.copy()
        if table == "EcospaceGrid":
            return grid.copy()
        raise EwEDatabaseError(f"Unknown table: {table}")

    path = tmp_path / "model.ewemdb"
    path.write_bytes(b"")
    with patch("pypath.io.ewemdb.read_ewemdb_table", side_effect=reader):
        params = read_ewemdb(str(path), include_ecosim=True)
    return params.ecosim["scenarios"], asked


def test_the_database_lists_its_scenarios(database):
    scenarios, _ = database
    assert len(scenarios) == N_SCENARIOS


def test_the_ecospace_tables_are_read_once(database):
    _, asked = database
    assert asked.count("EcospaceGrid") == 1


def test_a_table_the_database_lacks_is_looked_for_once(database):
    """Each missing name costs a call of mdb-export, which fails."""
    _, asked = database
    assert asked.count("EcospaceDispersal") == 1


def test_every_scenario_still_gets_the_tables(database):
    scenarios, _ = database
    for scenario in scenarios:
        assert list(scenario["ecospace"]) == ["EcospaceGrid"]
        assert list(scenario["ecospace"]["EcospaceGrid"]["PatchID"]) == [1, 2, 3]


def test_one_scenario_s_tables_are_not_another_s(database):
    """As before: an edit to one scenario's copy leaves the others alone."""
    scenarios, _ = database
    first, second = scenarios[0]["ecospace"], scenarios[1]["ecospace"]
    first["EcospaceGrid"].loc[0, "Area"] = 99.0
    first["Extra"] = "only here"
    assert second["EcospaceGrid"].loc[0, "Area"] == 1.0
    assert "Extra" not in second
