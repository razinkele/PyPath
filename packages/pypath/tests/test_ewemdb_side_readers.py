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

from pypath.io.ewemdb import EwEDatabaseError, read_ecotracer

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
