"""The effort matrix of a scenario read from a bundle, and its effort table.

A bundle of CSV tables made by hand may give a series by group in a table
``EcosimForcing`` and an effort by time and gear in a table of its own,
``EcosimFishing`` (``EcosimEffort`` and three more names are read as well).
Neither is a table an export writes.

Two things were wrong with a scenario read from such a bundle.

With a forcing table, the scenario's effort matrix had one column, whatever
the number of fleets. A run takes a missing column for base effort, so
nothing showed until something wrote to a gear's column: ``adjust_fishing``
on a gear, or a fleet's effort shape from the tables an export writes. Each
stopped with an IndexError.

And the effort of the table reached no run: it is parsed and kept with the
scenario, and nothing reads it. Nothing said so. It stays unapplied; the
import now says so, and names the tables that carry a fleet's effort to a
run.
"""

import warnings
import zipfile

import numpy as np
import pytest

from pypath.core.adjustments import adjust_fishing
from pypath.core.ecosim import rsim_run
from pypath.io.ewemdb import ecosim_scenario_from_ewemdb, read_ewemdb

MODEL = {
    "EcopathGroup": (
        "GroupID,GroupName,Type,Biomass,PB,QB,EE\n"
        "1,Algae,1,20,150,,\n2,Zoo,0,8,30,100,\n3,Detritus,2,10,,,\n"
    ),
    "EcopathDietComp": "PredID,PreyID,Diet\n2,1,0.8\n2,3,0.2\n",
    "EcosimScenario": (
        "ScenarioID,ScenarioName,StartYear,EndYear,NumYears\n1,Test,2000,2001,2\n"
    ),
}
# The fleets of the model, by their number
FLEETS = {
    0: {},
    1: {
        "EcopathFleet": "FleetID,FleetName\n1,Trawl\n",
        "EcopathCatch": "GroupID,FleetID,Landing\n2,1,0.5\n",
    },
    2: {
        "EcopathFleet": "FleetID,FleetName\n1,Trawl\n2,Net\n",
        "EcopathCatch": "GroupID,FleetID,Landing\n2,1,0.5\n2,2,0.25\n",
    },
}
# A series by group that changes nothing
FORCING = {
    "EcosimForcing": (
        "ScenarioID,Time,Parameter,Group,Value\n"
        "1,0,ForcedMort,Algae,1.0\n1,1,ForcedMort,Algae,1.0\n"
    )
}
# The effort table: half the base effort for the trawl
HALF_FOR_THE_TRAWL = "ScenarioID,Time,Gear,Effort\n1,0,Trawl,0.5\n1,1,Trawl,0.5\n"
# The tables an export writes for a fleet's effort: a shape for the trawl
SHAPE_FOR_THE_TRAWL = {
    "EcosimScenarioFleet": "ScenarioID,EcopathFleetID,FishRateShapeID\n1,1,7\n1,2,0\n",
    "EcosimShapeFishRate": "ShapeID,zScale\n7," + " ".join(["0.5"] * 24) + "\n",
}
MONTHS = 24
TRAWL, NET = 1, 2  # their columns of the effort matrix, after Outside


def _bundle(tmp_path, name, fleets=2, forcing=True, **tables):
    tables = {**MODEL, **FLEETS[fleets], **(FORCING if forcing else {}), **tables}
    path = tmp_path / f"{name}.ewecsv.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for table, text in tables.items():
            archive.writestr(f"{table}.csv", text)
    return str(path)


def _scenario(path, scenario=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ecosim_scenario_from_ewemdb(path, scenario=scenario)


def _effort(scenario):
    return np.asarray(scenario.fishing.ForcedEffort, dtype=float)


def _said_of_the_table(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if "is not applied to a run" in record.getMessage()
    ]


def _zoo_at_the_end(scenario):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = rsim_run(scenario, method="RK4")
    zoo = list(scenario.params.spname).index("Zoo")
    return float(np.asarray(run.out_Biomass)[-1, zoo])


# --- a column for each gear ---------------------------------------------------


@pytest.mark.parametrize("forcing", [True, False])
@pytest.mark.parametrize("fleets", [0, 1, 2])
def test_the_effort_matrix_has_a_column_for_each_gear(fleets, forcing, tmp_path):
    scenario = _scenario(_bundle(tmp_path, "columns", fleets, forcing))

    assert int(scenario.params.NUM_GEARS) == fleets
    assert _effort(scenario).shape == (MONTHS, fleets + 1)


def test_the_reader_gives_the_matrix_a_column_for_each_gear(tmp_path):
    """The scenario's entry as the reader leaves it, which the import takes
    over and another program may take as it is."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = read_ewemdb(_bundle(tmp_path, "entry"), include_ecosim=True)

    effort = params.ecosim["scenarios"][0]["rsim_fishing"].ForcedEffort

    assert np.asarray(effort).shape == (MONTHS, 3)
    assert np.all(np.asarray(effort) == 1.0)


def test_a_gear_of_the_scenario_can_be_given_an_effort(tmp_path):
    """It stopped with an IndexError: the gear had no column."""
    scenario = _scenario(_bundle(tmp_path, "adjust"))

    adjust_fishing(scenario, "ForcedEffort", group="Trawl", sim_year=2001, value=2.0)

    effort = _effort(scenario)
    assert effort[:, TRAWL].tolist() == [1.0] * 12 + [2.0] * 12
    assert effort[:, NET].tolist() == [1.0] * MONTHS


def test_a_fleets_effort_shape_is_applied_beside_a_forcing_table(tmp_path):
    """The tables the import's warning names: the import itself stopped with
    an IndexError when the bundle had a forcing table too."""
    scenario = _scenario(_bundle(tmp_path, "shape", **SHAPE_FOR_THE_TRAWL))

    effort = _effort(scenario)
    assert effort[:, TRAWL].tolist() == pytest.approx([0.5] * MONTHS)
    assert effort[:, NET].tolist() == [1.0] * MONTHS


def test_a_forcing_table_that_changes_nothing_leaves_the_run_as_it_was(tmp_path):
    without = _zoo_at_the_end(_scenario(_bundle(tmp_path, "plain", forcing=False)))
    beside = _zoo_at_the_end(_scenario(_bundle(tmp_path, "beside", forcing=True)))

    assert beside == pytest.approx(without, rel=1e-12)


# --- the effort table is not applied, and the import says so --------------------


@pytest.mark.parametrize("forcing", [True, False])
def test_the_effort_of_the_table_is_not_applied(forcing, tmp_path):
    scenario = _scenario(
        _bundle(tmp_path, "half", forcing=forcing, EcosimFishing=HALF_FOR_THE_TRAWL)
    )

    effort = _effort(scenario)
    assert effort.shape == (MONTHS, 3)
    assert np.all(effort == 1.0)


@pytest.mark.parametrize("effort", ["1.0", "0.5"])
def test_the_run_with_the_table_is_the_run_without_it(effort, tmp_path):
    table = HALF_FOR_THE_TRAWL.replace("0.5", effort)

    without = _zoo_at_the_end(_scenario(_bundle(tmp_path, "without")))
    with_it = _zoo_at_the_end(_scenario(_bundle(tmp_path, "with", EcosimFishing=table)))

    assert with_it == pytest.approx(without, rel=1e-12)


@pytest.mark.parametrize("forcing", [True, False])
@pytest.mark.parametrize(
    "written_as", ["EcosimFishing", "EcosimEffort", "EcosimEffortTable"]
)
def test_the_import_says_that_the_table_is_not_applied(
    written_as, forcing, tmp_path, caplog
):
    path = _bundle(
        tmp_path, "said", forcing=forcing, **{written_as: HALF_FOR_THE_TRAWL}
    )

    with caplog.at_level("WARNING", logger="pypath.io.ewemdb"):
        _scenario(path)

    said = _said_of_the_table(caplog)
    assert len(said) == 1
    # the scenario, the table as the bundle has it, and where an effort goes
    assert "scenario Test" in said[0] and f"table {written_as} " in said[0]
    assert "EcosimScenarioFleet" in said[0] and "EcosimShapeFishRate" in said[0]


def test_the_import_names_the_series_the_table_gives(tmp_path, caplog):
    """The table may hold more than an effort: every column of numbers is
    parsed as a series, and none of them is applied."""
    table = "ScenarioID,Time,Gear,Effort,Catch\n1,0,Trawl,0.5,3\n1,1,Trawl,0.5,4\n"

    with caplog.at_level("WARNING", logger="pypath.io.ewemdb"):
        _scenario(_bundle(tmp_path, "two", EcosimFishing=table))

    (said,) = _said_of_the_table(caplog)
    assert "(series: Effort, Catch)" in said


@pytest.mark.parametrize("forcing", [True, False])
def test_a_bundle_without_the_table_is_told_nothing_of_it(forcing, tmp_path, caplog):
    with caplog.at_level("WARNING", logger="pypath.io.ewemdb"):
        _scenario(_bundle(tmp_path, "none", forcing=forcing))

    assert _said_of_the_table(caplog) == []


def test_only_a_scenario_the_table_has_rows_for_is_told(tmp_path, caplog):
    scenarios = (
        "ScenarioID,ScenarioName,StartYear,EndYear,NumYears\n"
        "1,First,2000,2001,2\n2,Second,2000,2001,2\n"
    )
    for_the_second = "ScenarioID,Time,Gear,Effort\n2,0,Trawl,0.5\n2,1,Trawl,0.5\n"
    path = _bundle(
        tmp_path,
        "scenarios",
        forcing=False,
        EcosimScenario=scenarios,
        EcosimFishing=for_the_second,
    )

    with caplog.at_level("WARNING", logger="pypath.io.ewemdb"):
        _scenario(path, scenario=1)
    assert _said_of_the_table(caplog) == []

    with caplog.at_level("WARNING", logger="pypath.io.ewemdb"):
        _scenario(path, scenario=2)
    (said,) = _said_of_the_table(caplog)
    assert "scenario Second" in said


def test_reading_the_model_alone_says_nothing_of_the_table(tmp_path, caplog):
    """The warning is for a scenario that is built to be run, once; a read
    of the database goes through every scenario it holds."""
    path = _bundle(tmp_path, "read", EcosimFishing=HALF_FOR_THE_TRAWL)

    with caplog.at_level("WARNING", logger="pypath.io.ewemdb"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            read_ewemdb(path, include_ecosim=True)

    assert _said_of_the_table(caplog) == []
